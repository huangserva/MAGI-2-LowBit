"""Q2 opt-in renderer. The published 16-step entry point stays in run.py."""
from contextlib import nullcontext
from dataclasses import replace
import gc
import hashlib
import json
import sys
import math
import threading
import time

import numpy as np
import torch

import clips
from backend import dmd2, encoders, fewsteps, hm_attention, loader4090, media
from backend import sampler, ssd_down, stream, text, weights
from backend.watch4090 import lock_libraries, process_usage

G = 1 << 30
QWEN = "Qwen3.5-27B-Q4_K_M.gguf"


def check_capacity(available, gpu, long, device, mixed=False):
    minimum = 70 if mixed else (93 if long else 97)
    if available < minimum:
        raise MemoryError(f"启动前至少需要 {minimum} GiB 系统可用内存，当前 {available:.2f} GiB")
    return check_vram(gpu, long, device)


def check_long_device(device):
    if torch.cuda.device_count() != 1:
        raise ValueError("30 秒仅支持单张 48 GiB RTX 4090，请只暴露一张符合要求的显卡")
    prop = torch.cuda.get_device_properties(device)
    if (prop.name.removeprefix("NVIDIA ") not in ("GeForce RTX 4090", "RTX 4090")
            or (prop.major, prop.minor) != (8, 9) or not 47 * G <= prop.total_memory < 49 * G):
        raise ValueError("30 秒仅验证过单张 48 GiB RTX 4090，不支持其他型号、24 GiB 或 12 GiB")


def check_vram(gpu, long, device, *, film=False):
    free, total = torch.cuda.mem_get_info(device)
    # Include decoder/adapter allocations and allow for the CUDA context.
    usable = min(free + torch.cuda.memory_reserved(device), total - 1.25 * G) / G
    need = gpu / G + (27.5 if film else 13.8 if long else 4.5) + 1.5
    if usable < need:
        raise MemoryError(f"Insufficient CUDA workspace: 显存预算需 {need:.2f} GiB，当前 {usable:.2f} GiB")
    return (usable - 1.5) * G / total


def margin(device):
    torch.cuda.synchronize(device)
    free, _ = torch.cuda.mem_get_info(device)
    if free < 1.5 * G:
        raise MemoryError("Insufficient CUDA workspace: 显存余量不足 1.5 GiB")


def encode_image(image, aux):
    rgb = torch.from_numpy(np.array(image, dtype=np.uint8))[None].float() / 255
    latent = media.encode_frame(aux / "Wan2.2_VAE.pth", rgb, 848, 480, torch.device("cpu"))
    if latent.shape != (48, 1, 30, 53) or latent.dtype != torch.float32 or not latent.isfinite().all():
        raise ValueError("首帧潜变量形状、精度或数值异常")
    return latent


# 76,320 independent Gaussian entries give a null standard deviation of ~0.00362.
# 0.025 is ~6.9 standard deviations per grid, including when scanning 48 grids.
CORRELATION_LIMIT = 0.025


def pixel_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def noise_peak(first, t, seed):
    """Largest absolute Pearson correlation, keeping its sign and time index."""
    x = first[:, 0].flatten().double()
    x = x - x.mean()
    scale = x.norm()
    if not scale:
        return None, None
    noise = sampler._noise((48, t, 30, 53), seed, "base_video", torch.device("cpu"))
    y = noise.transpose(0, 1).reshape(t, -1).double()
    y -= y.mean(dim=1, keepdim=True)
    scores = (y @ x) / (y.norm(dim=1) * scale)
    grid = int(scores.abs().argmax())
    return float(scores[grid]), grid


def seed_decision(job, first, t, sources, force, index, ancestors=()):
    used = set(ancestors).union(s for _, s in sources)
    seed, rule = clips.continuation_seed(job, sources, force, ancestors)
    if force and first is not None:
        rule = "forced"
    before = after = grid_before = grid_after = None
    attempts = 0
    if first is not None:
        before, grid_before = noise_peak(first, t, job.seed)
        after, grid_after = (before, grid_before) if seed == job.seed else noise_peak(first, t, seed)
        while not force and after is not None and abs(after) >= CORRELATION_LIMIT:
            if attempts >= 16:
                raise ValueError("连续 16 个候选种子均与首图相关，请更换首图或指定其他种子")
            attempts += 1
            used.add(seed)
            seed = clips.next_seed(seed, used)
            after, grid_after = noise_peak(first, t, seed)
            rule = "correlation_derived"
    repeat = job.seed in used and (job.explicit_seed or force)
    high = before is not None and abs(before) >= CORRELATION_LIMIT
    if repeat or high or attempts:
        reason = f"第 {grid_before} 格噪声与首图相关系数 {before:.5f}" if high else "与续接链已用种子重复"
        if attempts and not high:
            reason += "，派生噪声也与首图相关"
        action = "按 --force-same-seed 照用" if force else f"已改用 {seed}，可用 --force-same-seed 照用原值"
        print(f"警告：第 {index} 段请求种子 {job.seed}，{reason}，可能导致片段回跳、过饱和。"
              f"{action}。", file=sys.stderr, flush=True)
    return replace(job, seed=seed), dict(
        clip=index, requested=job.seed, explicit=job.explicit_seed, effective=seed,
        rule=rule, force=force, sources=[dict(clip=i, seed=s) for i, s in sources],
        ancestor_seeds=sorted(set(ancestors)), correlation_retries=attempts,
        latent_frames=t, correlation_requested=before, correlation_effective=after,
        grid_requested=grid_before, grid_effective=grid_after, correlation_threshold=CORRELATION_LIMIT)


def tokenizer(aux):
    from transformers import AutoTokenizer
    path = aux / QWEN
    if not path.is_file():
        raise ValueError(f"找不到文本编码器 {path}")
    encoders.check_files(path)
    for assets in (aux, aux / "text_encoder", aux / "qwen35-tokenizer"):
        if all((assets / name).is_file() for name in encoders.TOKENIZER_FILES):
            encoders.config_for(assets)
            return AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
    raise ValueError(f"请先在 {aux}/qwen35-tokenizer 放齐 Qwen 分词器及模板")


def q2_only(specs):
    for i in dmd2.LAYERS:
        keys = {item[0] for item in specs[i + 1]}
        for bank in ("gate_up", "down"):
            if f"block.layers.{i}.mlp.moe_mlp.W_{bank}.weight_codebook_qtip" not in keys:
                raise ValueError(f"第 {i} 层缺少 {bank} 的 QTIP 码本，新增功能只支持 2bit")


def render(args, root, available, monitor, decoders, finish, *, profile=None):
    film = getattr(args, "seconds", None) is not None
    check_margin = profile.margin if profile else margin
    try:
        default = (root / "nightmarket.txt").read_text().strip()
        initial = clips.read(args.jobs, args, default)
        if profile:
            profile.jobs = initial
        if profile and (args.frames != 65 or args.fps != 12.5 or args.chain or args.inbox
                        or any(j.steps != 8 or j.previous for j in initial)):
            raise ValueError("77+ 低显存档只支持 65 帧、12.5 fps、8 步、一次预编码")
        if not film and args.frames == 750:
            raise ValueError("30 秒请使用 --fps 25 --seconds 30")
        if film and (profile or args.seconds != 30 or args.frames != 750 or args.fps != 25
                     or args.engine != "fast" or len(initial) != 1 or initial[0].steps != 8
                     or initial[0].first is not None or initial[0].previous or args.chain or args.inbox
                     or args.video_keep not in (50, 100) or args.expert_legacy):
            raise ValueError("30 秒仅支持 77+ 常驻 8 步单条 25 fps 纯文生视频")
        # Overscan by one latent interval. 189 latent rows decode to 753 actual frames.
        sample_frames = args.frames + 4 if film else args.frames
        seconds = sample_frames / args.fps
        t, a = sampler.lengths(seconds, args.fps)
        samples = sample_frames * int(44100 / args.fps)
        if (t - 1) * 4 + 1 + int(args.fps == 25) != sample_frames or a != math.ceil(samples / 1024):
            raise ValueError("视频帧数与音频长度不匹配")
        keep = getattr(args, "video_keep", None)
        if keep and profile:
            raise ValueError("--video-keep 暂不支持低显存档")
        rolling = args.frames in (150, 186, 189)
        long = film or rolling or args.frames == 130
        gpu_cap, host_cap = (12, 62) if film else (30, 82) if long else (40, 87)
        if film and (t, a) != (189, 1299):
            raise ValueError("30 秒采样时间轴不符")
        lengths, images = {}, {}

        def validate(jobs):
            # Install nothing in the cache if any row of the batch is invalid.
            new_images = {j.first: clips.image_rgb(j.first) for j in jobs if j.first is not None}
            if (args.chain or new_images or any(j.previous for j in jobs)) and not (args.aux / "Wan2.2_VAE.pth").is_file():
                raise ValueError("首帧或续接需要 --aux 目录下的 Wan2.2_VAE.pth")
            prompts = dict.fromkeys(j.prompt for j in jobs if j.prompt not in lengths)
            counts = {}
            if prompts:
                tok = tokenizer(args.aux)
                for prompt in prompts:
                    ids, start = text._tokens(tok, prompt)
                    if film:
                        raw = tok.encode(prompt, add_special_tokens=False, truncation=False)
                        if ids[0, start:start + len(raw)].tolist() != raw:
                            raise ValueError("长片提示词发生截断或编码不一致")
                    n = ids.shape[1] - start
                    counts[prompt] = n
            for j in jobs:
                n = counts.get(j.prompt, lengths.get(j.prompt))
                positions = 1590*t + a + n
                if n > 4096 or positions > (305905 if film else 80500):
                    raise ValueError(f"超出提示词预算：文本 {n}，总位置 {positions}")
            lengths.update(counts)
            images.clear()
            images.update(new_images)
            for j in jobs:
                print("JOB", j.steps, j.seed, "frames", args.frames, "fps", args.fps, "positions", 1590*t + a + lengths[j.prompt],
                      "first", "previous" if j.previous else j.first, "seed_requested", j.seed, flush=True)

        adapters = dmd2.load_cpu(args.dmd2) if args.dmd2 else None
        validate(initial)
        files = weights.inspect_checkpoint(args.model)
        planner = profile.plan if profile else loader4090.plan
        try:
            specs, gpu, host = planner(files, gpu_cap, host_cap, checks={}, rolling=rolling)
        except MemoryError as exc:
            if film:
                raise ValueError("30 秒仅支持 77+，不支持 2bit、Q1.5 或超出长片常驻预算的权重") from exc
            raise
        variant = getattr(specs, "variant", None)
        if film:
            if variant != "77+":
                raise ValueError("30 秒仅支持 77+ 常驻版，不支持 2bit 或 Q1.5")
            # Match the tested long run. The 65-frame fused path is independent.
            experts = (True, False)
            print("LONG30 77+ experts 4096/8 gate separate, 48 GiB RTX 4090 only, "
                  f"video keep {keep}%, residual pool 3.75 GiB (4 GiB budget)", flush=True)
        else:
            experts = None if profile else clips.resident_experts(args, variant)
        if (keep or args.frames == 130) and variant != "77+":
            raise ValueError("130 帧和 --video-keep 只支持 77+")
        if variant:
            print("Mixed experts", variant, "36 layers, down gains checked", flush=True)
        else:
            q2_only(specs)
        del specs
        if rolling:
            try:
                for layer in ssd_down.LAYERS:
                    ssd_down.check_direct(files[layer + 1].resolve(strict=True))
            except OSError as error:
                raise ValueError(f"固态盘预检失败：{error}") from error
        if profile:
            print(f"ENGINE fast, GPU {gpu/G:.3f} GiB, pinned {host/G:.3f} GiB, "
                  f"SSD {profile.disk_gib:.3f} GiB/step, RAM >= {profile.minimum:g} GiB", flush=True)
        else:
            print(f"ENGINE fast, GPU {gpu/G:.3f} GiB, pinned {host/G:.3f} GiB, "
                  f"SSD {len(ssd_down.LAYERS) if rolling else 0} GiB/step, RAM >= {90 if film else 70 if variant else (93 if long else 97)} GiB", flush=True)
    except (ValueError, OSError, SyntaxError, TypeError, RecursionError) as exc:
        raise SystemExit(f"输入预检失败：{exc}") from exc
    if args.plan:
        return

    device = torch.device("cuda:0")
    if profile:
        profile.limit(device)
    else:
        if film:
            try:
                check_long_device(device)
            except ValueError as exc:
                raise SystemExit(f"设备预检失败：{exc}") from exc
            if available() < 90:
                raise MemoryError("30 秒启动前至少需要 90 GiB 可用系统内存")
            limit = check_vram(gpu, long, device, film=True)
        else:
            limit = check_capacity(available(), gpu, long, device, bool(variant))
        loader4090.protect(host + 4*G if film else host)
        torch.cuda.set_per_process_memory_fraction(limit, device)
    stream.expert_mode = "int8"
    from backend import hm_q2  # check the accelerated kernels before loading the model
    if long or keep:
        sage = hm_attention._sage(device)
        if sage is None:
            raise ValueError("长片、25 fps 和 --video-keep 需要可用的 sm_89 SageAttention 2++，见 README")
        log2 = hm_attention._check(sage, device)
        hm_attention._state.update(sage=sage, log2=log2, strict_story=True)
        print("SageAttention sm_89 active", flush=True)

    if film:
        threading.Thread(target=monitor, args=(12,), daemon=True).start()
    else:
        threading.Thread(target=monitor, daemon=True).start()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.inbox:
        args.inbox_identity = clips.open_inbox(args.inbox)
    states = {}
    firsts = {}
    image_hashes = {}
    tails = {}
    histories = {}

    def encode(jobs):
        firsts.clear()
        image_hashes.clear()
        for path, image in images.items():
            image_hashes[path] = pixel_hash(image)
            firsts[path] = encode_image(image, args.aux)
        images.clear()
        for job in jobs:
            if job.prompt in states:
                continue
            gc.collect()
            torch.cuda.empty_cache()
            state = text.encode_text(args.aux / QWEN, job.prompt, device, roots=[args.aux])
            if len(state) != lengths[job.prompt]:
                raise ValueError("提示词编码长度与预检不符")
            states[job.prompt] = state
            check_margin(device)
        gc.collect()
        torch.cuda.empty_cache()

    if profile:
        profile.start(args.output)
        profile.mark("text")
    encode(initial)
    if profile:
        profile.mark("decoders")
    vaes = decoders(args.aux, args.model, device)
    if adapters:
        adapters = dmd2.transfer(adapters, device)
    torch.cuda.empty_cache()
    if profile:
        check_margin(device)
    else:
        if film:
            check_vram(gpu, long, device, film=True)
            loader4090.protect(host + 4*G)
        else:
            check_vram(gpu, long, device)
            loader4090.protect(host)
    swap = weights.Swap(16, 512, True, True, host_cap, gpu_cap)
    if profile:
        profile.mark("load")
    boot = time.perf_counter()
    extra = {"profile": profile} if profile else {}
    session = loader4090.load_resident(files, device, gpu_cap, host_cap, rolling=rolling, **extra)
    if experts is not None:
        session.pipe.fast77, session.pipe.fused_gate77 = experts
    if film:
        session.pipe.long_keep = keep
        session.pipe.long_layers = 0
    print("LOAD_SEC", time.perf_counter() - boot, flush=True)

    def sample(job, first, warm=False):
        steps = 1 if warm else job.steps
        scope = fewsteps.bind(session.pipe, adapters) if job.steps in clips.DMD2_STEPS else nullcontext()
        selection = nullcontext()
        if keep and first is not None:
            raise ValueError("--video-keep 不支持首帧条件")
        if keep and keep != 100 and not warm:
            from backend.sparse25 import selected
            selection = selected(keep)
        with scope, selection:
            pair = sampler.sample(args.model, swap, states[job.prompt], 848, 480, seconds, args.fps, steps,
                                  37 if warm else job.seed, device, files=files, session=session,
                                  first_frame=first, multistep=steps == 12)
        if film:
            if session.pipe.long_layers != 320:
                raise RuntimeError("30 秒长片未完成全部 8 步、每步 40 层")
            print("LONG30_OK 8 x 40 layers", flush=True)
        if first is not None and not torch.equal(pair[0][:, :1], first):
            raise RuntimeError("首帧潜变量发生变化")
        return pair

    geometry = dict(fps=args.fps) if args.fps == 25 else {}

    try:
        if profile:
            profile.margin(device)
            profile.mark("warmup")
        if not film:
            probe = max(initial, key=lambda j: lengths[j.prompt])
            finish(*sample(probe, firsts.get(probe.first), True), device, *vaes, count=args.frames, **geometry)
        check_margin(device)
        if not film:
            session.pipe.watch.collect("warmup")
        lock_libraries()
        previous = None
        i = 0
        for jobs in clips.batches(initial, args, default, validate):
            if jobs is not initial:
                encode(jobs)
            for job in jobs:
                i += 1
                if job.previous:
                    first = encode_image(previous, args.aux)
                    source = pixel_hash(previous)
                else:
                    first = firsts.get(job.first)
                    source = image_hashes.get(job.first)
                sources = tails.get(source, ())
                ancestors = set().union(*(histories[k] for k, _ in sources))
                job, audit = seed_decision(job, first, t, sources, args.force_same_seed, i, ancestors)
                audit.update(first_rgb_sha256=source, previous=job.previous, frames=args.frames, fps=args.fps)
                print("SEED", json.dumps(audit), flush=True)
                name = args.output / f"q2-{i:02d}-{job.seed}-s{job.steps}.mp4"
                tail = name.with_suffix(".last.png")
                if profile:
                    profile.effective = audit["effective"]
                    profile.mark("clip", i)
                torch.cuda.reset_peak_memory_stats(device)
                wall = time.perf_counter()
                start = process_usage()
                latents = sample(job, first)
                print("SAMPLING_SEC", i, time.perf_counter()-wall, flush=True)
                tmp, part = name.with_suffix(".tmp"), tail.with_suffix(".part")
                try:
                    if profile:
                        profile.mark("decode", i)
                    payload = finish(*latents, device, *vaes, count=args.frames, tail=part, **geometry)
                    del latents
                    tmp.write_bytes(payload)
                    del payload
                    previous = clips.image_rgb(part)
                    part.replace(tail)
                    tmp.replace(name)
                finally:
                    tmp.unlink(missing_ok=True)
                    part.unlink(missing_ok=True)
                # Retain the exact decoded pixels, even if a consumer moves the PNG.
                key = pixel_hash(previous)
                histories[i] = ancestors | {job.seed}
                tails.setdefault(key, []).append((i, job.seed))
                audit.update(output=name.name, tail_rgb_sha256=key)
                with (args.output / "seed-audit.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(audit, allow_nan=False) + "\n")
                session.pipe.watch.report(f"muxed-{i}", start, process_usage(), name.with_suffix(".json"),
                                          rolling="low77" if profile and profile.disk else rolling)
                print(name, "CLIP_SEC", time.perf_counter()-wall, "peak_GiB",
                      torch.cuda.max_memory_allocated()/G, "reserved_GiB", torch.cuda.max_memory_reserved()/G,
                      flush=True)
                check_margin(device)
    finally:
        try:
            if profile:
                profile.mark("exit")
        finally:
            session.close()
