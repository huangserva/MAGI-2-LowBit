"""Single or batched audio/video inference. Use a dedicated GPU."""
import argparse
import gc
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "runtime"), str(HERE)]
import torch
from torch import nn
from torch.nn.utils.parametrize import remove_parametrizations
from safetensors.torch import load_file
from backend import ear_vae, loader4090, lowbit4090, media, sampler, text, turbo_vaed, weights
from backend.watch4090 import lock_libraries, process_usage
from mux import movie
import clips
from backend import stream

DEFAULT_ENGINE = "fast"
ENGINES = {"legacy": None, "fast": "int8", "bf16": "bf16"}


def jobs(path):
    default = (HERE / "nightmarket.txt").read_text().strip()
    items = json.loads(path.read_text()) if path else [{}]
    if isinstance(items, list) and any(
            isinstance(row, dict) and row.keys() & {"steps", "first_frame", "previous"} for row in items):
        raise SystemExit("清单含 steps、first_frame 或 previous，请在命令行加 --steps 16 启用 fast 多段入口。"
                         "每条 steps 仍以清单为准，含 6 或 8 步时还须加 --dmd2 外置补丁路径。")
    if not isinstance(items, list) or not 1 <= len(items) <= 3:
        raise ValueError("provide a JSON list of one to three jobs")
    queue = []
    for item in items:
        if not isinstance(item, dict) or set(item) - {"prompt", "seed"}:
            raise ValueError("expected prompt and seed")
        prompt, seed = item.get("prompt", default), item.get("seed", 42)
        if not isinstance(prompt, str) or not prompt.strip() or type(seed) != int or not 0 <= seed < 2**64:
            raise ValueError("invalid prompt or seed")
        queue.append((prompt, seed))
    return queue


def decoders(aux, root, device):
    video = turbo_vaed.load_decoder(aux / "turbo_vae", device, torch.bfloat16)
    raw = torch.load(aux / "ear_vae.pyt", map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        audio = ear_vae.AudioDecoder()
    audio.load_state_dict({k: v for k, v in raw.items() if not k.startswith("encoder.")}, assign=True)
    for layer in audio.modules():
        if isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
            remove_parametrizations(layer, "weight", leave_parametrized=True)
    audio.eval().requires_grad_(False).to(device)
    stats = load_file(root / "audio_latent_stats.safetensors")
    return video, audio, {k: v.clone() for k, v in stats.items()}


def finish(video, audio, device, tv, ear, stats, *, count=65, tail=None, fps=12.5):
    width, height = 848, 480
    if count == 750:
        if fps != 25 or video.shape != (48, 189, 30, 53) or audio.shape != (1299, 64):
            raise ValueError("30 秒音视频潜变量尺寸不符")
        # Disable the ordinary 25 fps duplicated tail. Decode 753 real frames.
        rows, cols = list(media._tiles(height, 256)), list(media._tiles(width, 256))
        frames = media._render(tv, video, None, device, torch.bfloat16, rows, cols, None, None)
        if frames.shape != (753, height, width, 3):
            raise ValueError("30 秒解码应输出 753 帧")
        pixels = torch.empty((750, height, width, 3), dtype=torch.uint8, device="cpu")
        for part, dst in zip(frames[:750].split(16), pixels.split(16)):
            if not torch.isfinite(part).all():
                raise ValueError("nonfinite output")
            dst.copy_(part.mul_(255).round_())
        del part, frames
        latent = audio.float().cpu() * stats["std"].reshape(1, 64) + stats["mean"].reshape(1, 64)
        wave = ear(latent[None].to(device), interrupt=None).cpu()[0, :, :1323000].T.contiguous().float()
        if wave.shape != (1323000, 2) or not torch.isfinite(wave).all():
            raise ValueError("30 秒双声道采样数或数值异常")
        if tail is not None:
            from PIL import Image
            Image.fromarray(pixels[-1].numpy()).save(tail, format="PNG")
        print("TRUE_FRAMES 753 -> 750, samples/channel", len(wave), flush=True)
        return movie(pixels.numpy(), wave.numpy(), fps=25)
    samples = count * int(44100 / fps)
    rows, cols = list(media._tiles(height, 256)), list(media._tiles(width, 256))
    frames = media._render(tv, video, fps, device, torch.bfloat16, rows, cols, None, None)
    latent = audio.float().cpu() * stats["std"].reshape(1, 64) + stats["mean"].reshape(1, 64)
    wave = ear(latent[None].to(device), interrupt=None).cpu()[0, :, :samples].T.contiguous().float()
    if frames.shape != (count, height, width, 3) or wave.shape != (samples, 2):
        raise ValueError("invalid output shape")
    if not torch.isfinite(wave).all() or not torch.isfinite(frames).all():
        raise ValueError("nonfinite output")
    rgb = frames.mul_(255).round_().byte().numpy()
    if tail is not None:
        from PIL import Image
        Image.fromarray(rgb[-1]).save(tail, format="PNG")
    if fps == 25:
        return movie(rgb, wave.numpy(), fps=25)
    return movie(rgb, wave.numpy())


def available():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20


def monitor(floor=5.2):
    while True:
        if available() < floor:
            print(f"系统可用内存低于 {floor} GiB，已中止，已写完的成片保留。", flush=True)
            os._exit(76)
        time.sleep(.25)


@torch.inference_mode()
def _render():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--aux", type=Path, default=HERE/"components")
    ap.add_argument("--jobs", type=Path)
    ap.add_argument("--output", type=Path, default=HERE/"outputs"/time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--plan", action="store_true", help="only inspect headers and budgets on CPU")
    ap.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE,
                    help="legacy, fast (INT8 experts) or bf16 (BF16 experts). Default: %(default)s. Both accelerated modes try SageAttention.")
    clips.add_options(ap)
    args = ap.parse_args()
    try:
        opt_in = clips.configure(args)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    if opt_in:
        from extended import render
        return render(args, HERE, available, monitor, decoders, finish)
    stream.expert_mode = ENGINES[args.engine]
    if stream.expert_mode is not None:
        from backend import hm_q2
    print("ENGINE", args.engine, flush=True)
    queue = jobs(args.jobs)
    files = weights.inspect_checkpoint(args.model)
    specs, gpu, host = loader4090.plan(files, 40, 87, checks={})
    variant = getattr(specs, "variant", None)
    experts = clips.resident_experts(args, variant)
    if variant:
        if args.engine != "fast":
            raise ValueError("Mixed experts require --engine fast")
        print("Mixed experts", variant, "36 layers, down gains checked", flush=True)
    print(f"{len(queue)} clips, GPU {gpu/2**30:.3f} GiB + pinned {host/2**30:.3f} GiB", flush=True)
    if args.plan:
        return
    minimum = 70 if variant else 97
    if available() < minimum:
        raise MemoryError(f"启动前至少需要 {minimum} GiB 可用系统内存。")
    loader4090.protect(host)
    if torch.cuda.mem_get_info(torch.device("cuda:0"))[0] < gpu + 5.6 * 2**30:
        raise MemoryError("Insufficient CUDA workspace: 16 步默认档显存不足")
    threading.Thread(target=monitor, daemon=True).start()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    states = {}
    for prompt, _ in queue:
        if prompt not in states:
            states[prompt] = text.encode_text(args.aux/"Qwen3.5-27B-Q4_K_M.gguf", prompt,
                                              device, roots=[args.aux])
    gc.collect()
    torch.cuda.empty_cache()
    vaes = decoders(args.aux, args.model, device)
    swap = weights.Swap(16, 512, True, True, 87, 40)
    boot = time.perf_counter()
    session = lowbit4090.load_resident(files, device, gpu_gib=40, host_gib=87)
    if experts is not None:
        session.pipe.fast77, session.pipe.fused_gate77 = experts

    print("LOAD_SEC", time.perf_counter() - boot, flush=True)

    def sample(prompt, steps, seed):
        return sampler.sample(args.model, swap, states[prompt], 848, 480, 5., 12.5, steps,
                              seed, device, files=files, session=session)
    try:
        finish(*sample(queue[0][0], 1, 37), device, *vaes)
        session.pipe.watch.collect("warmup")
        lock_libraries()
        for i, (prompt, seed) in enumerate(queue, 1):
            wall = time.perf_counter()
            start = process_usage()
            latents = sample(prompt, 16, seed)
            print("SAMPLING_SEC", i, time.perf_counter() - wall, flush=True)
            payload = finish(*latents, device, *vaes)
            del latents
            name = args.output/f"q2-{i:02d}-{seed}.mp4"
            tmp = name.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.replace(name)
            session.pipe.watch.report(f"muxed-{i}", start, process_usage(), name.with_suffix(".json"))
            print(name, "CLIP_SEC", time.perf_counter() - wall, "peak_GiB",
                  torch.cuda.max_memory_allocated()/2**30, "reserved_GiB",
                  torch.cuda.max_memory_reserved()/2**30, flush=True)
    finally:
        session.close()


def main():
    try:
        _render()
    except (MemoryError, RuntimeError, OSError) as exc:
        note = str(exc)
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA workspace" in note or "CUDA out of memory" in note:
            reason = "显存不足，请检查可用显存和其他 GPU 任务。"
        elif isinstance(exc, MemoryError) or getattr(exc, "errno", None) == 12 or any(
                msg in note.lower() for msg in ("cannot allocate memory", "can't allocate memory", "out of memory")):
            reason = "内存或资源限制不满足要求，请检查可用内存、锁页额度和进程组上限。"
        else:
            raise
        raise SystemExit(f"{reason}已写完的成片保留。详情：{note}") from None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
