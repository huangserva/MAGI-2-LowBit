"""Single or batched fixed-shape text-to-video inference. Use a dedicated GPU."""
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


def jobs(path):
    default = (HERE / "nightmarket.txt").read_text().strip()
    items = json.loads(path.read_text()) if path else [{}]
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


def finish(video, audio, device, tv, ear, stats):
    rows, cols = list(media._tiles(480, 256)), list(media._tiles(848, 256))
    frames = media._render(tv, video, 12.5, device, torch.bfloat16, rows, cols, None, None)
    latent = audio.float().cpu() * stats["std"].reshape(1, 64) + stats["mean"].reshape(1, 64)
    wave = ear(latent[None].to(device), interrupt=None).cpu()[0, :, :229320].T.contiguous().float()
    if frames.shape != (65, 480, 848, 3) or wave.shape != (229320, 2):
        raise ValueError("invalid output shape")
    if not torch.isfinite(wave).all() or not torch.isfinite(frames).all():
        raise ValueError("nonfinite output")
    return movie(frames.mul_(255).round_().byte().numpy(), wave.numpy())


def available():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20


def monitor():
    while True:
        if available() < 5.2:
            print("low host memory, stopping", flush=True)
            os._exit(76)
        time.sleep(.25)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--aux", type=Path, default=HERE/"components")
    ap.add_argument("--jobs", type=Path)
    ap.add_argument("--output", type=Path, default=HERE/"outputs"/time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--plan", action="store_true", help="only inspect headers and budgets on CPU")
    args = ap.parse_args()
    queue = jobs(args.jobs)
    files = weights.inspect_checkpoint(args.model)
    _, gpu, host = loader4090.plan(files, 40, 87, checks={})
    print(f"{len(queue)} clips, GPU {gpu/2**30:.3f} GiB + pinned {host/2**30:.3f} GiB", flush=True)
    if args.plan:
        return
    if available() < 97:
        raise MemoryError("need at least 97 GiB available before starting")
    loader4090.protect(host)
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
    session = lowbit4090.load_resident(files, device, gpu_gib=40, host_gib=87)

    def sample(prompt, steps, seed):
        return sampler.sample(args.model, swap, states[prompt], 848, 480, 5., 12.5, steps,
                              seed, device, files=files, session=session)
    try:
        finish(*sample(queue[0][0], 1, 37), device, *vaes)
        session.pipe.watch.collect("warmup")
        lock_libraries()
        for i, (prompt, seed) in enumerate(queue, 1):
            start = process_usage()
            payload = finish(*sample(prompt, 16, seed), device, *vaes)
            name = args.output/f"q2-{i:02d}-{seed}.mp4"
            tmp = name.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.replace(name)
            session.pipe.watch.report(f"muxed-{i}", start, process_usage(), name.with_suffix(".json"))
            print(name, flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
