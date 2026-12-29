"""Repack the routed banks only. See CHANGES.md for source and format details."""
import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def filename(number):
    return f"model-{number:05d}-of-00041.safetensors"


def publish(tmp, path):
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    tmp.rename(path)
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n")
    print(path.name, digest, flush=True)


def rotation(device):
    # Normalized regular H4 tensor product, as used by LatentFlow ConvRot.
    h4 = 1 - 2 * torch.eye(4, device=device).flip(1)
    h16 = torch.kron(h4, h4)
    return torch.kron(h16, h16) / 16


def codebook(device):
    # Adapted from Alisson Anjos' LatentFlow grids.py (MIT, see licenses/).
    generator = torch.Generator(device=device).manual_seed(1337)
    p = (torch.arange(1024, device=device, dtype=torch.float32) + 0.5) / 1024
    normal = math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)
    cols = [normal[torch.randperm(1024, device=device, generator=generator)] for _ in range(2)]
    lut = torch.stack(cols, dim=1)
    lut -= lut.mean(dim=0, keepdim=True)
    lut /= lut.std(dim=0, keepdim=True).clamp(min=1e-6)
    return lut.contiguous(), lut.square().sum(dim=1).contiguous()


def encode(src, matrix, lut, norms, library):
    size, rows, width = src.shape
    x = (src.float().reshape(size*rows, -1, 256) @ matrix).reshape(-1, width)
    row = x.square().mean(1).sqrt().clamp_(min=1e-8)
    rel = (x / row[:, None]).reshape(len(x), -1, 64).square().mean(-1)
    rel = rel.sqrt().clamp_(1e-6, 448.).to(torch.float8_e4m3fn)
    scaled = (x / (row[:, None] * rel.float()).repeat_interleave(64, -1)).contiguous()
    n, t = len(x), width // 2
    state = torch.zeros(n, device=x.device, dtype=torch.int32)
    back = torch.empty((t, n, 32), device=x.device, dtype=torch.uint8)
    edges = torch.empty((n, t), device=x.device, dtype=torch.int32)
    ptrs = [ctypes.c_void_p(v.data_ptr()) for v in (scaled, lut, norms, state, back, edges)]
    rc = library.encode(*ptrs, n, t, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc:
        raise RuntimeError(f"CUDA encoding failed ({rc})")
    codes = edges & 15
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).byte()
    return {"weight": packed.reshape(size, rows, -1),
            "weight_s_rel": rel.reshape(size, rows, -1),
            "weight_s_channel": row.half().reshape(size, rows)}


def rebuild(layer, bf, int4, dest, library, matrix, lut, norms):
    name = filename(layer + 2)
    with safe_open(int4/name, framework="pt", device="cpu") as f:
        tensors = {k: f.get_tensor(k).clone() for k in f.keys() if ".moe_mlp.W_" not in k}
    desc = dict(format="qtip_tcq_2bit", group_size=64, convrot_groupsize=256,
                convrot=True, num_experts=4096, trellis_l=10, trellis_s=64, trellis_v=2, trellis_r=2)
    with safe_open(bf/name, framework="pt", device="cpu") as f:
        for bank, rows, width in (("down", 512, 2048), ("gate_up", 4096, 512)):
            key = f"block.layers.{layer}.mlp.moe_mlp.W_{bank}"
            w = f.get_tensor(key)
            if tuple(w.shape) != (4096, rows, width) or w.dtype != torch.bfloat16:
                raise ValueError(f"unexpected BF16 tensor {key}")
            tensors[key+".comfy_quant"] = torch.tensor(list(json.dumps(desc).encode()), dtype=torch.uint8)
            tensors[key+".weight_codebook_qtip"] = lut.cpu().clone()
            batch = (1 << 25) // (rows * width)
            for begin in range(0, 4096, batch):
                out = encode(w[begin:begin+batch].cuda(), matrix, lut, norms, library)
                for field, data in out.items():
                    k = key+"."+field
                    if begin == 0:
                        tensors[k] = torch.empty((4096, *data.shape[1:]), dtype=data.dtype)
                    tensors[k][begin:begin+batch].copy_(data)
            sc = tensors[key+".weight_s_channel"]
            if not (torch.isfinite(sc).all() and (sc > 0).all()):
                raise ValueError("invalid scales")
    tmp = dest/(name+".tmp")
    save_file(tensors, tmp)
    publish(tmp, dest/name)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("bf16", "int4", "output"):
        ap.add_argument("--"+flag, type=Path, required=True)
    args = ap.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("LICENSE", "NOTICE", "config.json"):
        shutil.copyfile(args.bf16/name, dest/name)
    shutil.copyfile(args.int4/"audio_latent_stats.safetensors", dest/"audio_latent_stats.safetensors")
    for i in (1, 2, 3, 40, 41):
        name = filename(i)
        tmp = dest/(name+".tmp")
        shutil.copyfile(args.int4/name, tmp)
        publish(tmp, dest/name)
    library = ctypes.CDLL(str(Path(__file__).resolve().with_name("vit.so")))
    torch.cuda.set_per_process_memory_fraction(.36)
    matrix = rotation("cuda:0")
    lut, norms = codebook("cuda:0")
    for layer in range(2, 38):
        rebuild(layer, args.bf16, args.int4, dest, library, matrix, lut, norms)
    weights, size = {}, 0
    for i in range(1, 42):
        name = filename(i)
        size += (dest/name).stat().st_size
        with safe_open(dest/name, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in weights:
                    raise ValueError(f"duplicate {k}")
                weights[k] = name
    (dest/"model.safetensors.index.json").write_text(
        json.dumps(dict(metadata=dict(total_size=size), weight_map=weights), indent=1)+"\n")


if __name__ == "__main__":
    main()
