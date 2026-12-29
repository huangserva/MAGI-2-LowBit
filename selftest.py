"""Decode the first complete MoE layer without PyTorch, CUDA or pickle."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REFERENCE = json.loads(Path(__file__).with_name("reference.json").read_text())


def tensor(path, offset, item, tag, shape, dtype):
    begin, end = item["data_offsets"]
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if (item["dtype"] != tag or tuple(item["shape"]) != shape or begin < 0
            or end - begin != size or offset + end > path.stat().st_size):
        raise ValueError("invalid tensor layout")
    return np.memmap(path, mode="r", dtype=dtype, offset=offset + begin, shape=shape)


def decode(q, relative, channel, table):
    # E4M3FN -> IEEE half exponent shift, then restore the bias in FP32.
    r = relative.astype(np.uint16)
    half = ((r & 127) << 7) | ((r & 128) << 8)
    scale = (half.view(np.float16).astype(np.float32) * 256) * channel[..., None]
    current = q.astype(np.uint16)
    prev = np.zeros_like(current)
    prev[..., 1:] = current[..., :-1]
    edges = np.empty((*q.shape, 2), dtype=np.uint16)
    edges[..., 0] = ((prev & 3) << 8) | (prev & 240) | (current & 15)
    edges[..., 1] = ((prev & 48) << 4) | ((current & 15) << 4) | (current >> 4)
    values = table[edges].reshape(*scale.shape, 64)
    values *= scale[..., None]
    if not np.isfinite(values).all() or ((r & 127) == 127).any():
        raise ValueError("nonfinite weights")
    # BF16 round-to-nearest-even. Keep raw bits, including signed zero.
    bits = values.view(np.uint32)
    bits += 32767 + ((bits >> 16) & 1)
    return (bits >> 16).astype("<u2")


def check(root):
    if sys.byteorder != "little":
        raise RuntimeError("requires little-endian storage")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = [root / f"model-{i:05d}-of-00041.safetensors" for i in range(1, 42)]
    if set(index["weight_map"].values()) != {p.name for p in shards} or sum(
            p.stat().st_size for p in shards) != index["metadata"]["total_size"]:
        raise ValueError("check the index and all 41 files")
    path = shards[3]
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < 2**24:
            raise ValueError("bad header")
        header = json.loads(f.read(n))
    for key, rows, width in (("down", 512, 2048), ("gate_up", 4096, 512)):
        prefix = f"block.layers.2.mlp.moe_mlp.W_{key}."

        def read(field, tag, shape, dtype):
            if index["weight_map"][prefix + field] != path.name:
                raise ValueError("incorrect shard")
            return tensor(path, 8+n, header[prefix + field], tag, shape, dtype)

        packed = read("weight", "U8", (4096, rows, width//4), "u1")
        rel = read("weight_s_rel", "F8_E4M3", (4096, rows, width//64), "u1")
        channel = read("weight_s_channel", "F16", (4096, rows), "<f2")
        lut = read("weight_codebook_qtip", "F32", (1024, 2), "<f4")
        digest = hashlib.sha256()
        for i in range(0, 4096, 4):
            digest.update(decode(packed[i:i+4], rel[i:i+4], channel[i:i+4], lut))
        print(key, rows * width * 4096, digest.hexdigest(), flush=True)
        if digest.hexdigest() != REFERENCE[key]:
            raise ValueError(f"{key} BF16 mismatch")
    print("PASS: 4096 experts, 12884901888 BF16 values")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
