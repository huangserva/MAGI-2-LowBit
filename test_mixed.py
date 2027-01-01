"""Offline tests for a real mixed package. Run with -I -B on Linux after prepare.py."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1", HF_HUB_OFFLINE="1")
sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))
import numpy as np
import torch
import triton
import triton.language as tl
from backend import dmd2, hm_kernels as kn, loader4090 as ld, lowbit4090 as lb
from backend import mixed_kernels as mk, mixed_layout as ml, stream, weights
from backend.unpack import _e4m3


def rejects(fn, expected):
    try:
        fn()
    except ValueError as exc:
        assert expected in str(exc), exc
        return
    raise AssertionError("Accepted an invalid " + expected)


@triton.jit
def _decode_bytes(Q1, Q15, Q2, R, B1, B15, B2, C, T, Slot, Out, K: tl.constexpr):
    # Inspect the production bit reader in FP32, before BF16 rounding and INT8 conversion.
    row = tl.program_id(0)
    t = tl.load(T + row).to(tl.int32)
    u = tl.load(Slot + row).to(tl.int32) * K + tl.arange(0, K)
    v = mk._values(Q1, Q15, Q2, R, B1, B15, B2, t, u, K)
    g = tl.load(C + row).to(tl.float32) + tl.zeros((K,), tl.float32)
    if t == 2:
        g *= _e4m3(tl.load(R + u // 64))
    tl.store(Out + row*K + tl.arange(0, K), v*g)


def reference(q, tier):
    # Shift a symbol at a time. Q2 stores low nibble first, Q1/1.5 are MSB first.
    data = bytes(q.tolist())
    if tier == 2:
        symbols = [v for byte in data for v in (byte & 15, byte >> 4)]
        state = 0
        for v in symbols:
            state = ((state & 15) << 4) | ((state & 48) << 4) | v
            yield state
    else:
        bits = "".join(f"{x:08b}" for x in data)
        width = tier + 2
        for end in range(width, len(bits)+1, width):
            yield int(bits[max(0, end-12+tier):end], 2)


def sample(f, group, p, bank):
    records = {name[len(p)+1:]: (shape, dt, pos) for name, shape, dt, pos, *_ in group
               if name.startswith(p+".")}

    def read(field, index=0, count=None):
        shape, dt, pos = records[field]
        n = dt.itemsize
        f.seek(pos + index*n)
        data = bytearray(f.read(n*(np.prod(shape) if count is None else count)))
        return torch.frombuffer(data, dtype=dt)

    # Choose a nonzero span with all tiers, so all prefix offsets must be subtracted.
    ids, slots = bank.parts[6:8]
    a = next(a for a in range(16, 4096, 16) if len(set(ids[a:a+16].tolist())) == 3)
    n, k = bank.parts[8].shape[1], bank.meta[0]
    start = bank.prefix[a]
    tags = ids[a:a+16]
    local = slots[a:a+16] - torch.tensor([start[t] for t in tags], dtype=torch.int16)
    books = [read("weight_codebook_"+t).view(-1, 2) for t in ml.TIERS]
    for r in (0, n-1):
        codes = [[], [], []]
        rel, channel, expected = [], [], []
        for j, tier in enumerate(tags.tolist()):
            s = int(slots[a+j])
            size = k*(tier+2)//16
            assert len(codes[tier]) == local[j]
            q = read("weight_"+ml.TIERS[tier], (s*n+r)*size, size)
            codes[tier].append(q)
            g = read("weight_s_channel", (a+j)*n+r, 1)
            channel.append(g)
            gain = g.float()
            if tier == 2:
                scale = read("weight_s_rel_q2", (s*n+r)*(k//64), k//64)
                rel.append(scale.view(torch.uint8))
                gain = gain * scale.float().repeat_interleave(64)
            expected.append(books[tier][list(reference(q, tier))].flatten() * gain)
        out = torch.empty(16, k)
        _decode_bytes[(16,)](*(torch.cat(q) for q in codes), torch.cat(rel), *books,
                             torch.cat(channel), tags, local, out, k)
        torch.testing.assert_close(out, torch.stack(expected), rtol=0, atol=0)
    print("L3 FP32 exact", p, "first and last rows, span", a, "values", 32*k)


def routing():
    torch.manual_seed(42)
    counts = []
    for _ in range(16):
        x, w, b = torch.randn(71, 512), torch.randn(256, 512), torch.randn(256)
        order, prob, c = kn.route(x, w, b, 8, 1.)
        scores = torch.sigmoid(x @ w.T)
        idx = (scores+b).topk(8, dim=1).indices
        choice = scores.gather(1, idx)
        torch.testing.assert_close(prob[order.argsort()].view_as(choice),
                                   choice / choice.sum(1, keepdim=True))
        assert torch.equal(idx.flatten()[order.long()], torch.arange(256).repeat_interleave(c))
        counts.append(c.numpy())
    tab, spans = kn.plan(np.stack(counts).astype(np.int64), 64, 16)
    recovered = np.zeros((16, 256), dtype=int)
    for h, a, z, i, j in spans:
        assert 0 <= a-256*h < z-256*h <= 256
        for start, end, local in tab[i:j]:
            recovered[h, a-256*h+local] += end-start
    assert np.array_equal(recovered, counts)
    print("CPU routing and span reconstruction OK, synthetic tokens", recovered.sum())


def test(root, patch_path):
    assert not mk.Fast((1., 1., 1.), fast=False, fused_gate=True).fused_gate
    assert not mk.Fast((1., 1., 1.), fast=True, fused_gate=False).fused_gate
    assert mk.Fast((1., 1., 1.), fast=True, fused_gate=True).fused_gate
    files = weights.inspect_checkpoint(root)
    checks = {}
    specs, gpu, host = ld.plan(files, 40, 87, checks=checks)
    assert specs.variant and len(specs.gains) == 36
    sizes, loc = ld.slabs(specs)
    assert sum(sizes) == host and gpu <= 38*ld.G
    end = [0]*len(sizes)
    for group in specs:
        for key, _, _, _, n, tier in group:
            if tier == "host":
                j, off = loc[key]
                assert off+n <= sizes[j] and off % 256 == 0
                end[j] += n
    assert all(0 < used <= size < 2*used for used, size in zip(end, sizes))
    print(specs.variant, "GPU", gpu, "pinned", host, "raw pinned", sum(end))
    adapters = dmd2.load_cpu(patch_path)
    cfg = stream.config().arch_config
    for i in range(2, 38):
        handle = lb.Shard()
        handle.alpha = specs.gains[i]
        group = specs[i+1]
        with files[i+1].open("rb") as f:
            for key, shape, dt, pos, n, _ in group:
                if key.endswith((".comfy_quant", ".tier_id", ".tier_slot")):
                    assert n <= 65536
                    f.seek(pos)
                    v = torch.frombuffer(bytearray(f.read(n)), dtype=dt).reshape(shape)
                else:
                    v = torch.empty(shape, dtype=dt, device="meta")
                handle.values[key] = v
            with torch.device("meta"):
                layer = stream.m.TransformerLayer(cfg, i)
            stream._load(handle, layer, f"block.layers.{i}.", torch.device("meta"))
            adapters[i].validate(layer)
            moe = layer.mlp.moe_mlp
            gate, down = moe.source_W_gate_up, moe.source_W_down
            assert gate.prefix == down.prefix and gate.output_gain is None
            assert down.output_gain == specs.gains[i] == mk.Fast(down.output_gain).alpha
            for bank in (gate, down):
                for a in range(0, 4096, 16):
                    issued = ml.issue(bank, a, a+16, "meta")
                    for t in range(3):
                        length = bank.prefix[a+16][t] - bank.prefix[a][t]
                        if length:
                            assert issued[t].shape == (length, bank.parts[8].shape[1],
                                                       (t+2)*bank.meta[0]//16)
                        else:
                            assert issued[t].numel() == 1
            if i == 3:
                for name, bank in (("gate_up", gate), ("down", down)):
                    sample(f, group, f"block.layers.3.mlp.moe_mlp.W_{name}", bank)
    print("36 layers / 72 banks / 144 adapter targets / 18432 spans OK")
    layouts = {i: checks[files[i+1]].layout for i in range(2, 38)}
    def bind():
        ml.bind(files, layouts, ld.ShardCheck, checks)
    with patch.object(checks[files[4]], "expected", "0"*64):
        rejects(bind, "source file SHA")
    with patch.dict(layouts[3][0], v2_contract="bad"):
        rejects(bind, "decision")
    with patch.dict(layouts, {3: (layouts[3][0], bytes(4096))}):
        rejects(bind, "tier_id")
    row = dict(tier_counts=dict(zip(ml.TIERS, (1, 1, 4094))), alpha=dict.fromkeys(ml.TIERS, 1))
    for v in (1., float("inf"), float("nan"), 0., -1.):
        row["alpha"]["q1"] = v
        rejects(lambda: ml.gains(row, (1, 1, 4094), False), "gain")
    row = dict(tier_counts=dict(zip(ml.TIERS, (0, 2, 4094))),
               alpha=dict(q1=1., q15=1.2, q2=1.1))
    rejects(lambda: ml.gains(row, (0, 2, 4094), False), "counts")
    assert ml.gains(row, (0, 2, 4094), True) == (1., 1.2, 1.1)
    rejects(lambda: ml.tier_order(bytes(4096), [0]*4096), "tier order")
    original = os.pread
    def corrupt(fd, n, offset):
        return original(fd, n, offset).replace(ml.FMT.encode(), b"?"*len(ml.FMT))
    with patch.object(os, "pread", corrupt):
        rejects(lambda: list(ld.header(files[4])), "unknown format")
    with patch.object(os, "pread", lambda fd, n, offset:
                      original(fd, n, offset).replace(b'"rot_in_seed":12345', b'"rot_in_seed":12346')):
        rejects(lambda: list(ld.header(files[4])), "comfy_quant")
    with files[4].open("rb") as f:
        import json
        start = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(start))
        meta = head.pop("__metadata__")
        key = "block.layers.3.mlp.moe_mlp.W_gate_up"
        head[key+".weight_q15"]["shape"][-1] += 1
        rejects(lambda: ml.inspect(f, head, start+8, meta, lb.FORMATS), key)
    print("rejection checks OK")
    routing()
    assert not torch.cuda.is_initialized()
    print("CPU PASS", specs.variant)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dmd2", type=Path, required=True)
    opts = parser.parse_args()
    torch.set_num_threads(2)
    test(opts.model, opts.dmd2)
