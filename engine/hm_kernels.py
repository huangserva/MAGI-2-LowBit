# Hearmeman24/HmAI 75fc074 · mesmerlord · FlashInfer (Apache-2.0 layout) · 本地 4090 QTIP 适配，非商用
"""Original HmAI design (adapted here for QTIP with a separate row decoder): fused expert and dense kernels for MAGI-2's INT4-ConvRot weights on RTX PRO 6000 / 5090 (sm_120).

The 4-bit weights are read inside the multiply, so there is no unpack pass. Rows are gathered inside the first multiply,
SwiGLU runs in its epilogue, and each routed result lands in its own slot, summed once per token.

Derived from mesmerlord/ComfyUI-MAGI2Wrapper (backend/grouped.py, unpack.py, stream.py; MAGI Model Community License v1.0,
non-commercial) and FlashInfer's sm120_d512 kernel layout (Apache-2.0). Changed 2026-12: number formats, fusion, scheduling.
"""
import collections
import re

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# mode:  bf16  BF16 x BF16, FP32 sums        fp16  FP16 x FP16, FP16 sums inside each SB-wide block of K
#        mix   FP16 sums per BK, FP32 total  fp16w FP16 x FP16, FP32 sums          int8  INT8 x INT8, exact INT32 sums


@triton.jit
def _nib(p, MODE: tl.constexpr):
    """Signed nibbles [R, C] -> [R, 2C]. The low nibble is the first element."""
    v = tl.load(p).to(tl.int32)
    x = tl.interleave(((v & 15) ^ 8) - 8, v >> 4)
    if MODE == "int8":
        y = x.to(tl.int8)
    elif MODE == "bf16":
        y = x.to(tl.bfloat16)
    else:
        y = x.to(tl.float16)
    return y


@triton.jit
def _wide(p, PACKED: tl.constexpr, MODE: tl.constexpr):
    if PACKED:
        w = _nib(p, MODE)
    else:
        w = tl.load(p)
    return w


@triton.jit
def _gemm(A, live, SA, W, BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, SB: tl.constexpr,
          MODE: tl.constexpr, PACKED: tl.constexpr, MASK: tl.constexpr):
    """A [BM, BK] and W [BN, BK or BK/2] point at K = 0. SA [BM] points at each row's scales, one per SB columns."""
    PK: tl.constexpr = 2 if PACKED else 1
    NB: tl.constexpr = K // SB
    if PACKED == 2:  # each byte is two INT8 values, low nibble x16 and high nibble x16: no unpacking, A is de-interleaved
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for i in range(0, K // (2 * BK)):
            v = tl.load(W + i * BK)
            x = tl.load(A + i * 2 * BK, mask=live[:, None], other=0)
            acc = tl.dot(x, tl.trans(v << 4), acc, out_dtype=tl.int32)
            x = tl.load(A + i * 2 * BK + BK, mask=live[:, None], other=0)
            acc = tl.dot(x, tl.trans((v >> 4) << 4), acc, out_dtype=tl.int32)
        out = acc.to(tl.float32) * (tl.load(SA, mask=live, other=0.0) * 0.0625)[:, None]
    elif MODE == "int8" and NB > 4:  # many small blocks: scale and add after every multiply, so the loads stay pipelined
        out = tl.zeros((BM, BN), dtype=tl.float32)
        for i in range(0, K // BK):
            k = i * BK
            if MASK:
                x = tl.load(A + k, mask=live[:, None], other=0)
            else:
                x = tl.load(A + k)
            w = _wide(W + k // PK, PACKED, MODE)
            s = tl.load(SA + k // SB, mask=live, other=0.0)
            out += tl.dot(x, tl.trans(w), out_dtype=tl.int32).to(tl.float32) * s[:, None]
    elif MODE == "int8" or MODE == "fp16":
        out = tl.zeros((BM, BN), dtype=tl.float32)
        for b in tl.static_range(NB):
            if MODE == "int8":
                acc = tl.zeros((BM, BN), dtype=tl.int32)
            else:
                acc = tl.zeros((BM, BN), dtype=tl.float16)
            for i in range(0, SB // BK):
                k = b * SB + i * BK
                if MASK:
                    x = tl.load(A + k, mask=live[:, None], other=0)
                else:
                    x = tl.load(A + k)
                w = _wide(W + k // PK, PACKED, MODE)
                if MODE == "int8":
                    acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
                else:
                    acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.float16)
            if MODE == "int8":
                s = tl.load(SA + b, mask=live, other=0.0)
                out += acc.to(tl.float32) * s[:, None]
            else:
                out += acc.to(tl.float32)
    else:
        out = tl.zeros((BM, BN), dtype=tl.float32)
        for i in range(0, K // BK):
            k = i * BK
            if MASK:
                x = tl.load(A + k, mask=live[:, None], other=0)
            else:
                x = tl.load(A + k)
            w = _wide(W + k // PK, PACKED, MODE)
            if MODE == "mix":
                out += tl.dot(x, tl.trans(w), out_dtype=tl.float16).to(tl.float32)
            else:
                out = tl.dot(x, tl.trans(w), out)
    return out


@triton.jit
def _rot256(v, H16, R: tl.constexpr):
    """ConvRot's 256-wide transform of FP16 [R, 256] rows, factored as H16 X H16."""
    i = tl.arange(0, 16)
    h = tl.load(H16 + i[:, None] * 16 + i[None, :])
    a = tl.dot(tl.reshape(v, (R * 16, 16)), h, out_dtype=tl.float16)
    a = tl.reshape(tl.permute(tl.reshape(a, (R, 16, 16)), (0, 2, 1)), (R * 16, 16))
    a = tl.dot(a, h, out_dtype=tl.float16)
    return tl.reshape(tl.permute(tl.reshape(a, (R, 16, 16)), (0, 2, 1)), (R, 256))


@triton.jit
def _first(X, SX, Order, Q, S, Tiles, t0, H, SH, H16,
           K: tl.constexpr, HID: tl.constexpr, STRIDE: tl.constexpr, SSTRIDE: tl.constexpr,
           BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, SB: tl.constexpr,
           MODE: tl.constexpr, OUT: tl.constexpr, PACKED: tl.constexpr):
    """Gather + 4-bit gate/up multiply + SwiGLU. OUT int8 also rotates and quantizes the 2048-wide hidden rows."""
    C: tl.constexpr = HID // BH
    pid = tl.program_id(0)
    tile = pid // C
    c = (pid + tile) % C
    t = Tiles + (t0 + tile) * 3
    start = tl.load(t)
    end = tl.load(t + 1)
    e = tl.load(t + 2).to(tl.int64)
    r = start + tl.arange(0, BM)
    live = r < end
    if Order is None:
        tok = r.to(tl.int64)
    else:
        tok = (tl.load(Order + r, mask=live, other=0) >> 3).to(tl.int64)
    n = tl.arange(0, 2 * BH)
    # Neighbouring output columns are the gate and up rows of one hidden unit.
    row = e * (2 * HID) + c * BH + (n >> 1) + (n & 1) * HID
    A = X + tok[:, None] * STRIDE + tl.arange(0, BK)[None, :]
    PK: tl.constexpr = 2 if PACKED else 1
    WB: tl.constexpr = BK if PACKED == 2 else BK // PK
    W = Q + row[:, None] * (K // PK) + tl.arange(0, WB)[None, :]
    if MODE == "int8":
        SA = SX + tok * SSTRIDE
    else:
        SA = X
    y = _gemm(A, live, SA, W, BM, 2 * BH, K, BK, SB, MODE, PACKED, True) * tl.load(S + row)[None, :]
    if Order is not None and MODE == "bf16":
        y = y.to(tl.bfloat16).to(tl.float32)
    g, u = tl.split(tl.reshape(y, (BM, BH, 2)))
    g = tl.minimum(g, 7.0)
    u = tl.clamp(u, -7.0, 7.0)
    h = g * tl.sigmoid(1.702 * g) * (u + 1.0)
    m = (tile * BM + tl.arange(0, BM)).to(tl.int64)
    dst = H + m[:, None] * HID + c * BH + tl.arange(0, BH)[None, :]
    if OUT == "int8":
        z = _rot256(h.to(tl.float16), H16, BM).to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(z), axis=1), 1e-20) * (1.0 / 127.0)
        tl.store(dst, libdevice.rint(z * (1.0 / s)[:, None]).to(tl.int8))
        tl.store(SH + m * C + c, s)
    elif OUT == "half":  # the 16-wide half of the rotation is local to this tile, the other half is already in the weights
        i = tl.arange(0, 16)
        h16 = tl.load(H16 + i[:, None] * 16 + i[None, :])
        z = tl.reshape(tl.dot(tl.reshape(h.to(tl.float16), (BM * (BH // 16), 16)), h16, out_dtype=tl.float16), (BM, BH)).to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(z), axis=1), 1e-20) * (1.0 / 127.0)
        tl.store(dst, libdevice.rint(z * (1.0 / s)[:, None]).to(tl.int8))
        tl.store(SH + m * C + c, s)
    elif OUT == "bf16":
        tl.store(dst, h.to(tl.bfloat16))
    else:
        tl.store(dst, h.to(tl.float16))


@triton.jit
def _second(H, SH, W, SW, Order, Wt, Tiles, t0, Out,
            K: tl.constexpr, D: tl.constexpr, SSTRIDE: tl.constexpr, OSTRIDE: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SB: tl.constexpr,
            MODE: tl.constexpr, PACKED: tl.constexpr, ADD: tl.constexpr,
            Tiers=None, Gain1=1., Gain15=1., Gain2=1.):
    """Down multiply + routing weight. Results go to slot order[row], or straight to row when Order is None."""
    C: tl.constexpr = D // BN
    PK: tl.constexpr = 2 if PACKED else 1
    pid = tl.program_id(0)
    tile = pid // C
    c = (pid + tile) % C
    t = Tiles + (t0 + tile) * 3
    start = tl.load(t)
    end = tl.load(t + 1)
    e = tl.load(t + 2).to(tl.int64)
    r = start + tl.arange(0, BM)
    live = r < end
    m = (tile * BM + tl.arange(0, BM)).to(tl.int64)
    n = c * BN + tl.arange(0, BN)
    row = e * D + n
    A = H + m[:, None] * K + tl.arange(0, BK)[None, :]
    B = W + row[:, None] * (K // PK) + tl.arange(0, BK // PK)[None, :]
    if MODE == "int8":
        SA = SH + m * SSTRIDE
    else:
        SA = H
    y = _gemm(A, live, SA, B, BM, BN, K, BK, SB, MODE, PACKED, False)
    if SW is not None:
        y = y * tl.load(SW + row)[None, :]
    if Tiers is not None:
        tier = tl.load(Tiers + e)
        y = y * tl.where(tier == 0, Gain1, tl.where(tier == 1, Gain15, Gain2))
    if Order is None:
        dst = r.to(tl.int64)
    else:
        dst = tl.load(Order + r, mask=live, other=0).to(tl.int64)
        if MODE == "bf16":
            y = y.to(tl.bfloat16).to(tl.float32)
        y = y * tl.load(Wt + r, mask=live, other=0.0)[:, None]
    p = Out + dst[:, None] * OSTRIDE + n[None, :]
    if ADD:
        y = y + tl.load(p, mask=live[:, None], other=0.0).to(tl.float32)
    if ADD == 2 or (Order is not None and MODE == "bf16"):  # sums over several passes stay in FP32
        tl.store(p, y, mask=live[:, None])
    else:
        tl.store(p, y.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _combine(Slots, Out, D: tl.constexpr, STRIDE: tl.constexpr):
    """Sum a token's eight weighted expert results in a fixed order."""
    t = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    for k in tl.static_range(8):
        acc += tl.load(Slots + (t * 8 + k) * D + n).to(tl.float32)
    tl.store(Out + t * STRIDE + n, acc.to(tl.bfloat16))


@triton.jit
def _unrotate(Q, S, H16, Out, K: tl.constexpr, R: tl.constexpr, OUT: tl.constexpr):
    """Nibbles in ConvRot's basis -> 16-bit weights in the normal basis. The transform itself is exact in FP16."""
    C: tl.constexpr = K // 256
    pid = tl.program_id(0)
    rows = ((pid // C) * R + tl.arange(0, R)).to(tl.int64)
    blk = pid % C
    # Decode by column index: in Triton 3.6 a reshape straight after tl.interleave returns the wrong element order.
    c = tl.arange(0, 256)
    b = tl.load(Q + rows[:, None] * (K // 2) + blk * 128 + (c >> 1)[None, :]).to(tl.int32)
    v = ((((b >> ((c & 1) * 4)[None, :]) & 15) ^ 8) - 8).to(tl.float16)
    y = _rot256(v, H16, R).to(tl.float32) * tl.load(S + rows)[:, None]
    dst = Out + rows[:, None] * K + blk * 256 + c[None, :]
    if OUT == "bf16":
        tl.store(dst, y.to(tl.bfloat16))
    else:
        tl.store(dst, y.to(tl.float16))


@triton.jit
def _rotate_in(X, H16, Out, SX, rows, N: tl.constexpr, G: tl.constexpr, R: tl.constexpr, OUT: tl.constexpr, PAIRS: tl.constexpr = 0):
    """BF16 rows -> rotated FP16, or rotated INT8 with one scale per G columns.
    PAIRS P stores the even columns of every 2P-wide block before the odd ones, to match split nibbles."""
    C: tl.constexpr = N // G
    B: tl.constexpr = G // 256
    pid = tl.program_id(0)
    row = ((pid // C) * R + tl.arange(0, R)).to(tl.int64)
    live = row < rows
    c = pid % C
    off = row[:, None] * N + c * G + tl.arange(0, G)[None, :]
    x = tl.load(X + off, mask=live[:, None], other=0.0).to(tl.float16)
    z = tl.reshape(_rot256(tl.reshape(x, (R * B, 256)), H16, R * B), (R, G))
    if OUT == "int8":
        z = z.to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(z), axis=1), 1e-20) * (1.0 / 127.0)
        if PAIRS:
            j = tl.arange(0, G)
            off = row[:, None] * N + c * G + ((j // (2 * PAIRS)) * (2 * PAIRS) + (j % (2 * PAIRS)) // 2 + (j & 1) * PAIRS)[None, :]
        tl.store(Out + off, libdevice.rint(z * (1.0 / s)[:, None]).to(tl.int8), mask=live[:, None])
        tl.store(SX + row * C + c, s, mask=live)
    else:
        tl.store(Out + off, z, mask=live[:, None])


@triton.jit
def _half_unrotate(Q, H16, Out, K: tl.constexpr, R: tl.constexpr):
    """Undo the 16-block half of ConvRot's 256-wide rotation. Sums of 16 signed nibbles fit INT8, so nothing is lost
    (only all sixteen at -8 with matching signs would clip, by 1/128). The row scale of the result is a quarter of S."""
    pid = tl.program_id(0)
    C: tl.constexpr = K // 256
    row = (pid // C * R + tl.arange(0, R)).to(tl.int64)
    c = pid % C
    j = tl.arange(0, 256)
    b = tl.load(Q + row[:, None] * (K // 2) + c * 128 + (j >> 1)[None, :]).to(tl.int32)
    v = tl.where((j & 1)[None, :] == 0, ((b & 15) ^ 8) - 8, b >> 4).to(tl.float16)
    i = tl.arange(0, 16)
    h = tl.load(H16 + i[:, None] * 16 + i[None, :])
    v = tl.reshape(tl.permute(tl.reshape(v, (R, 16, 16)), (0, 2, 1)), (R * 16, 16))
    v = tl.dot(v, h, out_dtype=tl.float16) * 4.0
    v = tl.reshape(tl.permute(tl.reshape(v, (R, 16, 16)), (0, 2, 1)), (R, 256))
    tl.store(Out + row[:, None] * K + c * 256 + j[None, :], tl.clamp(v, -128.0, 127.0).to(tl.int8))


@triton.jit
def _route(X, RH, RL, Bias, Ids, Val, Norm, S, scale, H: tl.constexpr, E: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """Router scores, top-8 on biased scores, and the unbiased scores of the picks, for BM tokens of one head.
    The FP32 router weight is split into two BF16 parts, so tensor cores keep about 16 bits of it."""
    pid = tl.program_id(0)
    h = pid % H
    t = ((pid // H) * BM + tl.arange(0, BM)).to(tl.int64)
    live = t < S
    e = tl.arange(0, E)
    k = tl.arange(0, BK)[None, :]
    px = X + (t * H + h)[:, None] * D + k
    pr = (h * E + e)[:, None] * D + k
    acc = tl.zeros((BM, E), dtype=tl.float32)
    for i in range(0, D // BK):
        x = tl.load(px + i * BK, mask=live[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(tl.load(RH + pr + i * BK)), acc)
        acc = tl.dot(x, tl.trans(tl.load(RL + pr + i * BK)), acc)
    s = tl.sigmoid(acc)
    b = s + tl.load(Bias + h * E + e)[None, :]
    total = tl.zeros((BM,), dtype=tl.float32)
    dst = h.to(tl.int64) * S * 8 + t * 8
    for j in tl.static_range(8):
        m = tl.argmax(b, axis=1)
        hit = e[None, :] == m[:, None]
        v = tl.sum(tl.where(hit, s, 0.0), axis=1)
        b = tl.where(hit, -1e30, b)
        total += v
        tl.store(Ids + dst + j, (h * E + m).to(tl.int16), mask=live)
        tl.store(Val + dst + j, v, mask=live)
    tl.store(Norm + h.to(tl.int64) * S + t, scale / tl.maximum(total, 1e-12), mask=live)


@triton.jit
def _expand(Q, Out, MODE: tl.constexpr, BLOCK: tl.constexpr):
    """Nibbles -> dense INT8 or 16-bit integers, unscaled. Only used to price the in-loop decode."""
    base = tl.program_id(0) * BLOCK
    v = tl.load(Q + base + tl.arange(0, BLOCK)).to(tl.int32)
    x = tl.interleave(((v & 15) ^ 8) - 8, v >> 4)
    out = Out + base * 2 + tl.arange(0, BLOCK * 2)
    if MODE == "int8":
        tl.store(out, x.to(tl.int8))
    elif MODE == "bf16":
        tl.store(out, x.to(tl.bfloat16))
    else:
        tl.store(out, x.to(tl.float16))


@triton.jit
def _peak(P, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, REP: tl.constexpr, MODE: tl.constexpr):
    """Raw multiply rate: the same tiles over and over, no memory traffic."""
    a = tl.load(P + tl.arange(0, M)[:, None] * K + tl.arange(0, K)[None, :])
    b = tl.load(P + tl.arange(0, N)[:, None] * K + tl.arange(0, K)[None, :])
    if MODE == "int8":
        acc = tl.zeros((M, N), dtype=tl.int32)
    elif MODE == "fp16":
        acc = tl.zeros((M, N), dtype=tl.float16)
    else:
        acc = tl.zeros((M, N), dtype=tl.float32)
    for i in range(0, REP):
        if MODE == "fp16":
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float16)
        elif MODE == "int8":
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Out + tl.program_id(0), tl.sum(tl.sum(acc.to(tl.float32), axis=1), axis=0))


DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "mix": torch.float16, "fp16w": torch.float16, "int8": torch.int8}


def instructions(k):
    """Which tensor-core instructions a launched kernel really contains. Empty means Triton fell back to plain maths."""
    return dict(collections.Counter(re.findall(r"mma\.sync\.aligned\.(\S+)", k.asm["ptx"])))


def h16(device):
    h4 = 1 - 2 * torch.eye(4).flip(1)
    return (torch.kron(h4, h4) / 4).to(device=device, dtype=torch.float16).contiguous()


def plan(counts, bm, batch):
    """Row tiles of every head. counts [H, E]; rows of a head are sorted by expert.
    Returns an int32 table [start, end, expert in batch] and [(head, first expert, last expert, first tile, last tile)]."""
    H, E = counts.shape
    n = ((counts + bm - 1) // bm).ravel()
    total = int(n.sum())
    first = np.concatenate([[0], np.cumsum(n)])
    g = np.repeat(np.arange(H * E), n)
    stop = np.cumsum(counts, 1)
    s = (stop - counts).ravel()[g] + (np.arange(total) - first[g]) * bm
    tab = np.stack([s, np.minimum(s + bm, stop.ravel()[g]), g % E % batch], 1).astype(np.int32)
    spans = []
    for h in range(H):
        for lo in range(0, E, batch):
            a, b = int(first[h * E + lo]), int(first[h * E + min(E, lo + batch)])
            if b > a:
                spans.append((h, h * E + lo, h * E + min(E, lo + batch), a, b))
    return tab, spans


class Fused:
    """Routed experts of one MoE layer. All options are per instance so a race can hold several.

    predecode expands the 4-bit weights to INT8 once per bank batch. lanes > 1 alternates the row chunks between that many
    CUDA streams, so the tail of one multiply is filled by the next chunk and small chunks can stay in the L2 cache.
    predecode "split" multiplies packed bytes directly. half runs the second multiply in INT8 with half-unrotated weights."""

    def __init__(self, mode="fp16", bm=128, bh=64, bn=128, bk=64, sb1=512, sb2=2048, rows=8192, split=False,
                 warps=(4, 4), stages=(3, 3), unrot_rows=8, mode2=None, predecode=False, lanes=1, bk2=None, half=False, fused_route=False):
        self.mode, self.mode2 = mode, mode2 or mode
        self.bm, self.bh, self.bn, self.bk, self.bk2, self.sb1, self.sb2 = bm, bh, bn, bk, bk2 or bk, sb1, sb2
        self.rows, self.split, self.warps, self.stages, self.unrot_rows = rows, split, warps, stages, unrot_rows
        self.half, self.fused_route = half, fused_route
        if half:
            self.mode2, self.sb2 = "int8", bh
        elif self.mode2 == "int8":
            self.sb2 = 256
            if not split:  # rotate and quantize in the first multiply's epilogue, which needs 256 hidden columns
                self.bh = 256
        assert not (512 % sb1 or 2048 % self.sb2 or sb1 % bk or self.sb2 % self.bk2 or rows % bm)
        self.predecode, self.lanes, self.calls, self.k = predecode, lanes, 0, {}
        self.h = self.key = self.streams = None

    def buffers(self, dev, tokens):
        if self.streams is None:
            self.streams = [torch.cuda.Stream(dev) for _ in range(self.lanes)] if self.lanes > 1 else [None]
        if self.key != (tokens, self.rows):
            self.key = tokens, self.rows
            new = lambda *a, dt: torch.empty(a, dtype=dt, device=dev)
            self.lane = [(new(self.rows, 2048, dt=DT[self.mode2]), new(self.rows, max(8, 2048 // self.sb2), dt=torch.float32),
                          new(self.rows, 2048, dt=torch.float16) if self.split else None) for _ in range(self.lanes)]
            self.slots = [new(tokens * 8, 512, dt=torch.float32 if self.mode=="bf16" else torch.bfloat16) for _ in range(min(2, self.lanes))]
            self.banks, self.used, self.turn, self.sync = [{}, {}], [[], []], 0, [[] for _ in self.slots]
            self.summed = [None] * len(self.slots)

    def reserve(self, dev, tokens, batch):
        """Allocate everything that stays between steps."""
        self.buffers(dev, tokens)
        for b in range(2):
            for name, dim, dt in (("gate", (4096, 512), DT[self.mode]), ("gsc", (4096,), torch.float32), ("down", (512, 2048), DT[self.mode2]), ("dsc", (512,), torch.float32)):
                self._bank(b, name, (batch, *dim), dt, dev)

    def prepare(self, x):
        """Rotate (and quantize) every head's input once per token, before top-8 copies it. x: BF16 [S, H*512]."""
        S, N = x.shape
        if self.h is None:
            self.h = h16(x.device)
        out = torch.empty((S, N), dtype=torch.int8 if self.mode == "int8" else torch.float16, device=x.device)
        G = self.sb1 if self.mode == "int8" else 256
        sx = torch.empty((S, N // G), dtype=torch.float32, device=x.device) if self.mode == "int8" else None
        R = 32 if G == 256 else 16
        _rotate_in[(triton.cdiv(S, R) * (N // G),)](x, self.h, out, sx, S, N, G, R, "int8" if self.mode == "int8" else "fp16",
                                                   self.bk if self.predecode == "split" else 0, num_warps=4)
        return (out.bfloat16() if self.mode == "bf16" else out), sx

    def unrotate(self, q, s, out):
        rows = q.numel() // q.shape[-1]
        k = q.shape[-1] * 2
        R = self.unrot_rows
        assert rows % R == 0 and q.dtype == torch.int8
        _unrotate[(triton.cdiv(rows, R) * (k // 256),)](q, s, self.h, out, k, R, "bf16" if self.mode2 == "bf16" else "fp16",
                                                       num_warps=4)
        return out

    def _bank(self, b, name, shape, dt, dev):
        t = self.banks[b].get(name)
        if t is None or t.numel() < int(np.prod(shape)):
            t = self.banks[b][name] = torch.empty(shape, dtype=dt, device=dev)
        return t.view(-1)[:int(np.prod(shape))].view(shape)

    def weights(self, gs, ds):
        """One bank batch in the form the multiplies read. Scales are copied, so the loader may reuse its buffers at once."""
        b = self.turn = self.turn ^ 1
        for e in self.used[b]:
            e.wait()
        self.used[b] = []
        dev, q, d = gs[0].device, gs[0], ds[0]
        gate, wide = q, self.mode if self.mode in ("int8", "bf16") else "fp16"
        if self.predecode is True:
            gate = self._bank(b, "gate", (*q.shape[:-1], 512), DT[self.mode], dev)
            _expand[(q.numel() // 1024,)](q, gate, wide, 1024, num_warps=4)
        elif self.lanes > 1:
            gate = self._bank(b, "gate", q.shape, torch.int8, dev).copy_(q)
        gsc = self._bank(b, "gsc", gs[1].shape, torch.float32, dev).copy_(gs[1])
        if self.half:
            down, dsc = self._bank(b, "down", (*d.shape[:-1], 2048), torch.int8, dev), self._bank(b, "dsc", ds[1].shape, torch.float32, dev)
            _half_unrotate[(triton.cdiv(d.numel() // 1024, 8) * 8,)](d, self.h, down, 2048, 8, num_warps=4)
            return gate, gsc, down, torch.mul(ds[1], 0.25, out=dsc)
        if self.mode2 != "int8":
            return gate, gsc, self.unrotate(d, ds[1], self._bank(b, "down", (*d.shape[:-1], 2048), DT[self.mode2], dev)), None
        dsc, down = self._bank(b, "dsc", ds[1].shape, torch.float32, dev).copy_(ds[1]), d
        if self.predecode:
            down = self._bank(b, "down", (*d.shape[:-1], 2048), torch.int8, dev)
            _expand[(d.numel() // 1024,)](d, down, "int8", 1024, num_warps=4)
        elif self.lanes > 1:
            down = self._bank(b, "down", d.shape, torch.int8, dev).copy_(d)
        return gate, gsc, down, dsc

    def batch(self, X, SX, h, order, weight, gs, ds, table, t0, t1):
        """One bank batch of one head: rows covered by tiles [t0, t1)."""
        N = X.shape[1]
        step = self.rows // self.bm
        i2 = self.mode2 == "int8"
        gate, gsc, down, dsc = self.weights(gs, ds)
        slots = self.slots[h % len(self.slots)]
        main = torch.cuda.current_stream(X.device)
        ready = main.record_event() if self.lanes > 1 else None
        sxs = N // self.sb1
        x = X[:, h * 512:]
        sx = SX[:, h * 512 // self.sb1:] if SX is not None else None
        busy = set()
        for i, a in enumerate(range(t0, t1, step)):
            n = min(step, t1 - a)
            j = i % self.lanes
            hid, sh, wide = self.lane[j]
            if self.lanes > 1 and j not in busy:
                self.streams[j].wait_event(ready)
                if self.summed[h % len(self.slots)] is not None:  # the sum of the last head on these slots
                    self.streams[j].wait_event(self.summed[h % len(self.slots)])
            busy.add(j)
            with torch.cuda.stream(self.streams[j]):
                self.k["first"] = _first[(n * (2048 // self.bh),)](
                    x, sx, order, gate, gsc, table, a, wide if self.split else hid, sh, self.h, 512, 2048, N, sxs,
                    self.bm, self.bh, self.bk, self.sb1,
                    self.mode, "half" if self.half else "int8" if i2 and not self.split else ("bf16" if self.mode2 == "bf16" else "fp16"),
                    2 if self.predecode == "split" else int(not self.predecode), num_warps=self.warps[0], num_stages=self.stages[0])
                if self.split:
                    _rotate_in[(n * self.bm // 32 * 8,)](wide, self.h, hid, sh, n * self.bm, 2048, 256, 32, "int8", num_warps=4)
                # QTIP down 仍在旋转基底上。INT8 路径已在 split 中转过。
                if not i2:
                    from .weights import rotate
                    hid[:n*self.bm].copy_(rotate(hid[:n*self.bm]))
                self.k["second"] = _second[(n * (512 // self.bn),)](
                    hid, sh, down, dsc, order, weight, table, a, slots,
                    2048, 512, max(8, 2048 // self.sb2), 512, self.bm, self.bn, self.bk2, self.sb2, self.mode2,
                    i2 and not self.predecode and not self.half, False,
                    num_warps=self.warps[1], num_stages=self.stages[1])
        if self.lanes > 1:
            done = [self.streams[j].record_event() for j in busy]
            self.used[self.turn] += done
            self.sync[h % len(self.slots)] += done

    def combine(self, out, h):
        S, N = out.shape
        b = h % len(self.slots)
        for e in self.sync[b]:
            e.wait()
        self.sync[b] = []
        _combine[(S,)](self.slots[b], out[:, h * 512:], 512, N, num_warps=4)
        if self.lanes > 1:
            self.summed[b] = torch.cuda.current_stream(out.device).record_event()


def route(head, routing, bias, top_k, scale):
    """The loader's own routing for one head: sorted slot index, sorted weight, rows per expert."""
    scores = torch.sigmoid(F.linear(head.float(), routing))
    ids = (scores + bias).topk(top_k, dim=-1).indices
    w = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * scale
    flat = ids.flatten()
    order = flat.to(torch.int16).argsort(stable=True)
    counts = torch.zeros(routing.shape[0], dtype=torch.int32, device=flat.device)  # bincount would sync with the host
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    return order.to(torch.int32), w.flatten()[order], counts


def route_all(src, routing, bias, scale):
    """All heads at once. Returns sorted slot index [H, S*8], sorted weight [H, S*8] and rows per expert [H, E]."""
    S, H, d = src.shape
    E, dev = routing.shape[1], src.device
    hi = routing.bfloat16()
    lo = (routing - hi.float()).bfloat16()
    ids = torch.empty((H, S, 8), dtype=torch.int16, device=dev)
    val, norm = torch.empty((H, S, 8), dtype=torch.float32, device=dev), torch.empty((H, S, 1), dtype=torch.float32, device=dev)
    _route[(triton.cdiv(S, 64) * H,)](src, hi.contiguous(), lo.contiguous(), bias.contiguous(), ids, val, norm, S, float(scale), H, E, d, 64, 32, num_warps=8)
    flat = ids.flatten()
    key, order = flat.sort(stable=True)
    counts = torch.zeros(H * E, dtype=torch.int32, device=dev)
    counts.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int32))
    weight = val.mul_(norm).flatten()[order].view(H, -1)
    return (order.view(H, -1) - torch.arange(H, device=dev)[:, None] * (S * 8)).to(torch.int32), weight, counts.view(H, E)


def begin(eng, moe, src, routing, bias):
    """Queue routing and the input rotation. The counts travel to the host while the caller queues other work."""
    S, H, d = src.shape
    assert moe.top_k == 8
    eng.calls += 1
    if eng.fused_route:
        order, weight, counts = route_all(src, routing, bias, moe.route_scale)
        r = [(order[h].contiguous(), weight[h].contiguous()) for h in range(H)]
    else:
        r = [route(src[:, h], routing[h], bias[h], moe.top_k, moe.route_scale) for h in range(H)]
        counts = torch.stack([x[2] for x in r])
    host = torch.empty((H, moe.num_experts), dtype=torch.int32, pin_memory=True)
    host.copy_(counts, non_blocking=True)
    X, SX = eng.prepare(src.flatten(1))
    return r, host, torch.cuda.current_stream(src.device).record_event(), X, SX


def finish(eng, moe, options, interrupt, reader, job, out):
    """Replacement for stream._heads_pipelined with INT4-ConvRot banks."""
    r, host, ready, X, SX = job
    S, H, d = out.shape
    ready.synchronize()
    tab, spans = plan(host.numpy().astype(np.int64), eng.bm, options.experts_per_batch)
    table = torch.from_numpy(tab).pin_memory().to(out.device, non_blocking=True)
    eng.buffers(out.device, S)
    res = out.flatten(1)
    events, cur = [], -1
    # The reader comes first in zip, so it also runs to its end and hands back its last buffer.
    for (gs, ds), (h, lo, hi, t0, t1) in zip(reader.batches([(a, b) for _, a, b, _, _ in spans]), spans):
        if h != cur:
            if cur >= 0:
                eng.combine(res, cur)
            interrupt()
            cur = h
        if len(events) >= 2:
            events.pop(0).synchronize()
        eng.batch(X, SX, h, r[h][0], r[h][1], gs, ds, table, t0, t1)
        if reader.pool is not None:
            events.append(torch.cuda.current_stream(out.device).record_event())
        del gs, ds
    if cur >= 0:
        eng.combine(res, cur)
    return res
