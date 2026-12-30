# Hearmeman24/HmAI 75fc074 · mesmerlord · FlashInfer (Apache-2.0 layout) · 本地 4090 QTIP 适配，非商用
"""Fused kernels for everything around the experts: hyper-connections, attention projections, dense FFNs, split and merge.

Video rows use INT8 activations with one scale per 256 rotated columns. Audio and text rows (about 1%) stay in 16 bit.
Maths follows mesmerlord/ComfyUI-MAGI2Wrapper (backend/magi2.py, stream.py; MAGI Model Community License v1.0)."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import hm_kernels as kn
from .hm_kernels import _rot256


@triton.jit
def _mhc_head(S, WH, WL, B, Out, t0, t1, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """The FP32 projection of RMS-normalized streams in one pass: project first, divide by the row's RMS afterwards.
    The streams are BF16 already, and the FP32 weight is the sum of two BF16 parts, so tensor cores can do it."""
    r = (t0 + tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    live = r < t1
    n = tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    sq = tl.zeros((BM,), dtype=tl.float32)
    k = tl.arange(0, BK)[None, :]
    for i in range(0, K // BK):
        x = tl.load(S + r[:, None] * K + i * BK + k, mask=live[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(tl.load(WH + n[:, None] * K + i * BK + k)), acc)
        acc = tl.dot(x, tl.trans(tl.load(WL + n[:, None] * K + i * BK + k)), acc)
        f = x.to(tl.float32)
        sq += tl.sum(f * f, axis=1)
    keep = n < N
    h = acc * tl.rsqrt(sq / K + 1e-6)[:, None] + tl.load(B + n, mask=keep, other=0.0)[None, :]
    tl.store(Out + r[:, None] * N + n[None, :], h, mask=live[:, None] & keep[None, :])


@triton.jit
def _mhc_mix(Head, S, Post, Res, Out, C: tl.constexpr, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """Per row: 20 Sinkhorn rounds on the 4x4 mixing matrix, the post gates, and the 4-stream mix that feeds the branch."""
    t = tl.program_id(0).to(tl.int64)
    a = tl.arange(0, 4)
    pre = tl.sigmoid(tl.load(Head + t * 24 + a)).to(tl.bfloat16).to(tl.float32)
    tl.store(Post + t * 4 + a, (2.0 * tl.sigmoid(tl.load(Head + t * 24 + 4 + a))).to(tl.bfloat16))
    ij = a[:, None] * 4 + a[None, :]
    m = tl.load(Head + t * 24 + 8 + ij)
    e = tl.exp(m - tl.max(m, axis=1)[:, None])
    m = e / tl.sum(e, axis=1)[:, None] + 1e-12
    for _ in range(0, ITERS):
        m = m / (tl.sum(m, axis=0)[None, :] + 1e-12)
        m = m / (tl.sum(m, axis=1)[:, None] + 1e-12)
    tl.store(Res + t * 16 + ij, m.to(tl.bfloat16))
    c = tl.arange(0, BLOCK)
    for i in range(0, C // BLOCK):
        s = tl.load(S + t * 4 * C + a[:, None] * C + i * BLOCK + c[None, :]).to(tl.float32)
        tl.store(Out + t * C + i * BLOCK + c, tl.sum(s * pre[:, None], axis=0).to(tl.bfloat16))


@triton.jit
def _norm_rotate(X, Wt, H16, Y, SY, Keep, t0, t1, K: tl.constexpr, R: tl.constexpr, MODE: tl.constexpr, KEEP: tl.constexpr):
    """RMSNorm with a learned scale, then the 256-wide rotation, to INT8 with a scale per block or to BF16."""
    r = (t0 + tl.program_id(0) * R + tl.arange(0, R)).to(tl.int64)
    live = r < t1
    off = r[:, None] * K + tl.arange(0, 256)[None, :]
    sq = tl.zeros((R,), dtype=tl.float32)
    for i in range(0, K // 256):
        x = tl.load(X + off + i * 256, mask=live[:, None], other=0.0).to(tl.float32)
        sq += tl.sum(x * x, axis=1)
    g = tl.rsqrt(sq / K + 1e-6)
    for i in range(0, K // 256):
        x = tl.load(X + off + i * 256, mask=live[:, None], other=0.0).to(tl.float32)
        w = tl.load(Wt + i * 256 + tl.arange(0, 256))
        y = (x * g[:, None] * w[None, :]).to(tl.bfloat16)
        if KEEP:
            tl.store(Keep + off + i * 256, y, mask=live[:, None])
        z = _rot256(y.to(tl.float16), H16, R)
        if MODE == "int8":
            z = z.to(tl.float32)
            s = tl.maximum(tl.max(tl.abs(z), axis=1), 1e-20) * (1.0 / 127.0)
            tl.store(Y + off + i * 256, libdevice.rint(z * (1.0 / s)[:, None]).to(tl.int8), mask=live[:, None])
            tl.store(SY + r * (K // 256) + i, s, mask=live)
        else:
            tl.store(Y + off + i * 256, z.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _gate_rotate(Att, Gate, Perm, H16, Y, SY, t0, t1, K: tl.constexpr, R: tl.constexpr, MODE: tl.constexpr):
    """Attention output in sequence order -> modality order, times its head gate, rotated and quantized."""
    C: tl.constexpr = K // 256
    pid = tl.program_id(0)
    r = (t0 + (pid // C) * R + tl.arange(0, R)).to(tl.int64)
    c = pid % C
    live = r < t1
    pos = tl.load(Perm + r, mask=live, other=0)
    i = tl.arange(0, 256)
    a = tl.load(Att + pos[:, None] * K + c * 256 + i[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    g = tl.load(Gate + r[:, None] * (K // 128) + c * 2 + (i >> 7)[None, :], mask=live[:, None], other=0.0)
    z = _rot256((a * g).to(tl.bfloat16).to(tl.float16), H16, R)
    if MODE == "int8":
        z = z.to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(z), axis=1), 1e-20) * (1.0 / 127.0)
        tl.store(Y + r[:, None] * K + c * 256 + i[None, :], libdevice.rint(z * (1.0 / s)[:, None]).to(tl.int8), mask=live[:, None])
        tl.store(SY + r * C + c, s, mask=live)
    else:
        tl.store(Y + r[:, None] * K + c * 256 + i[None, :], z.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _head_finish(Raw, W, Rope, Perm, Out, t0, STRIDE: tl.constexpr, OFF: tl.constexpr, H: tl.constexpr, HALF: tl.constexpr,
                 ROPE: tl.constexpr):
    """Eight heads of one row: RMSNorm, rotary embedding, and the move from modality order to sequence order."""
    G: tl.constexpr = H // 8
    pid = tl.program_id(0)
    r = (t0 + pid // G).to(tl.int64)
    h = (pid % G) * 8 + tl.arange(0, 8)
    i = tl.arange(0, 128)
    pos = tl.load(Perm + r)
    src = Raw + r * STRIDE + OFF + h[:, None] * 128
    dst = Out + pos * (H * 128) + h[:, None] * 128 + i[None, :]
    if ROPE:
        x = tl.load(src + i[None, :]).to(tl.float32)
        g = tl.rsqrt(tl.sum(x * x, axis=1) / 128 + 1e-6)[:, None]
        j = tl.where(i < HALF, i + HALF, tl.where(i < 2 * HALF, i - HALF, i))
        a = x * g * tl.load(W + i)[None, :]
        b = tl.load(src + j[None, :]).to(tl.float32) * g * tl.load(W + j)[None, :]
        k = tl.where(i < 2 * HALF, i % HALF, 0)
        sin = tl.load(Rope + pos * (2 * HALF) + k)[None, :]
        cos = tl.load(Rope + pos * (2 * HALF) + HALF + k)[None, :]
        y = tl.where((i < HALF)[None, :], a * cos - b * sin, tl.where((i < 2 * HALF)[None, :], a * cos + b * sin, a))
        tl.store(dst, y.to(tl.bfloat16))
    else:
        tl.store(dst, tl.load(src + i[None, :]))


@triton.jit
def _dense(A, SA, W, SW, Tiles, t0, Out, n0, C, K: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           MODE: tl.constexpr, ADD: tl.constexpr):
    """One dense projection over row tiles [start, end, weight set]. Rotated rows times unscaled 4-bit codes.
    W holds the codes of output columns n0 to n0 + C*BN only."""
    pid = tl.program_id(0)
    tile = pid // C
    c = (pid + tile) % C
    t = Tiles + (t0 + tile) * 3
    start = tl.load(t)
    end = tl.load(t + 1)
    e = tl.load(t + 2).to(tl.int64)
    r = (start + tl.arange(0, BM)).to(tl.int64)
    n = c * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)[None, :]
    pa = A + r[:, None] * K + k
    pw = W + n[:, None].to(tl.int64) * K + k
    n += n0
    row = e * D + n
    y = tl.zeros((BM, BN), dtype=tl.float32)
    if MODE == "int8":  # whole blocks of 256 columns are summed as integers and scaled once
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for i in range(0, K // BK):
            x = tl.load(pa + i * BK)
            w = tl.load(pw + i * BK)
            acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
            if (i + 1) % (256 // BK) == 0:
                y += acc.to(tl.float32) * tl.load(SA + r * (K // 256) + i * BK // 256)[:, None]
                acc = tl.zeros((BM, BN), dtype=tl.int32)
    else:
        for i in range(0, K // BK):
            y = tl.dot(tl.load(pa + i * BK), tl.trans(tl.load(pw + i * BK)), y)
    y = y * tl.load(SW + row)[None, :]
    p = Out + r[:, None] * D + n[None, :]
    live = (r < end)[:, None]
    if ADD:
        y += tl.load(p, mask=live, other=0.0).to(tl.float32)
    tl.store(p, y.to(tl.bfloat16), mask=live)


def split_head(proj):
    """An FP32 mHC weight as the sum of two BF16 ones: [weight set, 32 rows (24 used), n*C] twice."""
    f = F.pad(proj.weight.view(proj.num_modality, 24, -1), (0, 0, 0, 8))
    hi = f.bfloat16()
    return hi.contiguous(), (f - hi.float()).bfloat16().contiguous()


class Glue:
    adapter = None

    def __init__(self, bm=128, bn=128, bk=64, warps=8, stages=3, ffn_rows=1 << 16, exact=False, ffn=None, keep16=(), cache=32 << 20):
        self.bm, self.bn, self.bk, self.warps, self.stages, self.ffn_rows = bm, bn, bk, warps, stages, ffn_rows
        self.exact, self.keep16 = exact, set(keep16)  # 16-bit activations for every row, or only for these parts (qkv, proj, split, merge)
        self.ffn_kw = dict(bm=128, bh=64, bn=128, bk=64, warps=(8, 4)) | (ffn or {})
        self.tab, self.cache = {}, cache

    def tiles(self, sizes, bm, split, exact=False):
        """Row tiles of each modality slice: [start, end, weight set], and how many of them are INT8 (video)."""
        key = tuple(sizes), bm, split, exact
        if key not in self.tab:
            rows, start, video = [], 0, 0
            for kind, size in enumerate(sizes):
                rows += [(a, min(a + bm, start + size), kind if split else 0) for a in range(start, start + size, bm)]
                video = len(rows) if kind == 0 else video
                start += size
            self.tab[key] = torch.tensor(rows, dtype=torch.int32, device="cuda"), 0 if self.exact or exact else video
        return self.tab[key]

    def spread(self, sizes, launch):
        """launch(first row, last row, weight set, mode) for every modality slice."""
        start = 0
        for kind, size in enumerate(sizes):
            if size:
                launch(start, start + size, kind, "int8" if kind == 0 and not self.exact else "bf16")
            start += size

    def rows(self, T, K, dev):
        """INT8 rows with their scales, and 16-bit rows. Padded, so a last partial tile may read past the end."""
        return (torch.empty((T + self.bm, K), dtype=torch.int8, device=dev), torch.empty((T + self.bm, K // 256), dtype=torch.float32, device=dev),
                torch.empty((T + self.bm, K), dtype=torch.bfloat16, device=dev))

    def norm_rotate(self, x, norm, sizes, keep=None, both=False):
        """RMSNorm and rotation. keep: also store the normalized rows there. both: video rows in 16 bit as well."""
        T, K = x.shape
        A = self.rows(T, K, x.device)
        w, h = norm.weight.view(norm.num_modality, -1), kn.h16(x.device)

        def run(a, b, kind, mode, save=keep):
            _norm_rotate[(triton.cdiv(b - a, 8),)](x, w[kind if norm.num_modality > 1 else 0].contiguous(), h, A[0] if mode == "int8" else A[2], A[1],
                                                   x if save is None else save, a, b, K, 8, mode, save is not None, num_warps=4)
        if both and sizes[0]:
            # 第一遍不能覆盖 x，视频第二遍仍需读未归一化的输入。
            run(0, sizes[0], 0, "bf16", save=None)
        self.spread(sizes, run)
        return A

    def codes(self, mat, mode):
        """All rows of a 4-bit matrix as unscaled INT8 or BF16 integers, and the row scales."""
        q, s = mat.parts
        out = torch.empty((q.shape[0], q.shape[1] * 2), dtype=torch.int8 if mode == "int8" else torch.bfloat16, device=q.device)
        kn._expand[(q.numel() // 1024,)](q, out, mode, 1024, num_warps=4)
        return out, s

    def project(self, *a, **k):
        return self._project(*a, **k)

    def _project(self, proj, A, sizes, out, add=False, exact=False):
        """One projection for all rows: video in INT8, the rest in BF16."""
        K, D = proj.matrix.shape[-1], proj.out_features
        tab, nv = self.tiles(sizes, self.bm, proj.num_modality > 1, exact)
        q, sw = proj.matrix.parts
        cols = max(self.bn, min(D, self.cache // K // self.bn * self.bn))  # expanded codes of one launch stay in the L2 cache

        def run(mode, t0, t1, e):
            buf = torch.empty((min(cols, D), K), dtype=torch.int8 if mode == "int8" else torch.bfloat16, device=q.device)
            for n0 in range(0, D, cols):
                n = min(cols, D - n0)
                part = q[e * D + n0:e * D + n0 + n]
                kn._expand[(part.numel() // 1024,)](part, buf, mode, 1024, num_warps=4)
                _dense[((t1 - t0) * (n // self.bn),)](A[0] if mode == "int8" else A[2], A[1], buf, sw, tab, t0, out, n0, n // self.bn, K, D,
                                                     self.bm, self.bn, self.bk, mode, add, num_warps=self.warps, num_stages=self.stages)
        for t0, t1, e in self.runs(tab, nv, sizes, self.bm, proj.num_modality > 1, exact):
            run("int8" if t0 < nv else "bf16", t0, t1, e)
        return out

    def runs(self, tab, nv, sizes, bm, split, exact):
        """Tile ranges that share a weight set and a number format."""
        if not split:
            return [(a, b, 0) for a, b in ((0, nv), (nv, len(tab))) if b > a]
        out, t = [], 0
        for kind, size in enumerate(sizes):
            n = -(-size // bm)
            out += [(t, t + n, kind)] if n else []
            t += n
        return out

    def ffn(self, gate, down, A, sizes, out, add=False):
        """SwiGLU FFN with the expert kernels: INT8 (or BF16) up, FP16 down with un-rotated weights."""
        f, K, D = self.ffn_kw, gate.matrix.shape[-1], down.out_features
        HID = down.matrix.shape[-1]
        if HID > 4096:
            return self.wide_ffn(gate, down, A, sizes, out)
        bm, bh, bn, bk = f["bm"], f["bh"], f["bn"], f["bk"]
        tab, nv = self.tiles(sizes, bm, gate.num_modality > 1)
        h, dev = kn.h16(out.device), out.device
        q, s = down.matrix.parts
        wd = torch.empty((q.shape[0], HID), dtype=torch.float16, device=dev)
        kn._unrotate[(triton.cdiv(q.shape[0], 8) * (HID // 256),)](q, s, h, wd, HID, 8, "fp16", num_warps=4)
        step = max(1, self.ffn_rows // bm)
        hid = torch.empty((step * bm, HID), dtype=torch.float16, device=dev)
        for mode, t0, t1 in (("int8", 0, nv), ("bf16", nv, len(tab))):
            if t1 <= t0:
                continue
            wg, sg = self.codes(gate.matrix, mode)
            for a in range(t0, t1, step):
                n = min(step, t1 - a)
                kn._first[(n * (HID // bh),)](A[0] if mode == "int8" else A[2], A[1], None, wg, sg, tab, a, hid, A[1], h, K, HID, K, K // 256,
                                              bm, bh, bk, 256, mode, "fp16", False, num_warps=f["warps"][0], num_stages=3)
                kn._second[(n * (D // bn),)](hid, A[1], wd, None, None, None, tab, a, out, HID, D, 8, D, bm, bn, 64, 2048, "fp16", False, add,
                                             num_warps=f["warps"][1], num_stages=3)
        return out

    def wide_ffn(self, gate, down, A, sizes, out, part=2048):
        """The 16384-wide FFNs of the first and last layers, part hidden units at a time, so each part's weights fit in the L2 cache."""
        f, K, D, HID, dev = self.ffn_kw, gate.matrix.shape[-1], down.out_features, down.matrix.shape[-1], out.device
        bm, bh, bn, bk = f["bm"], f["bh"], f["bn"], f["bk"]
        tab, nv = self.tiles(sizes, bm, gate.num_modality > 1)
        (qg, sg), (qd, sd), h = gate.matrix.parts, down.matrix.parts, kn.h16(dev)
        total = torch.zeros((len(out), D), dtype=torch.float32, device=dev)
        hid = torch.empty((len(tab) * bm, part), dtype=torch.float16, device=dev)
        wd = torch.empty((D, part), dtype=torch.float16, device=dev)
        flat = tab.clone()
        flat[:, 2] = 0
        for t0, t1, e in self.runs(tab, nv, sizes, bm, gate.num_modality > 1, False):
            mode = "int8" if t0 < nv else "bf16"
            wg = torch.empty((2 * part, K), dtype=torch.int8 if mode == "int8" else torch.bfloat16, device=dev)
            for c in range(0, HID, part):
                rows = [slice(b + c, b + c + part) for b in (2 * HID * e, 2 * HID * e + HID)]
                kn._expand[(part * K // 1024,)](torch.cat([qg[r] for r in rows]), wg, mode, 1024, num_warps=4)
                kn._unrotate[(triton.cdiv(D, 8) * (part // 256),)](qd[e * D:(e + 1) * D, c // 2:(c + part) // 2].contiguous(), sd[e * D:(e + 1) * D], h, wd, part, 8, "fp16", num_warps=4)
                kn._first[((t1 - t0) * (part // bh),)](A[0] if mode == "int8" else A[2], A[1], None, wg, torch.cat([sg[r] for r in rows]), flat, t0, hid, A[1], h, K, part, K, K // 256,
                                                      bm, bh, bk, 256, mode, "fp16", False, num_warps=f["warps"][0], num_stages=3)
                kn._second[((t1 - t0) * (D // bn),)](hid, A[1], wd, None, None, None, flat, t0, total, part, D, 8, D, bm, bn, 64, 2048, "fp16", False, 2,
                                                     num_warps=f["warps"][1], num_stages=3)
        return out.copy_(total)

    def branch_inputs(self, branch, s, sizes, token_chunk=None):
        T, n, C = s.shape
        assert n == 4 and s.dtype == torch.bfloat16 and s.is_contiguous()
        head = torch.empty((T, 24), dtype=torch.float32, device=s.device)
        w = branch.parts
        self.spread(sizes, lambda a, b, kind, mode: _mhc_head[(triton.cdiv(b - a, 64),)](
            s, w[0][kind if len(w[0]) > 1 else 0], w[1][kind if len(w[0]) > 1 else 0], branch.bias, head, a, b, n * C, 24, 64, 32, 128, num_warps=4, num_stages=3))
        post, res, x = s.new_empty(T, 4), s.new_empty(T, 4, 4), s.new_empty(T, C)
        _mhc_mix[(T,)](head, s, post, res, x, C, 512, branch.SINKHORN_ITERS, num_warps=4)
        return post, res, x

    def attention(self, a, x, rope, ctx, options, core=None):
        T, H, G, dev, sizes = len(x), a.num_heads_q, a.num_heads_kv, x.device, ctx.sizes
        A = self.norm_rotate(x, a.pre_norm, sizes, keep=x)
        gates = torch.empty((T, H), dtype=torch.float32, device=dev)
        wg = a.linear_g.weight.view(a.linear_g.num_modality, H, -1)
        self.spread(sizes, lambda lo, hi, kind, mode: [torch.sigmoid(F.linear(x[p:min(p + 8192, hi)].float(), wg[kind if len(wg) > 1 else 0]), out=gates[p:min(p + 8192, hi)])
                                                       for p in range(lo, hi, 8192)])
        width = (H + 2 * G) * 128
        raw = self._project(a.linear_qkv, A, sizes, x.new_empty(T, width))
        del A
        if self.adapter is not None:
            self.adapter.qkv.add(x, raw)
        q, k, v = x.new_empty(T, H, 128), x.new_empty(T, G, 128), x.new_empty(T, G, 128)
        half, rp = rope.shape[-1] // 2, rope.float().contiguous()

        def finish(lo, hi, kind, mode):
            for out, norm, off, h in ((q, a.q_norm, 0, H), (k, a.k_norm, H * 128, G), (v, None, (H + G) * 128, G)):
                w = rp if norm is None else norm.weight.view(norm.num_modality, -1)[kind if norm.num_modality > 1 else 0].contiguous()
                _head_finish[((hi - lo) * (h // 8),)](raw, w, rp, ctx.perm, out, lo, width, off, h, half, norm is not None, num_warps=4)
        self.spread(sizes, finish)
        del raw
        att = (core or self.st.m.attention_with_sinks)(q, k, v, a.sinks, ctx.valid, reuse_query=True)
        del q, k, v
        B = self.rows(T, H * 128, dev)
        self.spread(sizes, lambda lo, hi, kind, mode: _gate_rotate[(triton.cdiv(hi - lo, 32) * (H // 2),)](
            att, gates, ctx.perm, kn.h16(dev), B[0] if mode == "int8" else B[2], B[1], lo, hi, H * 128, 32, mode, num_warps=4))
        if self.adapter is not None:
            low = self.adapter.proj.gated(att, ctx.perm, gates)
        del att
        self._project(a.linear_proj, B, sizes, x)
        if self.adapter is not None:
            x.addmm_(low, self.adapter.proj.b.T)
        return x

    def shared_dmd2(self, module, A, sizes, x):
        # 只拆开共享 FFN，保留 HmAI 的上行投影、下行逆旋转。门和 up 各占一半。
        gate = module.shared_gate_up_proj
        pair = self._project(gate, A, sizes, x.new_empty(len(x), gate.out_features))
        q, s = module.shared_down_proj.matrix.parts
        width = q.shape[1] * 2
        weight = torch.empty((q.shape[0], width), dtype=torch.float16, device=x.device)
        kn._unrotate[(q.shape[0] // 8 * (width // 256),)](
            q, s, kn.h16(x.device), weight, width, 8, "fp16", num_warps=4)
        self.adapter.shared(x, pair, weight)

    def rotate(self, y, sizes):
        T, K = y.shape
        A = self.rows(T, K, y.device)
        nv = 0 if self.exact else sizes[0]
        for lo, hi, mode in ((0, nv, "int8"), (nv, T, "fp16")):
            if hi > lo:
                part = y[lo:hi]
                if mode == "int8":
                    kn._rotate_in[(triton.cdiv(hi - lo, 32) * (K // 256),)](part, kn.h16(y.device), A[0][lo:], A[1][lo:], hi - lo, K, 256, 32, mode, num_warps=4)
                else:
                    z = torch.empty((hi - lo, K), dtype=torch.float16, device=y.device)
                    kn._rotate_in[(triton.cdiv(hi - lo, 32) * (K // 256),)](part, kn.h16(y.device), z, None, hi - lo, K, 256, 32, mode, num_warps=4)
                    A[2][lo:hi] = z.bfloat16()
        return A

    def mlp(self, eng, routed, module, x, ctx):
        """Overwrites x. routed(moe, job) runs the experts for a job that kernels.begin queued."""
        sizes, split = ctx.sizes, hasattr(module, "moe_mlp")
        k16 = "split" in self.keep16 and split
        A = self.norm_rotate(x, module.pre_norm, sizes, both=k16)
        if not split:
            return self.ffn(module.gate_up_proj, module.down_proj, A, sizes, x)
        moe = module.moe_mlp
        E, H, d = moe.num_experts, moe.num_heads, moe.d_head
        src = self.project(module.split_linear, A, sizes, x.new_empty(len(x), H * d), exact=k16).view(len(x), H, d)
        job = kn.begin(eng, moe, src, moe.router.weight.view(H, E, d), moe.router.expert_bias.view(H, E))
        del src  # at 720p every buffer that lives longer than needed costs 1 to 2 GiB
        self.ffn(module.shared_gate_up_proj, module.shared_down_proj, A, sizes, x)
        self.ffn(module.modality_gate_up_proj, module.modality_down_proj, A, sizes, x, add=True)
        del A
        y = routed(moe, job)
        del job
        return self.project(module.merge_linear, self.rotate(y, sizes), sizes, x, add=True)
