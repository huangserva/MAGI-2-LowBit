# Based on MAGI-2. MAGI Model Community License v1.0, non-commercial.
# Original selection logic. See NOTICE and 1bit/README.md for attribution.
"""Optional video-only attention selection for one 8-forward MAGI-2 T2V job.
Original implementation. No external sparse package, alternate sampler or state reuse.
The baseline's Sage backend must support noncausal GQA with different Q/KV lengths.
"""

from contextlib import contextmanager
from contextvars import ContextVar

BLOCK = 64
WINDOW = 8192
_current = ContextVar("magi25_sparse_request", default=None)


def eligible(step, layer):
    return 3 <= step <= 7 and 2 <= layer <= 37


def budget(video, keep):
    n = video // BLOCK
    return n, (n * keep + 99) // 100


def key_summary(k, video):
    import torch

    n = video // BLOCK
    return k[: n * BLOCK].view(n, BLOCK, k.shape[1], k.shape[2]).mean(1, dtype=torch.float32).transpose(0, 1)


def select(q, keys, start, count):
    """One set of video block ids per KV head for this group of video queries."""
    import torch

    g, n, d = keys.shape
    local0 = max(0, start // BLOCK - 1)
    local1 = min(n, (start + len(q) + BLOCK - 1) // BLOCK + 1)
    # Never evict a local block to hit the target on a very short sequence.
    if count >= n or local1 - local0 > count:
        return None
    # Each KV head serves H/G queries. Evaluate short query summaries and
    # retain a distant block if any head or time interval scores it highly.
    stride = min(512, len(q))
    end = len(q) // stride * stride
    summaries = q[:end].view(-1, stride, q.shape[1], d).mean(1, dtype=torch.float32)
    if end < len(q):
        summaries = torch.cat((summaries, q[end:].mean(0, keepdim=True, dtype=torch.float32)))
    features = summaries.view(len(summaries), g, -1, d).transpose(0, 1).reshape(g, -1, d)
    score = torch.bmm(features, keys.transpose(1, 2)).amax(dim=1)
    score[:, local0:local1] = float("inf")
    # Fixed anchors across the whole clip, including distant times.
    anchors = min(n // 32, count - (local1 - local0))
    if anchors:
        idx = torch.arange(anchors, device=q.device) * (n - 1) // max(1, anchors - 1)
        score.index_fill_(1, idx, float("inf"))
    return score.topk(count, dim=1, sorted=False).indices.sort(dim=1).values


def row_ids(blocks, full, valid):
    """Keep the incomplete video block, all audio, all text, and no padding."""
    import torch

    offsets = torch.arange(BLOCK, device=blocks.device)
    v = (blocks[:, :, None] * BLOCK + offsets).flatten(1).T
    tail = torch.arange(full * BLOCK, valid, device=v.device)[:, None].expand(-1, len(blocks))
    return torch.cat((v, tail), dim=0)


def pack(x, idx):
    import torch

    return torch.gather(x, 0, idx[:, :, None].expand(-1, -1, x.shape[-1]))


def attend(sage, q, k, v, sinks, valid, video, keep, *, start=0, window=WINDOW, log2=False, observer=None):
    """Overwrite only these Q rows. start is their global row offset, KV is full.
    The caller must supply the original unpermuted video/audio/text order.
    """
    import math

    import torch

    if not (
        0 < video <= valid <= len(k)
        and k.shape == v.shape
        and q.ndim == k.ndim == 3
        and q.shape[2] == k.shape[2]
        and q.shape[1] % k.shape[1] == 0
        and sinks.numel() == q.shape[1]
        and start >= 0
        and window > 0
        and keep in (35, 50, 75, 100)
    ):
        raise ValueError("unexpected sparse GQA geometry")
    n, count = budget(video, keep)
    end = min(start + len(q), valid)
    keys = key_summary(k, video) if start < video and count < n else None

    def apply(rows, kk, vv):
        values, lse = sage(rows, kk, vv)
        # SM89 returns [1,H,Q], not [1,Q,H], even when H == Q.
        if tuple(lse.shape) != (1, rows.shape[1], len(rows)) or values.shape != (1, *rows.shape):
            raise ValueError("unexpected Sage output or LSE layout")
        logz = lse[0].T.float()
        if log2:
            mean = kk.mean(0, dtype=torch.float32).repeat_interleave(rows.shape[1] // kk.shape[1], 0)
            logz = logz * math.log(2.0) + torch.einsum("nhd,hd->nh", rows.float(), mean) / math.sqrt(
                rows.shape[2]
            )
        mass = torch.sigmoid(logz - sinks.float().reshape(1, -1))
        torch.mul(values[0], mass[..., None], out=rows)

    for a in range(start, min(video, end), window):
        b = min(a + window, video, end)
        rows = q[a - start : b - start]
        selected = select(rows, keys, a, count) if keys is not None else None
        if observer is not None:
            observer(a, b, selected)
        if selected is None:
            apply(rows, k[:valid], v[:valid])
        else:
            idx = row_ids(selected, n, valid)
            apply(rows, pack(k, idx), pack(v, idx))
    # Non-video queries see the original complete K,V, independently of masks.
    cut = max(start, video)
    if cut < end:
        if observer is not None:
            observer(cut, end, None)
        apply(q[cut - start : end - start], k[:valid], v[:valid])
    q[max(0, end - start) :].zero_()
    return q


@contextmanager
def selected(keep):
    """Active only during one validated eight-step T2V sampler call."""
    if keep != 50 or _current.get() is not None:
        raise ValueError("expected a single 50% video request")
    state = {"step": 0, "model": None, "counts": []}
    token = _current.set(state)
    try:
        yield
        if state["counts"] != [0, 0, 36, 36, 36, 36, 36, 0]:
            raise RuntimeError("unexpected sparse forward coverage")
        print("VIDEO_KEEP_OK", keep, state["counts"], flush=True)
    finally:
        _current.reset(token)


def forward(state, fn, model, *args):
    # sampler.sample creates times on CPU. A clean first frame sets times[0] to zero.
    if len(args) < 2 or not (args[1] > 0).all().item():
        raise ValueError("video selection requires unconditioned positive video times")
    seq = fn.__self__
    step = model.step + 1
    if (
        step != state["step"] + 1
        or step > 8
        or seq.valid != seq.V + seq.A + len(seq.text)
        or not model.direct
        or model.cfg.num_layers != 40
    ):
        raise ValueError("unexpected step or reference rows")
    state.update(step=step, model=model, video=seq.V, valid=seq.valid, layers=[])
    try:
        result = fn(model, *args)
        expected = [i for i in range(40) if eligible(step, i)]
        if state["layers"] != expected:
            raise RuntimeError(f"unexpected sparse layers {state['layers']}")
        state["counts"].append(len(expected))
        return result
    finally:
        state["model"] = None


def compute(state, sage, q, k, v, sinks, valid, log2):
    layer = state["model"]._staging.current
    if not eligible(state["step"], layer):
        return None
    if valid != state["valid"] or len(q) < valid or q.shape[1:] != (64, 128) or k.shape[1:] != (8, 128):
        raise ValueError("expected one complete Q per layer and original GQA layout")
    state["layers"].append(layer)
    return attend(sage, q, k, v, sinks, valid, state["video"], 50, log2=log2)
