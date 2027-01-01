# Hearmeman24/HmAI 75fc074 · mesmerlord · FlashInfer (Apache-2.0 layout) · 本地 4090 QTIP 适配，非商用
"""SageAttention 2++ for MAGI-2's grouped-query attention, which has one learned sink per head."""
import logging
import math

import torch
from . import sparse25

log = logging.getLogger(__name__)
_state = {}


def _sage(device):
    try:
        # This adapter and its self-test target the sm_89 extension only.
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) != (8, 9):
            raise RuntimeError(f"当前显卡为 sm_{major}{minor}，此版本需要 sm_89")
        from sageattention.core import SM89_ENABLED, sageattn_qk_int8_pv_fp8_cuda
        if not SM89_ENABLED:
            raise ImportError("missing sm_89 extension")
    except Exception as e:  # not installed, or built for another PyTorch
        log.warning("MAGI-2: SageAttention 不可用（%s），已回退到原版注意力。", e)
        return None
    return lambda q, k, v: sageattn_qk_int8_pv_fp8_cuda(q[None], k[None], v[None], tensor_layout="NHD", is_causal=False, qk_quant_gran="per_warp",
                                                        return_lse=True, smooth_k=True, pv_accum_dtype="fp32+fp16")


def _log_sum(q, k, lse, log2):
    """Natural log of each query's softmax sum, [rows, heads]. Some builds return log2 for mean-centered keys."""
    lse = lse[0].squeeze(-1) if lse[0].ndim == 3 else lse[0]
    lse = (lse if lse.shape == q.shape[:2] else lse.transpose(0, 1)).float()
    if not log2:
        return lse
    mean = k.float().mean(0).repeat_interleave(q.shape[1] // k.shape[1], 0)
    return lse * math.log(2.0) + torch.einsum("nhd,hd->nh", q.float(), mean) / math.sqrt(q.shape[2])


def _check(sage, dev):
    """Compare with exact attention on random data once, and find out which log this build returns."""
    g = torch.Generator(dev).manual_seed(0)
    q, k, v = (torch.randn(1024, n, 128, device=dev, generator=g).mul_(.5).add_(b).bfloat16() for n, b in ((64, 0), (8, .35), (8, 0)))
    kk, vv = (x.float().repeat_interleave(8, 1).transpose(0, 1) for x in (k, v))
    score = q.float().transpose(0, 1) @ kk.transpose(1, 2) / math.sqrt(128)
    exact, want = score.logsumexp(-1).transpose(0, 1), (score.softmax(-1) @ vv).transpose(0, 1)
    out, lse = sage(q, k, v)
    err = {b: float((_log_sum(q, k, lse, b) - exact).abs().mean()) for b in (False, True)}
    log2 = err[True] < err[False]
    cos = float(torch.nn.functional.cosine_similarity(out[0].float().flatten(), want.flatten(), 0))
    if not (err[log2] <= .1 and cos >= .99):
        raise RuntimeError(f"SageAttention check failed: log error {err[log2]:.3f}, cosine {cos:.4f}")
    return log2


class RetryStep(Exception):
    """Discard all layers of this diffusion step before committing either velocity."""


def forward_step(forward, reset, *args):
    # Sequence.forward builds its hidden state from the still-unmodified latents.
    # The resident layer counter advances only after the last layer succeeds.
    _state["inside_step"] = True
    try:
        request = sparse25._current.get()
        if request is not None:
            if not _state.get("strict_story") or _state.get("sage") is None:
                raise ValueError("video selection requires strict SageAttention")
            return sparse25.forward(request, forward, *args)
        return forward(*args)
    except RetryStep:
        pass
    finally:
        _state.pop("inside_step", None)
    # Outside the except block, the failed call no longer holds its activations.
    reset()
    return forward(*args)


def _compute(sage, q, k, v, sinks, valid):
    request = sparse25._current.get()
    if request is not None:
        out = sparse25.compute(request, sage, q, k, v, sinks, valid, _state["log2"])
        if out is not None:
            return out
    values, lse = sage(q[:valid], k[:valid], v[:valid])
    mass = torch.sigmoid(_log_sum(q[:valid], k[:valid], lse, _state["log2"]) - sinks.float())
    torch.mul(values[0], mass[..., None], out=q[:valid])
    q[valid:].zero_()
    return q


def attend(stock):
    """attention(q, k, v, sinks, valid) that overwrites q. stock is the backend's own attention, used without SageAttention."""
    def f(q, k, v, sinks, valid, *, reuse_query=True):
        if "sage" not in _state:
            sage = _sage(q.device) if q.is_cuda else None
            if sage is not None:
                try:
                    _state["log2"] = _check(sage, q.device)
                except Exception as e:
                    log.warning("MAGI-2: SageAttention 自检失败（%s），已回退到原版注意力。", e)
                    sage = None
            _state["sage"] = sage
            if sage is not None:
                log.info("MAGI-2: SageAttention sm_89 active")
        if _state["sage"] is not None:
            retry = _state.get("inside_step", False)
            try:
                # Sampling discards the entire failed forward. Standalone calls
                # instead keep pristine inputs for the stock implementation.
                inputs = (q, k, v) if retry else (q.clone(), k.clone(), v.clone())
                return _compute(_state["sage"], *inputs, sinks, valid)
            except Exception as exc:
                if _state.get("strict_story"):
                    raise
                _state["sage"] = None
                reason = "显存不足" if isinstance(exc, torch.cuda.OutOfMemoryError) else str(exc)
                log.warning("MAGI-2: SageAttention 运行失败（%s），改用原版注意力重算%s。", reason,
                            "整个采样步" if retry else "本次注意力")
                if retry:
                    raise RetryStep from None
            finally:
                inputs = None
        return stock(q, k, v, sinks, valid, reuse_query=reuse_query)
    return f
