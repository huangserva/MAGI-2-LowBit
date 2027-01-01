"""Compare reduced GQA to an explicit masked softmax with an extra sink logit."""

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base / "runtime")]
import torch
from backend import sparse25 as sp

torch.manual_seed(42)
torch.set_num_threads(1)


def fake_sage(q, k, v):
    repeat = q.shape[1] // k.shape[1]
    logits = q.transpose(0, 1) @ k.repeat_interleave(repeat, 1).permute(1, 2, 0) / math.sqrt(q.shape[2])
    out = logits.softmax(2) @ v.repeat_interleave(repeat, 1).transpose(0, 1)
    return out.transpose(0, 1)[None], logits.logsumexp(2)[None]


def test_math():
    video = 64 * 10 + 7
    valid = video + 11 + 13
    total = valid + 7
    q, k, v = [torch.randn(total, h, 12) for h in (8, 2, 2)]
    sinks = torch.linspace(1.0, 9.0, 8)
    for keep in (35, 50, 75, 100):
        for start, length in [(0, total), (450, 225), (video, 24), (valid, 7)]:
            observed = []
            actual = q[start : start + length].clone()
            result = sp.attend(
                fake_sage,
                actual,
                k,
                v,
                sinks,
                valid,
                video,
                keep,
                start=start,
                window=64,
                observer=lambda *x, seen=observed: seen.append(x),
            )
            assert result is actual
            ref = torch.zeros_like(result)
            rows = 0
            for a, b, blocks in observed:
                rows += b - a
                for h in range(q.shape[1]):
                    g = h // 4
                    logits = q[a:b, h] @ k[:valid, g].T / math.sqrt(q.shape[2])
                    if a < video and keep < 100:
                        assert blocks is not None
                        ids = blocks[g].tolist()
                        assert len(ids) == len(set(ids)) == math.ceil(10 * keep / 100)
                        assert set(range(max(0, a // 64 - 1), min(10, (b + 63) // 64 + 1))).issubset(ids)
                        for i in range(video // 64):
                            if i not in ids:
                                logits[:, i * 64 : i * 64 + 64] = -torch.inf
                    else:
                        assert blocks is None
                    prob = torch.cat([logits, sinks[h].expand(b - a, 1)], dim=1).softmax(1)[:, :valid]
                    ref[a - start : b - start, h] = prob @ v[:valid, g]
            assert rows == min(valid - start, length)
            torch.testing.assert_close(result, ref, rtol=1e-5, atol=2e-6)
    print(
        "MASK_OK 16 cases: GQA, sink logit, partial video block, dense audio/text Q and KV, padding, offset"
    )

    # Returned log2 of centered keys, including a short final group.
    def centered(q, k, v):
        o, l = fake_sage(q, k, v)
        correction = (q * k.mean(0).repeat_interleave(4, 0)).sum(-1).T / math.sqrt(q.shape[2])
        return o, (l - correction) / math.log(2.0)

    a = sp.attend(fake_sage, q.clone(), k, v, sinks, valid, video, 50, window=64)
    b = sp.attend(centered, q.clone(), k, v, sinks, valid, video, 50, window=64, log2=True)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
    print("LOG2_OK")
    # Exercise production head layout and one group per head with a dense fallback.
    q, k, v = [torch.randn(53, h, 128) for h in (64, 8, 8)]
    sinks = torch.rand(64)
    b = sp.attend(fake_sage, q.clone(), k, v, sinks, 53, 39, 35)
    a = sp.attend(fake_sage, q.clone(), k, v, sinks, 53, 39, 100)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    print("SHORT_OK H64/KV8/D128")


def test_target():
    for n in (1590 * 17, 1590 * 33):
        blocks, budget = sp.budget(n, 50)
        keys = torch.randn(8, blocks, 8)
        for start in range(0, n, sp.WINDOW):
            q = torch.randn(min(sp.WINDOW, n - start), 64, 8)
            picked = sp.select(q, keys, start, budget)
            assert picked.shape == (8, budget)
            assert (picked[:, 1:] > picked[:, :-1]).all()
            assert (picked[:, 0] == 0).all() and (picked[:, -1] == blocks - 1).all()
            ids = sp.row_ids(picked, blocks, n + 224 + 100)
            assert (ids[budget * 64 :] == torch.arange(blocks * 64, n + 324)[:, None]).all()
    print("TARGET_OK 65 and 130 frames, all windows")


def test_install():
    from backend import hm_attention as hm

    class Seq:
        valid, V, A, text = 31, 21, 5, range(5)

        def forward(self, model, video, times):
            for i in range(40):
                model._staging.current = i
                hm._compute(dense, q, k, k, torch.zeros(64), self.valid)
            model.step += 1

    q = torch.zeros(31, 64, 128)
    k = torch.empty(31, 8, 128)
    calls = []

    def sample(steps, fps, first_frame=None, session=True, multistep=False):
        model = NS(step=0, _staging=NS(current=None), direct=True, cfg=NS(num_layers=40))
        for _ in range(steps):
            hm.forward_step(Seq().forward, None, model, None, torch.ones(17))
        return model.step

    def dense(q, k, v):
        calls.append("dense")
        return q[None], torch.zeros(1, 64, len(q))

    def sparse(*a, **kw):
        calls.append("sparse")
        return a[1]

    with patch.dict(hm._state, sage=True, log2=False, strict_story=True), patch.object(sp, "attend", sparse):
        from backend import sampler, stream
        from contextlib import nullcontext

        with patch.object(stream, "expert_mode", "int8"):
            try:
                with sp.selected(50):
                    sampler.sample(
                        None,
                        NS(fast_grouped_mm=False),
                        torch.zeros(2, 5120),
                        32,
                        32,
                        5.2,
                        12.5,
                        8,
                        42,
                        torch.device("cpu"),
                        first_frame=torch.zeros(48, 1, 2, 2),
                        session=NS(open=lambda *a, **kw: nullcontext(NS(cache=None))),
                    )
            except ValueError as exc:
                assert "positive video times" in str(exc)
            else:
                raise AssertionError("direct I2V request not rejected")
            assert sp._current.get() is None
        sample(8, 12.5)
        assert calls == ["dense"] * 320
        with patch.object(sp, "attend", side_effect=RuntimeError("fixture")):
            try:
                with sp.selected(50):
                    sample(8, 25)
            except RuntimeError as e:
                assert str(e) == "fixture"
            else:
                raise AssertionError("missing failure")
        assert sp._current.get() is None
        for fps in (12.5, 25):
            calls.clear()
            with sp.selected(50):
                assert sample(8, fps) == 8
            assert calls.count("dense") == 140 and calls.count("sparse") == 180
            assert sp._current.get() is None
    print("HOOK_OK disabled, error cleanup, 2 x 8 complete forwards, layers gated")


def test_cli():
    import argparse

    import clips

    parser = argparse.ArgumentParser()
    clips.add_options(parser)

    def check(opts):
        args = parser.parse_args(
            opts.split(), namespace=argparse.Namespace(engine="fast", output=Path("absent"))
        )
        assert clips.configure(args)
        return clips.read(None, args, "example")

    assert not clips.configure(parser.parse_args(["--expert-legacy"]))
    assert check("--steps 8 --dmd2 example --expert-legacy")[0].steps == 8
    for fps, n in ((12.5, 65), (25, 130)):
        for keep in ("", " --video-keep 50"):
            assert check(f"--steps 8 --dmd2 example --fps {fps} --frames {n}" + keep)[0].steps == 8
    for opts in (
        "--steps 16 --video-keep 50",
        "--steps 8 --dmd2 example --frames 130",
        "--fps 25 --frames 130 --steps 16",
        "--video-keep 50 --first-frame x",
        "--fps 25 --frames 150 --video-keep 50",
        "--video-keep 50 --chain",
    ):
        try:
            check(opts)
        except ValueError:
            pass
        else:
            raise AssertionError(opts)
    print("CLI_OK")


if __name__ == "__main__":
    test_math()
    test_target()
    test_install()
    test_cli()
    assert not torch.cuda.is_initialized()
    print("CUDA_NOT_INITIALIZED")
