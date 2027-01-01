"""Local CPU regression. No model files, CUDA, media tools or network.

Run after prepare.py. Optionally pass --baseline PATH pointing to a prepared
9866043 checkout for a byte comparison against its original run.py and sampler.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch, Mock

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
import torch
from PIL import Image

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
BASE = None

# Imports only. An accidental GPU kernel, codec or rearrange call must fail.
for name in ("triton", "triton.language", "triton.language.extra", "triton.language.extra.cuda",
             "triton.language.extra.cuda.libdevice", "einops", "av"):
    mod = sys.modules[name] = ModuleType(name)
    if "." in name:
        parent, field = name.rsplit(".", 1)
        setattr(sys.modules[parent], field, mod)
sys.modules["triton"].jit = lambda f: f
sys.modules["triton.language"].constexpr = object
sys.modules["einops"].rearrange = Mock(side_effect=AssertionError("unexpected decoder call"))

import run, extended, clips
from backend import dmd2, fewsteps, sampler, stream, ssd_down, hm_q2


def frozen(name, path, sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(module)
    return module


def args(*options):
    parser = argparse.ArgumentParser()
    clips.add_options(parser)
    return parser.parse_args(options, namespace=argparse.Namespace(engine="fast", output=Path("absent")))


class Proxy:
    cache = None
    def __call__(self, x, text, coords, modality, time, valid):
        return torch.sin(x * .13 + time * .7)


def sample(module, steps, seconds=5., **kwargs):
    stream.expert_mode = "int8"
    session = SimpleNamespace(config=stream.config(), open=lambda *a, **kw: contextlib.nullcontext(Proxy()))
    return module.sample(None, SimpleNamespace(fast_grouped_mm=False), torch.zeros(3, 5120),
                         848, 480, seconds, 12.5, steps, 42, torch.device("cpu"), session=session, **kwargs)


def digest(pair):
    return [hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest() for t in pair]


class Release(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_no_options(self):
        self.assertFalse(clips.configure(args()))
        self.assertEqual(run.DEFAULT_ENGINE, "fast")
        self.assertEqual(run.jobs(None), [((ROOT/"nightmarket.txt").read_text().strip(), 42)])
        self.assertIsNone(hm_q2.glue().adapter)
        self.assertEqual(sampler.lengths(5., 12.5), (17, 224))
        if BASE is None:
            self.skipTest("pass --baseline for the full reference comparison")
        old = frozen("published", BASE/"run.py",
                     "64324feffceeffff854aa57b8c75b576aeb16a48e87e234a7d0b3b69142dd57b")
        ref = frozen("backend.published_sampler", BASE/"runtime/backend/sampler.py",
                     "01ea1221bc773576772b7de727ca55e1ba5d7c30001d370a3cf4b9184d13326e")
        self.assertEqual((ROOT/"render.sh").read_bytes(), (BASE/"render.sh").read_bytes())
        self.assertEqual(run.jobs(ROOT/"batch.json"), old.jobs(BASE/"batch.json"))
        self.assertEqual(run.ENGINES, old.ENGINES)
        self.assertEqual(run.jobs(None), old.jobs(None))
        # Normalize the new geometry expressions at the original 12.5 fps/848x480.
        mux_body = (ROOT/"mux.py").read_text().split(" dst=io.BytesIO()",1)[1]
        self.assertEqual(mux_body.replace("rate=rate","rate=Fraction(25,2)")
                         .replace("f.time_base=1/rate","f.time_base=Fraction(2,25)"),
                         (BASE/"mux.py").read_text().split(" dst=io.BytesIO()",1)[1])
        for flags in ([], ["--engine", "bf16"], ["--engine","legacy"], ["--jobs",str(ROOT/"batch.json")]):
            self.assertEqual(self.trace(old, flags), self.trace(run, flags))
        expected = digest(sample(ref,16))
        self.assertEqual(digest(sample(sampler,16)),expected)
        print("16-step proxy video/audio SHA-256", *expected)

    def test_resident_77_schedule(self):
        for flags, expected in (([], (True, True)), (["--no-fused-gate"], (True, False)),
                                (["--expert-legacy"], (False, False)),
                                (["--expert-legacy", "--no-fused-gate"], (False, False))):
            calls, *rest = self.trace(run, flags, variant="77+")
            self.assertEqual([item[1][4] for item in calls], [1,16])
            self.assertEqual(rest[-1], expected)
        for variant in ("Q1.5", None):
            self.assertEqual(self.trace(run, [], variant=variant)[-1], (None, None))
            for flag in ("--expert-legacy", "--no-fused-gate"):
                with self.assertRaisesRegex(ValueError, flag):
                    self.trace(run, [flag], variant=variant)

    def trace(self, module, flags, variant=None):
        calls = []
        out = self.path / str(len(list(self.path.iterdir())))
        session = Mock()
        def sample_call(model, swap, state, *a, **kw):
            calls.append((state, a, set(kw)))
            return (None, None)
        with contextlib.ExitStack() as stack:
            def stub(obj, name, **kw):
                return stack.enter_context(patch.object(obj,name,**kw))
            stub(sys,"argv",new=["run.py","--model","model","--output",str(out),*flags])
            stub(module.weights,"inspect_checkpoint",return_value=[])
            plan = stub(module.loader4090,"plan",return_value=(SimpleNamespace(variant=variant),39<<30,86<<30))
            stub(module.loader4090,"protect")
            stub(module,"available",return_value=99)
            stub(torch.cuda,"mem_get_info",return_value=(47<<30,48<<30))
            stub(torch.cuda,"empty_cache")
            stub(torch.cuda,"max_memory_allocated",return_value=0)
            stub(torch.cuda,"max_memory_reserved",return_value=0)
            stub(module.threading,"Thread")
            stub(module.text,"encode_text",side_effect=lambda path,p,*a,**k:p)
            stub(module,"decoders",return_value=())
            stub(module,"process_usage",return_value=(0,0))
            stub(module,"lock_libraries")
            load = stub(module.lowbit4090,"load_resident",return_value=session)
            stub(module.sampler,"sample",side_effect=sample_call)
            stub(module,"finish",return_value=b"test")
            with contextlib.redirect_stdout(io.StringIO()):
                module._render()
            session.close.assert_called_once()
            return (calls, plan.call_args, load.call_args, sorted(p.name for p in out.iterdir()),
                    stream.expert_mode,session.pipe.watch.report.call_count,
                    (vars(session.pipe).get("fast77"), vars(session.pipe).get("fused_gate77")))

    def test_cli_errors_before_loading(self):
        short = self.path/"old.safetensors"
        short.write_bytes(b"fake")
        bad = self.path/"bad.png"
        Image.new("RGB",(100,100)).save(bad)
        for opts in (["--steps","4"], ["--steps","10"], ["--frames","193"], ["--frames","64"],
                     ["--vram-gb","24"], ["--steps","6"], ["--dmd2",str(short)],
                     ["--steps","6","--dmd2","missing.safetensors"], ["--steps","6","--dmd2",str(short)],
                     ["--idle-seconds","1"], ["--first-frame",str(bad)], ["--steps","12","--first-frame",str(bad)]):
            with self.subTest(opts=opts), patch.object(sys,"argv",["run.py","--model","model",*opts]), \
                 patch.object(run.weights,"inspect_checkpoint",side_effect=AssertionError("model opened")), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.main()
        with patch.object(dmd2,"SIZE",4), self.assertRaisesRegex(ValueError,"SHA-256"):
            dmd2.load_cpu(short)

    def test_jobs_without_extended_options(self):
        path = self.path / "jobs.json"
        for row in ({"steps":8}, {"steps":12}, {"first_frame":"open.png"}, {"previous":True}):
            path.write_text(json.dumps([{},row]))
            with self.subTest(row=row), patch.object(sys, "argv",
                    ["run.py","--model","model","--jobs",str(path),"--plan"]), \
                 patch.object(run.weights,"inspect_checkpoint",side_effect=AssertionError("model opened")), \
                 contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit,"清单.*--steps 16.*--dmd2"):
                run.main()

    def test_eight_only(self):
        path = self.path / "jobs.json"
        path.write_text('[{"steps":8}]')
        for startup, options in ((None, ["--steps","8"]), (path, [])):
            opt = args("--dmd2","external",*options)
            self.assertTrue(clips.configure(opt))
            self.assertEqual(clips.read(startup,opt,"example"),[clips.Job("example",42,8,None,False)])

    def test_eight_requires_current_adapter(self):
        old = self.path / "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
        old.write_bytes(b"wrong version")
        initial = self.path / "jobs.json"
        initial.write_text('[{"steps":8}]')
        for request in (["--steps","8"], ["--jobs",str(initial),"--steps","16"]):
            for opt, reason in (([], "8 步需要 --dmd2"),
                                (["--dmd2",str(self.path/"missing")], "找不到"),
                                (["--dmd2",str(old)], "长度不符")):
                with self.subTest(request=request, reason=reason), \
                     patch.object(sys,"argv",["run.py","--model","model","--plan",*request,*opt]), \
                     patch.object(run.weights,"inspect_checkpoint",side_effect=AssertionError("model opened")), \
                     self.assertRaisesRegex(SystemExit,reason):
                    run._render()
        # Simulate the oversized file by metadata alone, without storing an adapter.
        with patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "stat", return_value=SimpleNamespace(st_size=184_000_000)), \
             self.assertRaisesRegex(ValueError, "长度不符"):
            dmd2.load_cpu(old)
        with patch.object(dmd2, "SIZE", old.stat().st_size), self.assertRaisesRegex(ValueError, "SHA-256"):
            dmd2.load_cpu(old)

    def test_eight_euler_schedule(self):
        # Independent reference for shift 7/3 at u = (8-i)/8. Include both endpoints.
        ref_v = torch.tensor([7*k/(8+6*k) for k in range(8,-1,-1)], dtype=torch.float32)
        ref_a = torch.tensor([3*k/(8+2*k) for k in range(8,-1,-1)], dtype=torch.float32)
        first = torch.full((48,1,30,53), -1.25)
        for fps, frames in ((12.5,65), (25,150)):
            session = SimpleNamespace(config=stream.config(), open=lambda *a, **kw: contextlib.nullcontext(Proxy()))
            previous = None
            count = 0
            def forward(seq, model, v, vt, u, at):
                nonlocal previous, count
                i = count
                self.assertEqual(vt[0].item(), 0)
                self.assertTrue(torch.equal(first, v[:, :1]))
                self.assertTrue((vt[1:] == ref_v[i]).all())
                self.assertEqual(at, ref_a[i].item())
                # Verify Euler updates (including the final descent to zero) in float32.
                if i:
                    last_v, last_a = previous
                    self.assertTrue(torch.equal(v[:,1:],last_v - (ref_v[i-1]-ref_v[i])*i))
                    self.assertTrue(torch.equal(u,last_a - (ref_a[i-1]-ref_a[i])*i))
                previous = v[:,1:].clone(),u.clone()
                count += 1
                return torch.full_like(v,i+1), torch.full_like(u,i+1)
            with patch.object(sampler.Sequence,"forward",autospec=True,side_effect=forward):
                v,u = sampler.sample(None, SimpleNamespace(fast_grouped_mm=False), torch.zeros(3,5120),
                                     848,480,frames/fps,fps,8,42,torch.device("cpu"),session=session,first_frame=first)
            self.assertEqual(count,8)
            self.assertTrue(torch.equal(first,v[:,:1]))
            self.assertTrue(torch.equal(v[:,1:],previous[0] - ref_v[7]*8))
            self.assertTrue(torch.equal(u,previous[1] - ref_a[7]*8))

    def test_layout(self):
        g = 1 << 30
        def header(path, check):
            i = int(path.name.split("-")[1]) - 2
            if i == -1:
                yield ["dense", (), torch.uint8, 0, int(17.522*g), "gpu"]
            if 2 <= i < 38:
                for bank, n in (("gate_up", 2), ("down", 1)):
                    key = f"block.layers.{i}.mlp.moe_mlp.W_{bank}.weight"
                    yield [key, (4096, 512*n, 512), torch.uint8, 0, n*g, "codes"]
                    yield [key + "_codebook_qtip", (), torch.float16, 0, 0, "gpu"]
        files = [Path(f"model-{i:05d}-of-00041.safetensors") for i in range(1,42)]
        loader = extended.loader4090
        with patch.object(loader, "header", header):
            for cap, budget, rolled, pinned in [(40,87,False,86), (30,82,True,82)]:
                specs, gpu, host = loader.plan(files, cap, budget, rolling=rolled)
                extended.q2_only(specs)
                self.assertEqual(host, pinned*g)
                self.assertAlmostEqual(gpu/g, cap-.478)
                self.assertEqual(sum(s[4] for group in specs for s in group if s[-1]=="ssd"),
                                 (16 if rolled else 0)*g)
                specs[3].pop()
                with self.assertRaisesRegex(ValueError, "2bit"):
                    extended.q2_only(specs)

    def test_plan_and_append(self):
        for frames, fps in ((189,12.5), (150,25), (186,25)):
            with self.subTest(frames=frames):
                self.run_batch(frames, fps)

    def run_batch(self, frames, fps):
        box, out = self.path/f"inbox{frames}", self.path/f"out{frames}"
        initial = self.path/"jobs.json"
        initial.write_text(json.dumps([dict(prompt="first",first_frame="open.png"),dict(prompt="first",steps=6),
                                       dict(prompt="text",steps=12),dict(prompt="text",steps=16)]))
        Image.new("RGB",(1664,936),"red").save(self.path/"open.png")
        (self.path/"Wan2.2_VAE.pth").touch()
        opts = ["run.py","--model","model","--jobs",str(initial),"--output",str(out),
                "--steps","8","--dmd2","external","--aux",str(self.path),"--frames",str(frames),"--fps",str(fps),"--inbox",str(box)]
        pipe = SimpleNamespace(watch=Mock())
        session = SimpleNamespace(pipe=pipe,close=Mock())
        calls, seeds = [], []
        def sample(*params,first_frame,multistep,**kwargs):
            seeds.append(params[8])
            self.assertEqual(params[5:7], (frames/fps, fps))
            calls.append((params[7],hasattr(pipe,"dmd2"),multistep,
                          None if first_frame is None else first_frame[0,0,0,0].item()))
            return first_frame, None
        def finish(*_,count,tail=None,**geometry):
            self.assertEqual(count,frames)
            self.assertEqual(geometry.get("fps", 12.5),fps)
            if tail:
                Image.new("RGB",(848,480),(0,0,len(calls))).save(tail,format="PNG")
                if len(calls)==2:
                    (box/"001.json").write_text('[{"prompt":"extra","steps":8,"previous":true}]')
                if len(calls)==6:
                    # The inbox copy is re-encoded under a new name.
                    Image.new("RGB",(848,480),(0,0,6)).save(box/"copy.png",compress_level=1)
                    (box/"002.json").write_text('[{"prompt":"extra","steps":8,"first_frame":"copy.png","seed":42}]')
                if len(calls)==7:
                    (box/"stop").touch()
            return b"mock"
        specs = [[] for i in range(41)]
        for i in dmd2.LAYERS:
            for bank in ("gate_up","down"):
                specs[i+1].append([f"block.layers.{i}.mlp.moe_mlp.W_{bank}.weight_codebook_qtip"])
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            def stub(obj,name,**kw):
                return stack.enter_context(patch.object(obj,name,**kw))
            stub(extended,"tokenizer")
            stub(extended.text,"_tokens",return_value=(torch.zeros(1,5),2))
            stub(run.weights,"inspect_checkpoint",return_value=[initial]*41)
            stub(extended.loader4090,"plan",return_value=(specs, int(29.522*(1<<30)),82<<30))
            direct = stub(ssd_down,"check_direct")
            stub(dmd2,"load_cpu",return_value={"adapter":True})
            load = stub(extended.loader4090,"load_resident",return_value=session)
            with patch.object(sys,"argv",opts+["--plan"]):
                run._render()
            load.assert_not_called()
            self.assertFalse(out.exists() or box.exists())
            self.assertEqual(direct.call_count,16)
            available = stub(run,"available",side_effect=[93.0])
            stub(extended.loader4090,"protect")
            stub(extended,"process_usage",return_value=(0,0))
            stub(extended,"lock_libraries")
            stub(extended.threading,"Thread")
            stub(extended.hm_attention,"_state",new={})
            stub(extended.hm_attention,"_sage")
            stub(extended.hm_attention,"_check")
            stub(extended,"encode_image",side_effect=lambda im,aux:torch.full((48,1,30,53),float(im.getpixel((0,0))[0])))
            encode = stub(extended.text,"encode_text",return_value=torch.zeros(3,5120))
            stub(dmd2,"transfer")
            stub(run,"decoders",return_value=())
            stub(run,"finish",side_effect=finish)
            stub(sampler,"sample",side_effect=sample)
            stub(torch.cuda,"mem_get_info",return_value=(46<<30,48<<30))
            for method in ("memory_reserved","empty_cache","synchronize","set_per_process_memory_fraction",
                           "reset_peak_memory_stats","max_memory_allocated","max_memory_reserved"):
                stub(torch.cuda,method,return_value=0)
            with patch.object(sys,"argv",opts):
                run._render()
            available.assert_called_once()
            load.assert_called_once()
            self.assertTrue(load.call_args.kwargs["rolling"])
            session.close.assert_called_once()
            self.assertEqual(encode.call_count,3)
            self.assertEqual(calls,[(1,True,False,255),(8,True,False,255),(6,True,False,None),(12,False,True,None),
                                    (16,False,False,None),(8,True,False,0),(8,True,False,0)])
            self.assertEqual(seeds,[37,42,42,42,42,43,44])
            audits = [json.loads(row) for row in (out/"seed-audit.jsonl").read_text().splitlines()]
            self.assertEqual([a["effective"] for a in audits], seeds[1:])
            self.assertEqual(audits[-1]["sources"][-1],dict(clip=5,seed=43))
            self.assertEqual(audits[-1]["ancestor_seeds"],[42,43])
            self.assertFalse(audits[-1]["previous"])
            self.assertEqual(audits[-1]["first_rgb_sha256"],audits[-2]["tail_rgb_sha256"])
            self.assertTrue((out/"q2-06-44-s8.mp4").exists())
            self.assertFalse(hasattr(pipe,"dmd2"))
            self.assertEqual(len(list(out.glob("*.mp4"))),6)
            self.assertEqual(len(list(out.glob("*.last.png"))),6)
            self.assertEqual(len(list(box.glob("*.done"))),2)

    def test_chain_seed(self):
        path = self.path/"jobs.json"
        path.write_text('[{"seed":42},{"seed":42},{"seed":12},{}]')
        opt = args("--chain","--force-same-seed")
        self.assertTrue(clips.configure(opt))
        root, manual, distinct, default = clips.read(path,opt,"test")
        self.assertEqual(clips.continuation_seed(root,[],False),(42,"independent"))
        self.assertEqual(clips.continuation_seed(distinct,[(1,42)],False),(12,"explicit"))
        self.assertEqual(clips.continuation_seed(default,[(1,99)],False),(100,"derived"))
        self.assertEqual(clips.continuation_seed(default,[(1,0),(2,2**64-1)],False),(1,"derived"))
        first = sampler._noise((48,17,30,53),42,"base_video","cpu")[:, -1:]
        for force, expected in ((False,43),(True,42)):
            with contextlib.redirect_stderr(io.StringIO()) as msg:
                chosen, rec = extended.seed_decision(manual,first,17,[(1,42)],force,2)
            self.assertIn("过饱和",msg.getvalue())
            self.assertEqual(msg.getvalue().count("警告"),1)
            self.assertIn("--force-same-seed",msg.getvalue())
            self.assertEqual(chosen.seed,expected)
            self.assertEqual(rec["effective"],expected)
            self.assertAlmostEqual(rec["correlation_requested"],1)
            self.assertEqual(abs(rec["correlation_effective"]) >= .05,force)
            self.assertEqual(manual.seed,42)

    def test_no_standalone_force(self):
        for engine in ("fast","legacy","bf16"):
            opt = args("--force-same-seed")
            opt.engine = engine
            with self.assertRaisesRegex(ValueError,"不能单独使用"):
                clips.configure(opt)

    def test_seed_history(self):
        j = clips.Job("test",42,8,None,True)
        chosen, audit = extended.seed_decision(j,None,17,[(2,41)],False,3,{42,41})
        self.assertEqual(chosen.seed,43)
        self.assertEqual(audit["ancestor_seeds"],[41,42])
        with contextlib.redirect_stderr(io.StringIO()) as msg:
            j = clips.Job("test",42,8,None,True,True)
            chosen, _ = extended.seed_decision(j,None,17,[(2,43)],False,3,{42,43})
            self.assertEqual(chosen.seed,44)
            self.assertIn("重复",msg.getvalue())
        self.assertEqual(extended.seed_decision(j,None,17,[],False,4)[0].seed,42)

    def test_external_seed_warning(self):
        state = torch.get_rng_state()
        for frames,fps in ((65,12.5),(134,25),(150,25),(186,25),(189,12.5)):
            t = sampler.lengths(frames/fps,fps)[0]
            noise = sampler._noise((48,t,30,53),42,"base_video","cpu")
            for grid, explicit, force in ((t-1,False,False),(t-2,True,False),(8,False,True)):
                first = -noise[:,grid:grid+1]
                job = clips.Job("text",42,8,Path("clip.last.png"),False,explicit)
                with contextlib.redirect_stderr(io.StringIO()) as msg:
                    chosen, rec = extended.seed_decision(job,first,t,[],force,1)
                self.assertEqual(msg.getvalue().count("警告"),1)
                self.assertEqual(chosen.seed,42 if force else 43)
                self.assertEqual(rec["grid_requested"],grid)
                self.assertAlmostEqual(rec["correlation_requested"],-1)
                if not force:
                    self.assertEqual(rec["rule"],"correlation_derived")
                    self.assertLess(abs(rec["correlation_effective"]),extended.CORRELATION_LIMIT)
            self.assertEqual(extended.noise_peak(torch.zeros_like(first),t,42),(None,None))
        self.assertTrue(torch.equal(torch.get_rng_state(),state))

    def test_weak_correlation_and_retry(self):
        j = clips.Job("text",42,8,Path("external.png"),False)
        first = torch.zeros(48,1,30,53)
        with patch.object(extended,"noise_peak",side_effect=[(.038,8),(-.025,15),(.003,2)]), \
             contextlib.redirect_stderr(io.StringIO()):
            chosen, rec = extended.seed_decision(j,first,17,[],False,1)
        self.assertEqual((chosen.seed,rec["correlation_retries"],rec["grid_effective"]),(44,2,2))
        with patch.object(extended,"noise_peak",return_value=(.04,2)), self.assertRaisesRegex(ValueError,"16"):
            extended.seed_decision(j,first,17,[],False,1)

    def test_memory(self):
        with self.assertRaisesRegex(MemoryError,"93 GiB"):
            extended.check_capacity(92, 29.52*2**30, True, "cpu")
        with patch.object(torch.cuda,"memory_reserved",return_value=0), \
             patch.object(torch.cuda,"mem_get_info",return_value=(43<<30,48<<30)):
            with self.assertRaisesRegex(MemoryError,"显存"):
                extended.check_capacity(96, 29.52*2**30, True, "cpu")

    def test_first_frame(self):
        first = torch.randn(48,1,30,53)
        for sec,t,a,n in ((5.2,17,224,65),(15.12,48,652,189)):
            self.assertEqual(sampler.lengths(sec,12.5),(t,a))
            self.assertEqual(4*(t-1)+1,n)
            def forward(seq, model, v, vt, u, at):
                self.assertTrue(vt[0]==0 and (vt[1:]>0).all())
                self.assertTrue(torch.equal(v[:,:1],first))
                self.assertEqual(seq.valid,1590*t+a+3)
                return torch.ones_like(v),torch.ones_like(u)
            with patch.object(sampler.Sequence,"forward",autospec=True,side_effect=forward) as f:
                v,u = sample(sampler,6,sec,first_frame=first)
                self.assertEqual(f.call_count,6)
                self.assertTrue(torch.equal(v[:,:1],first))
                self.assertEqual((v.shape[1],len(u)),(t,a))
        for size in clips.IMAGE_SIZES:
            file = self.path/"first.png"
            Image.new("RGB",size).save(file)
            self.assertEqual(clips.image_rgb(file).size,size)

    def test_ab2(self):
        n=12
        grids=[[s*(n-i)/(n+(s-1)*(n-i)) for i in range(n+1)] for s in (7,3)]
        solver=fewsteps.Integrator(n)
        for values,grid in zip((solver.video,solver.audio),grids):
            torch.testing.assert_close(values,torch.tensor(grid,dtype=torch.float64),rtol=0,atol=1e-14)
        z=torch.zeros(2,dtype=torch.float64)
        buf=z.clone()
        expected=[0.,0.]
        for i in range(n):
            buf.fill_(i%4)
            solver.update(i,*z,*buf)
            for j,g in enumerate(grids):
                dt=g[i]-g[i+1]
                w=min(.6,dt/(2*(g[i-1]-g[i]))) if 0<i<n-1 else 0
                expected[j]-=dt*((1+w)*(i%4)-w*((i-1)%4))
                self.assertAlmostEqual(z[j].item(),expected[j],places=12)
        self.assertFalse(solver.history)
        self.assertNotEqual(digest(sample(sampler,12,multistep=True)),digest(sample(sampler,12)))

    def test_inbox(self):
        box = self.path/"inbox"
        opt=args("--inbox",str(box),"--chain","--frames","189")
        self.assertTrue(clips.configure(opt))
        first=clips.read(None,opt,"initial")
        box.mkdir()
        batches=clips.batches(first,opt,"initial",lambda jobs:None)
        self.assertEqual(next(batches),first)
        for k,row in enumerate([dict(seed=True),dict(steps=12),dict(first_frame="../x"),dict(prompt="next")]):
            (box/f"{k:03}.json").write_text(json.dumps([row]))
        (box/"004.part").touch()
        self.assertEqual(next(batches),[clips.Job("next",42,16,None,True)])
        (box/"stop").touch()
        self.assertFalse(list(batches))
        self.assertEqual(len(list(box.glob("*.rejected"))),3)
        self.assertEqual(len(list(box.glob("*.done"))),1)

    def test_inbox_survives_errors(self):
        box = self.path / "queue"
        opt = args("--inbox", str(box), "--idle-seconds", "1")
        clips.configure(opt)
        opt.inbox_identity = clips.open_inbox(box)
        initial = clips.read(None, opt, "initial")
        (box/"001.json").symlink_to(self.path / "missing")
        (box/"002.json").mkdir()
        (box/"003.json").touch()
        os.mkfifo(box/"004.json")
        (box/"005.json").write_text(json.dumps([dict(prompt=chr(0xd800))]))
        (box/"006.json").write_text('[{"prompt":"bad"}]')
        (box/"000.json").write_bytes(b"\xff")
        (box/"007.json").write_text('[{"prompt":"key"}]')
        (box/"008.json").write_text('[{"prompt":"unknown"}]')
        (box/"009.json").write_text('[{"prompt":"ok"}]')

        def validate(jobs):
            if jobs[0].prompt == "bad":
                raise TypeError("tokenizer")
            if jobs[0].prompt == "key":
                raise KeyError("tokenizer")
            if jobs[0].prompt == "unknown":
                raise Exception("other tokenizer error")

        rename = Path.rename
        def race(src, dest):
            if src.name == "003.json":
                src.unlink()
            return rename(src, dest)

        with patch.object(Path, "rename", race), contextlib.redirect_stdout(io.StringIO()):
            batches = clips.batches(initial, opt, "", validate)
            self.assertEqual(next(batches), initial)
            self.assertEqual(next(batches)[0].prompt, "ok")
            (box/"stop").touch()
            self.assertFalse(list(batches))
        self.assertEqual(len(list(box.glob("*.rejected"))), 8)
        self.assertEqual(len(list(box.glob("*.done"))), 1)

    def test_private_inbox(self):
        box = self.path / "queue"
        opt = args("--inbox", str(box))
        clips.configure(opt)
        clips.open_inbox(box)
        self.assertEqual(box.stat().st_mode & 0o077, 0)
        box.chmod(0o770)
        with self.assertRaises(ValueError):
            clips.check_inbox(box)
        box.chmod(0o700)
        with patch.object(os, "geteuid", return_value=box.stat().st_uid+1), self.assertRaises(ValueError):
            clips.check_inbox(box)
        data = box / "001.json"
        data.write_text('[{"first_frame":"first.png"}]')
        image = box / "first.png"
        image.touch()
        job, = clips.read(data, opt, "hello", 1)
        outside = self.path / "outside.png"
        Image.new("RGB", (848,480), "red").save(outside)
        image.unlink()
        image.symlink_to(outside)
        with self.assertRaisesRegex(ValueError,"符号链接"):
            clips.image_rgb(job.first)
        link = self.path / "startup.json"
        link.symlink_to(data)
        with self.assertRaisesRegex(ValueError,"符号链接"):
            clips.read(link, opt, "initial")

    def test_legacy_error(self):
        with patch.object(run, "_render", side_effect=ValueError("nonfinite output")), \
             self.assertRaisesRegex(ValueError, "nonfinite output"):
            run.main()

    def test_adapter(self):
        pipe=SimpleNamespace()
        with self.assertRaises(InterruptedError), fewsteps.bind(pipe,{2:object()}):
            self.assertIn(2,pipe.dmd2)
            raise InterruptedError()
        self.assertFalse(hasattr(pipe,"dmd2"))
        x=torch.randn(8,7)
        delta=dmd2.Delta(torch.randn(3,7),torch.randn(9,3))
        out=torch.zeros(8,9)
        delta.add(x,out)
        torch.testing.assert_close(out, x@delta.a.T@delta.b.T)

    def test_direct_read_integrity(self):
        # Use real file bytes and hashing, emulating only Linux's aligned read.
        sd = ssd_down
        path = self.path/"bank"
        data = bytes(range(256))*200
        path.write_bytes(data)
        offset, size = 125, 24000
        payload = data[offset:offset+size]
        record = sd.Range(path,offset,sd.identity(path.stat()),hashlib.sha256(payload).digest())
        slot = memoryview(bytearray(size))
        scratch = memoryview(bytearray(16384))
        def read(fd, buffers, pos):
            buf, = buffers
            self.assertEqual((pos%4096, len(buf)%4096), (0,0))
            result = os.pread(fd,len(buf),pos)
            buf[:len(result)] = result
            return len(result)
        with patch.object(sd,"G",size), patch.object(os,"O_DIRECT",0,create=True), \
             patch.object(os,"preadv",read,create=True):
            sd.check_direct(path)
            self.assertGreaterEqual(sd.direct(record,slot,scratch)[0],size)
            self.assertEqual(bytes(slot),payload)
            with self.assertRaisesRegex(OSError,"digest"):
                sd.direct(sd.Range(path,offset,record.stamp,bytes(32)),slot,scratch)
            path.write_bytes(data+b"x")
            with self.assertRaisesRegex(OSError,"changed"):
                sd.direct(record,slot,scratch)

    def test_rgb_pcm(self):
        if BASE is None:
            self.skipTest("pass --baseline for decoder output comparison")
        old = frozen("decoder_reference", BASE/"run.py",
                     "64324feffceeffff854aa57b8c75b576aeb16a48e87e234a7d0b3b69142dd57b")
        def render(*_):
            frames = torch.zeros(65,480,848,3,dtype=torch.float16)
            frames[-1] = torch.tensor([.125,.5,.75])
            return frames
        def digest_rgb_pcm(rgb,wave):
            self.assertEqual(wave.shape,(229320,2))
            return hashlib.sha256(rgb).digest(),hashlib.sha256(wave).digest()
        def ear(*a,**kw):
            return torch.arange(2*224*1024).reshape(1,2,-1)/500000
        def decode(module,**opts):
            with patch.object(module.media,"_render",render), patch.object(module,"movie",digest_rgb_pcm):
                return module.finish(None,torch.zeros(224,64),"cpu",None,ear,
                                     dict(mean=torch.zeros(64),std=torch.ones(64)),**opts)
        expected = decode(old)
        self.assertEqual(expected,decode(run))
        tail = self.path/"tail.part"
        self.assertEqual(expected,decode(run,tail=tail))
        self.assertEqual(clips.image_rgb(tail).getpixel((10,10)),(32,128,191))

    def test_rolling(self):
        sd=ssd_down
        specs=[[] for _ in range(41)]
        for i in sd.LAYERS:
            specs[i+1].append([f"block.layers.{i}.mlp.moe_mlp.W_down.weight",(4096,512,512),
                               torch.uint8,0,sd.G,"host"])
        sd.place(specs)
        self.assertEqual(sum(s[4] for group in specs for s in group if s[-1]=="ssd"),16<<30)
        pool=[memoryview(bytearray(1)) for _ in range(2)]
        def read(index,slot,scratch):
            slot[0]=index
            return 1,0.
        sync=Mock()
        ring=sd.Rolling({i:i for i in sd.LAYERS},pool,None,sync)
        with patch.object(sd,"direct",read),contextlib.closing(ring):
            for _ in range(2):
                ring.begin()
                for i in range(40):
                    ring.enter(i)
                    if i in sd.LAYERS:self.assertEqual(pool[sd.LAYERS.index(i)%2][0],i)
                ring.finish(True)
                self.assertEqual(ring.bytes,16)
        self.assertEqual(sync.call_count,32)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--baseline",type=Path)
    BASE=cli.parse_args().baseline
    unittest.main(argv=[sys.argv[0]],verbosity=2)
