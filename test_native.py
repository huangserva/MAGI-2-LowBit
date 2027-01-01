"""25 fps 采样时轴和解码测试。只在 CPU 上运行，用替代算子，不调用媒体工具。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_release as r
import torch,unittest,contextlib
from unittest.mock import patch,MagicMock
from types import SimpleNamespace
from fractions import Fraction
import mux
from backend import sampler, media, turbo_vaed, stream

class Native(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(sampler.lengths(5.2,25),(33,224))
        self.assertEqual(sampler.lengths(6,25),(38,259))
        self.assertEqual(sampler.lengths(7.44,25),(47,321))
        self.assertEqual(sampler.lengths(6,12.5)[0],20)
        self.assertEqual(sampler.lengths(6.04,25)[0],39)
        for fps,n in [('25','65'),('12.5','150'),('25','189')]:
            with self.assertRaises(ValueError):
                r.clips.configure(r.args('--frames',n,'--fps',fps))

    def test_no_tail_condition(self):
        session = SimpleNamespace(config=stream.config(), open=lambda *a, **kw: contextlib.nullcontext(r.Proxy()))
        for n in (150, 186):
            signals = []
            def forward(seq, model, v, vt, u, at):
                signals.append((vt[0].item(), vt[-1].item(), v[:, -1:].clone()))
                return torch.ones_like(v), torch.ones_like(u)
            def render(first):
                return sampler.sample(None, SimpleNamespace(fast_grouped_mm=False), torch.zeros(3,5120),
                                      848,480,n/25,25,6,42,torch.device("cpu"),session=session,
                                      first_frame=first)[0]
            with patch.object(sampler.Sequence,"forward",autospec=True,side_effect=forward):
                base = render(None)
                first = torch.full_like(base[:, :1], -2.5)
                fixed = render(first)
            self.assertTrue(torch.equal(fixed[:, :1], first))
            self.assertTrue(torch.equal(base[:, 1:], fixed[:, 1:]))
            self.assertEqual(len(signals), 12)
            for (_, end, tail), (start, end2, tail2) in zip(signals[:6], signals[6:]):
                self.assertEqual(start, 0)
                self.assertGreater(end, 0)
                self.assertEqual(end, end2)
                self.assertTrue(torch.equal(tail, tail2))

    def test_positions(self):
        cfg=stream.config()
        session=SimpleNamespace(config=cfg,open=lambda *x,**kw:contextlib.nullcontext(r.Proxy()))
        for width,height in [(848,480)]:
            area=(width//16)*(height//16)
            def forward(seq,model,v,vt,u,at):
                self.assertEqual(tuple(v.shape),(48,38,height//16,width//16))
                self.assertEqual(len(u),259)
                self.assertEqual(seq.valid,area*38+259+3)
                axis=seq.coords[:area*38:area,1]
                seconds=259/cfg.evaluation_config.data_proxy_config.audio_latent_fps
                self.assertAlmostEqual(axis[1].item(),5*(1/25+(seconds-1/25)/74),places=5)
                self.assertAlmostEqual(seq.coords[area*38,1].item(),2.5/cfg.evaluation_config.data_proxy_config.audio_latent_fps,places=6)
                return torch.zeros_like(v),torch.zeros_like(u)
            with patch.object(sampler.Sequence,'forward',autospec=True,side_effect=forward) as f:
                sampler.sample(None,SimpleNamespace(fast_grouped_mm=False),torch.zeros(3,5120),
                    width,height,6,25,6,42,torch.device('cpu'),session=session)
                self.assertEqual(f.call_count,6)

    def test_decoder(self):
        class Fake:
            first=5
            step=4
            windows=turbo_vaed.TurboDecoder.windows
            def __call__(self,z,first):
                return torch.linspace(-1,1,24).view(1,1,-1,1,1).expand(1,3,-1,16,16)
        rows=list(media._tiles(16,16))
        for t, n in ((38,150), (47,186)):
            frames=media._render(Fake(),torch.zeros(48,t,1,1),25,'cpu',torch.float32,rows,rows,None,None)
            self.assertEqual(frames.shape,(n,16,16,3))
            self.assertTrue(torch.equal(frames[-1],frames[-2]))
            self.assertFalse(torch.equal(frames[-2],frames[-3]))

    def test_finish_25(self):
        class FakeWindows:
            def windows(self, z):
                _, _, t, h, w = z.shape
                signals = torch.linspace(-1, 1, 4*t-3)
                yield signals[None, :, None, None].expand(3, -1, 16*h, 16*w)

        def ear(z, interrupt=None):
            return torch.zeros(1, 2, z.shape[1]*1024)

        for n, t, a, samples in [(130,33,224,229320),(150,38,259,264600), (186,47,321,328104)]:
            def pack(rgb, wave, *, fps):
                self.assertEqual(fps, 25)
                self.assertEqual(rgb.shape, (n,480,848,3))
                self.assertEqual(wave.shape, (samples,2))
                self.assertEqual(Fraction(n,fps), Fraction(len(wave),44100))
                self.assertTrue((rgb[-1] == rgb[-2]).all())
                self.assertFalse((rgb[-2] == rgb[-3]).all())
                return rgb[-1].tobytes()
            with r.tempfile.TemporaryDirectory() as tmp, patch.object(r.run,"movie",side_effect=pack):
                tail = Path(tmp)/"tail.part"
                pixels = r.run.finish(torch.zeros(48,t,30,53), torch.zeros(a,64), "cpu",
                                      FakeWindows(), ear, dict(mean=torch.zeros(64),std=torch.ones(64)),
                                      count=n, tail=tail, fps=25)
                self.assertEqual(pixels, r.clips.image_rgb(tail).tobytes())

    def test_mux(self):
        for n,w,h,fps in [(65,848,480,12.5),(130,848,480,25),(150,848,480,25),(186,848,480,25)]:
            with patch.object(mux,'av',MagicMock()) as av:
                import numpy as np
                frames=np.broadcast_to(np.zeros((1,1,3),dtype='u1'),(n,h,w,3))
                audio=np.zeros((int(n*44100/fps),2),'f')
                av.VideoFrame.from_ndarray.side_effect=lambda *a,**k: SimpleNamespace()
                av.AudioFrame.from_ndarray.side_effect=lambda *a,**k: SimpleNamespace()
                with patch.object(np,'ascontiguousarray',side_effect=lambda x,**kw:x):
                    mux.movie(frames,audio,fps=fps)
                out=av.open.return_value.__enter__.return_value
                self.assertEqual(out.add_stream.call_args_list[0].kwargs['rate'],Fraction(fps))
                v=[c.args[0] for c in out.add_stream.return_value.encode.call_args_list if c.args and c.args[0] is not None and c.args[0].time_base != Fraction(1,44100)]
                self.assertEqual(len(v),n)
                self.assertEqual(v[-1].time_base*(v[-1].pts+1),Fraction(n)/Fraction(fps))

if __name__=='__main__':
    unittest.main(verbosity=2)
