"""CPU only. Real layout metadata, synthetic payloads, actual O_DIRECT on tiny fixtures."""
import contextlib
import copy
import ctypes
import threading
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'runtime'), str(ROOT)]
os.environ.update(CUDA_VISIBLE_DEVICES='', MAGI_FAST='1')
import torch
import board77 as board
import compare77
from backend import low77 as low, loader4090 as ld, lowbit4090 as lb, weights

G = 1 << 30


def fixture(root, disk):
    files, specs = [], ld.Plan()
    specs.variant = '77+'
    specs.gains = {}
    specs.offsets, specs.slot_size = {}, 512
    specs.stages = {}
    for i in range(-1, 40):
        path = root/f'model-{i+2:05d}-of-00041.safetensors'
        group, data = [], bytearray()
        for j in range(8 if disk and i >= 0 else 3):
            key = f'L{i}.{j}.weight'
            n = 256 if j < 2 else (j*1025+1 if disk else 37)
            tier = 'gpu' if i < 0 else 'host'
            if i >= 0 and j < 2:
                specs.offsets[key] = j*256
            if i >= 0 and j >= 2 and disk:
                specs.stages[key] = (i%2, len(data)-512)
                tier = 'disk77'
            group.append([key,(n,),torch.int8 if j<2 else torch.uint8,len(data),n,tier])
            data.extend(bytes([(i+j+129)%256])*n)
        path.write_bytes(data)
        path.with_suffix('.sha256').write_text(hashlib.sha256(data).hexdigest()+'  '+path.name+'\n')
        files.append(path)
        specs.append(group)
    return files, specs


@contextlib.contextmanager
def fake_device(specs):
    def plan(files, gpu, host, *, checks, rolling):
        for p in files:
            checks[p] = ld.ShardCheck(p)
            with p.open('rb') as f:
                checks[p].check_file(f)
        return specs, 512, 4096
    profile = Mock(plan=plan)
    empty = torch.empty
    def alloc(*a, **kw):
        kw.pop('pin_memory', None)
        return empty(*a, **kw)
    with (torch.inference_mode(), patch.object(torch.cuda,'current_stream',return_value=Mock()),
          patch.object(torch,'empty',alloc), patch.object(torch.cuda,'Stream',return_value=Mock()),
          patch.object(torch.cuda,'mem_get_info',return_value=(47*G,48*G)),
          patch.object(torch.cuda,'synchronize'), patch.object(ld,'protect'),
          patch.object(low,'SLOT',32768), patch.object(lb.Shard,'bank',return_value=None)):
        yield profile


class Test77(unittest.TestCase):
    def test_real_plan(self):
        files = weights.inspect_checkpoint(MODEL)
        old,g,h = ld.plan(files,40,87,checks={})
        self.assertEqual((old.variant,g,h),('77+',40791754240,34*G))
        for target, disk, expected, layers in ((12,False,70,0),(24,False,58,0),
                                                (12,True,40,20),(24,True,40,13)):
            profile = low.Profile(target,disk,lambda:95)
            specs, gpu, host = profile.plan(files,40,87,checks={},rolling=False)
            self.assertEqual(host,expected*G)
            self.assertEqual(specs.slot_size,(594<<20) if target==12 else 0)
            self.assertEqual(len(specs.stages),layers*6)
            if disk:
                self.assertEqual(specs.disk_bytes, {12:36144021504,24:23586275328}[target])
                self.assertEqual(len(profile.probes),layers)
                for index,group in enumerate(g for g in specs if any(r[-1]=='disk77' for r in g)):
                    spans = [r for r in group if r[-1]=='disk77']
                    self.assertEqual(len(spans),6)
                    self.assertEqual({specs.stages[r[0]][0] for r in spans},{index % 2})
            self.assertEqual(specs.gains,old.gains)
            self.assertLess(gpu + 7.25*G,target*10**9)
            sizes,locations = ld.slabs(specs)
            ranges = [[] for _ in sizes]
            self.assertEqual(sum(sizes)+(4*G if disk else 0),host)
            for i,group in enumerate(specs):
                pos = group[0][3]
                dense = stage = 0
                for row,baseline in zip(group,old[i]):
                    self.assertEqual(row[:-1],baseline[:-1])
                    key,shape,dt,off,n,tier = row
                    self.assertEqual(pos,off)
                    pos += n
                    if tier == 'host':
                        j,start = locations[key]
                        ranges[j].append((start,start+n))
                    if tier == 'disk77':
                        j,start = specs.stages[key]
                        self.assertEqual(start,stage)
                        stage += n
                        self.assertLessEqual(stage,low.SLOT)
                    if dt == torch.int8 and i and target==12:
                        self.assertEqual(specs.offsets[key],dense)
                        dense += n
                        self.assertLessEqual(dense,specs.slot_size)
                self.assertEqual(files[i].stat().st_size,pos)
            for cap,spans in zip(sizes,ranges):
                end = 0
                for a,b in sorted(spans):
                    self.assertEqual(a,end)
                    end = b
                self.assertLessEqual(end,cap)
        old.variant = 'Q1.5'
        self.assertRaises(ValueError,low.arrange,old,12)

    def test_trunk_in_stream(self):
        from backend import stream
        files = weights.inspect_checkpoint(MODEL)
        specs,_,_ = low.Profile(12,False,lambda:95).plan(files,40,87,checks={},rolling=False)
        slot = low.Slot(specs.offsets,specs.slot_size,'meta')
        cfg = stream.config().arch_config
        for i, group in enumerate(specs[1:]):
            h = low.LayerShard()
            h.slot, h.alpha = slot, specs.gains.get(i)
            with files[i+1].open('rb',buffering=0) as f:
                for key,shape,dt,off,n,tier in group:
                    if key.endswith(('.comfy_quant','.tier_id','.tier_slot')):
                        self.assertLessEqual(n,65536)
                        f.seek(off)
                        x = torch.frombuffer(bytearray(f.read(n)),dtype=dt).view(shape)
                    elif key in slot.offsets:
                        # Broadcast a single CPU byte, evaluate only storage geometry on meta.
                        x = torch.zeros(1,dtype=dt).expand(shape)
                    else:
                        x = torch.empty(shape,dtype=dt,device='meta')
                    h.values[key] = x
            with torch.device('meta'):
                layer = stream.m.TransformerLayer(cfg,i)
            with h as active:
                stream._load(active,layer,f'block.layers.{i}.',torch.device('meta'))
                for key,view in active.views.items():
                    self.assertEqual(view.storage_offset(),slot.offsets[key])
                    self.assertTrue(view.is_contiguous())
                self.assertEqual(layer.attention.linear_qkv.matrix.parts[0].device.type,'meta')
            self.assertIsNone(slot.owner)

    def test_limits(self):
        for target, ram, gpu in [(12,70,3.19),(24,58,13.99)]:
            profile = low.Profile(target,False,lambda:ram+14.999)
            profile.host, profile.gpu = ram*G, gpu*G
            with patch.object(torch.cuda,'mem_get_info') as info:
                self.assertRaises(MemoryError,profile.limit,'cpu')
                info.assert_not_called()
            low.require_ram(ram+15,ram*G)
            self.assertAlmostEqual(low.fraction(target,gpu*G,47*G,48*G,0)*48,target*1e9/G-2.75)
            self.assertRaises(MemoryError,low.fraction,target,gpu*G,43*G,48*G,0)
            board.check(target,48*G,target*10**9-3*G//2,.02)
            self.assertRaises(MemoryError,board.check,target,48*G,target*10**9-3*G//2+1,.02)
            self.assertTrue(board.check(target,48*G,1,.251))
            self.assertRaises(RuntimeError,board.check,target,48*G,1,float('nan'))
            self.assertRaises(MemoryError,low.fraction,target,gpu*G,47*G,48*G,0,5*G)
        self.assertRaises(MemoryError,low.require_ram,float('nan'),40*G)

    def test_interrupted_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            for disk in (False,True):
                files,specs = fixture(Path(tmp),disk)
                with fake_device(specs) as profile:
                    def load():
                        return ld.load_resident(files,'cpu',profile=profile)
                    exact = ld.exact
                    def stop(f,d,h):
                        if f.name == str(files[4]):
                            raise KeyboardInterrupt
                        exact(f,d,h)
                    with patch.object(ld,'exact',stop):
                        self.assertRaises(KeyboardInterrupt,load)
                    self.assertFalse(any(os.path.realpath(f).startswith(tmp+'/') for f in Path('/proc/self/fd').iterdir()))
                    data = files[4].read_bytes()
                    files[4].write_bytes(data[:-1])
                    self.assertRaises(EOFError,load)
                    files[4].write_bytes(data[:-1]+bytes([0]))
                    self.assertRaises(OSError,load)
                    files[4].write_bytes(data)
                    session = load()
                    pipe = session.pipe
                    try:
                        if disk:
                            # Model SageAttention RetryStep, including a live adjacent prefetch.
                            pipe.begin()
                            for i in range(5):
                                pipe.current = i
                            self.assertEqual(pipe.rolling.runs,0)
                        for step in range(2):
                            pipe.begin()
                            for i in range(40):
                                pipe.current = i
                                h = pipe.handles[i]
                                with h:
                                    self.assertRaises(RuntimeError,pipe.handles[(i+1)%40].__enter__)
                                    for j in range(8 if disk else 3):
                                        t = h.get_tensor(f'L{i}.{j}.weight')
                                        self.assertTrue((t.view(torch.uint8) == i+j+129).all())
                                self.assertRaises(RuntimeError,h.get_tensor,f'L{i}.0.weight')
                            pipe.finish(step+1)
                        self.assertIsNone(pipe.watch.issue)
                        if disk:
                            self.assertEqual(pipe.rolling.runs,2)
                            self.assertEqual(profile.step.call_count,2)
                            self.assertEqual(profile.step.call_args.args[0]['banks'],40)
                            files[2].write_bytes(b'changed')
                            pipe.begin()
                            with self.assertRaises(OSError):
                                for i in range(40):
                                    pipe.current = i
                    finally:
                        session.close()
                    self.assertFalse(pipe.handles)
                    self.assertFalse(pipe.ready)

    def test_slot_abort(self):
        h = low.LayerShard()
        h.slot = low.Slot({'a':0},16,'cpu')
        h.values['a'] = torch.arange(16,dtype=torch.int8)
        with self.assertRaises(KeyboardInterrupt):
            with h:
                raise KeyboardInterrupt
        with h:
            self.assertTrue(torch.equal(h.get_tensor('a'),h.values['a']))

    def test_profile_in_full_entry(self):
        import run, extended, low77_run
        import numpy as np
        from PIL import Image
        from types import SimpleNamespace
        events = []
        def encode(*a,**kw):
            events.append('encode')
            return torch.zeros(3,5120)
        def load(*a,**kw):
            events.append('load')
            self.assertEqual(kw['profile'].target,12)
            return SimpleNamespace(pipe=SimpleNamespace(watch=Mock()),close=Mock())
        def sample(*a,**kw):
            self.assertFalse(hasattr(kw['session'].pipe, 'fast77'))
            self.assertFalse(hasattr(kw['session'].pipe, 'fused_gate77'))
            events.append(('sample',a[7],a[8]))
            return None,None
        def finish(*a,tail=None,**kw):
            if tail:
                Image.new('RGB',(848,480)).save(tail,format='PNG')
            return run.movie(np.zeros((65,1,1,3),'u1'),np.zeros((4,2),'f'))
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            def stub(obj,key,**kw):
                return stack.enter_context(patch.object(obj,key,**kw))
            out = Path(tmp)/'out'
            stub(sys,'argv',new=['low77_run.py','--model',str(MODEL),'--output',str(out),
                                 '--vram-gb','12','--aux',tmp,'--dmd2','dummy'])
            stack.enter_context(patch.dict(sys.modules,{'sageattention.core':SimpleNamespace(SM89_ENABLED=True)}))
            stub(run,'available',return_value=95)
            stub(run,'movie',return_value=b'fake')
            stub(run,'finish',side_effect=finish)
            stub(run,'decoders',side_effect=lambda *a:events.append('decoders') or ())
            stub(extended,'tokenizer')
            stub(extended.text,'_tokens',return_value=(torch.zeros(1,5),2))
            stub(extended.text,'encode_text',side_effect=encode)
            stub(extended.dmd2,'load_cpu',return_value={'adapter':True})
            stub(extended.dmd2,'transfer')
            stub(extended.sampler,'sample',side_effect=sample)
            stub(extended,'lock_libraries')
            stub(extended.threading,'Thread')
            stub(ld,'protect')
            stub(ld,'load_resident',side_effect=load)
            stub(torch.cuda,'mem_get_info',return_value=(47*G,48*G))
            stub(torch.cuda,'set_per_process_memory_fraction',side_effect=lambda *a:events.append('limit'))
            for name in ('memory_reserved','max_memory_reserved','max_memory_allocated','synchronize',
                         'reset_peak_memory_stats','empty_cache'):
                stub(torch.cuda,name,return_value=0)
            low77_run.worker()
            self.assertEqual(events,['limit','encode','encode','decoders','load',('sample',1,37),
                                     ('sample',8,42),('sample',8,42)])
            for j in (1,2):
                got = json.loads((out/f'hash-{j}.json').read_bytes())
                self.assertEqual(len(got['per_frame']),65)
                self.assertEqual(got['limit'],12)
                self.assertEqual(got['seed'],42)
            timeline,_ = compare77.stages(out,['face','nightmarket'])
            self.assertEqual(timeline[-1][1],'exit')

    def test_pin_and_board_accounting(self):
        import low77_run
        with patch.dict(os.environ, {'PYTORCH_ALLOC_CONF':'roundup_power2_divisions:[256:1,512:2],pinned_num_register_threads:1'}):
            config = low77_run.pin_config()
            self.assertEqual(config,low77_run.pin_config())
            self.assertIn('pinned_use_cuda_host_register:True',config)
            self.assertIn('pinned_num_register_threads:8',config)
            self.assertIn('[256:1,512:2]',config)
        profile = low.Profile(12,False,lambda:95)
        profile.board = Mock()
        profile.board.read.return_value = board.Memory(12*G,10*G,2*G)
        profile.host,profile.gpu = 70*G,3.19*G
        with (patch.object(ld,'protect'),patch.object(torch.cuda,'mem_get_info',return_value=(11*G,12*G)),
              patch.object(torch.cuda,'memory_reserved',return_value=G//2),
              patch.object(torch.cuda,'set_per_process_memory_fraction')):
            profile.limit('cpu')
            self.assertAlmostEqual(profile.ceiling*12,12e9/G-3)
            profile.board.read.return_value = board.Memory(12*G,G,11*G)
            self.assertRaises(MemoryError,profile.limit,'cpu')

    def test_six_spans_two_readers(self):
        # Two adjacent layers enter concurrently, with distinct ordinary 4K-aligned buffers.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'payload'
            data = bytes(range(251))*300
            path.write_bytes(data)
            stamp = low.sd.identity(path.stat())
            records = []
            for i in range(6):
                pos = i*10010+4091
                sha = hashlib.sha256(data[pos:pos+8193]).digest()
                records.append((i*8193,8193,low.sd.Range(path,pos,stamp,sha)))
            pool = [memoryview(bytearray(6*8193)) for _ in range(2)]
            entered = threading.Barrier(2,timeout=4)
            addrs = set()
            preadv = os.preadv
            def read(fd, bufs, pos):
                addr = ctypes.addressof(ctypes.c_char.from_buffer(bufs[0]))
                if addr % 4096 or pos % 4096 or len(bufs[0]) % 4096:
                    raise AssertionError('unaligned')
                if addr not in addrs:
                    addrs.add(addr)
                    entered.wait()
                return preadv(fd,bufs,pos)
            ring = low.sd.Rolling({3:records,4:records},pool,None,Mock(),read=low.read_layer,workers=2)
            try:
                with patch.object(os,'preadv',read), patch.object(os,'open',wraps=os.open) as opened:
                    ring.begin()
                    ring.enter(3)
                    ring.enter(4)
                    ring.finish(True)
                    self.assertEqual(opened.call_count,2)
                    self.assertEqual(len(addrs),2)
                for buf in pool:
                    for offset,n,record in records:
                        self.assertEqual(buf[offset:offset+n],data[record.offset:record.offset+n])
                offset,n,rec = records[-1]
                records[-1]=(offset,n,low.sd.Range(path,rec.offset,stamp,b'bad'))
                ring.begin()
                self.assertRaises(OSError,ring.enter,3)
                self.assertRaises(OSError,ring.finish,False)
                self.assertFalse(ring.running)
                self.assertEqual(ring.runs,1)
                records[-1]=(offset,n,rec)
                ring.begin()
                ring.enter(3)
                ring.enter(4)
                ring.finish(True)
                self.assertEqual(ring.runs,2)
            finally:
                ring.close()

    def test_disk_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'probe'
            p.write_bytes(bytes(range(256))*256)
            with (patch.object(low,'device_for',return_value=Path('test-device')),
                  patch.object(low,'CHUNK',16384),patch.object(low.sd,'direct',wraps=low.sd.direct) as direct,
                  patch.object(low.sd.time,'monotonic',side_effect=[0,.00001,1,1.00001])):
                low.probe_disk([p])
                self.assertEqual(direct.call_count,2)
            with (patch.object(low,'device_for',return_value=Path('test-device')),
                  patch.object(low,'CHUNK',16384),patch.object(low.sd,'direct',return_value=(32768,1))):
                self.assertRaises(OSError,low.probe_disk,[p])
            with patch.object(low,'device_for',side_effect=OSError('HDD')):
                self.assertRaises(OSError,low.probe_disk,[p])
            with (patch.object(low,'device_for',return_value=Path('test-device')),
                  patch.object(os,'preadv',side_effect=OSError('EINVAL'))):
                self.assertRaises(OSError,low.probe_disk,[p])

    def test_classify_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'film'
            path.mkdir()
            (path/'board-complete').touch()
            trace = path.with_suffix('.board.csv')
            header = 'epoch_ns,used_bytes,total_bytes,gap_ms\n'
            timeline = [(1,'load',0),(400000000,'clip',1),(600000000,'exit',0)]
            def replay(rows):
                trace.write_text(header+''.join(f'{ms*1000000},1,{48*G},{gap}\n' for ms,gap in rows))
                return compare77.telemetry(path,12,timeline)
            self.assertEqual(replay([(0,0),(300,300),(500,200),(610,110),(1000,390)]),set())
            self.assertEqual(replay([(0,0),(350,350),(620,270)]),{1})
            self.assertRaises(ValueError,replay,[(0,0),(300,300)])

    def test_disk_replay_both_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'film'
            path.mkdir()
            (path/'board-complete').touch()
            path.with_suffix('.board.csv').write_text(
                'epoch_ns,used_bytes,total_bytes,gap_ms\n'
                f'1,1,{48*G},0\n100000001,1,{48*G},100\n')
            plan=dict(target=12,banks=20,payload=36144021504)
            (path/'disk-plan.json').write_text(json.dumps(plan))
            for order in [('face','nightmarket'),('nightmarket','face')]:
                audits, events = [], []
                def mark(phase,i):
                    events.append(dict(ns=2+len(events),phase=phase,clip=i))
                mark('text',0)
                mark('decoders',0)
                mark('load',0)
                for j in range(17):
                    i = (j+7)//8
                    if j==9:
                        mark('decode',1)
                    mark('warmup' if j==0 else 'clip',i)
                    events[-1]['SSD_STEP']=dict(step=j+1,banks=20,direct_bytes=plan['payload'],
                            read_and_sha_s=25,wait_s=13,sync_s=0)
                mark('decode',2)
                mark('exit',0)
                for i,key in enumerate(order,1):
                    movie=path/f'q2-{i:02d}-42-s8.mp4'
                    movie.write_bytes(b'fixture')
                    got=json.loads((compare77.REF/(key+'-public77.json')).read_text())
                    got.update(limit=12,disk=True,mp4=hashlib.sha256(movie.read_bytes()).hexdigest())
                    (path/f'hash-{i}.json').write_text(json.dumps(got))
                    audits.append(dict(clip=i,output=movie.name,effective=42,requested=42))
                    io=dict(shard_watch_clear=True,shard_error=None,stage=f'muxed-{i}',
                            process_read_bytes=plan['payload']*8,major_faults=0,watch_scope='non-rolling shards')
                    movie.with_suffix('.json').write_text(json.dumps(io))
                def replay():
                    for name,rows in [('seed-audit',audits),('stages',events)]:
                        (path/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
                    return compare77.verify(path,12,True)
                self.assertTrue(replay())
                # First two markers describe the text encoder and decoders.
                events[4]['SSD_STEP']['banks']=19
                self.assertRaises(ValueError,replay)
                events[4]['SSD_STEP']['banks']=20
                events[4]['SSD_STEP']['direct_bytes']=0
                self.assertRaises(ValueError,replay)
                events[4]['SSD_STEP']['direct_bytes']=plan['payload']
                missing=events.pop(4)
                self.assertRaises(ValueError,replay)
                events.insert(4,missing)
                audits[1]['effective']=43
                self.assertRaises(ValueError,replay)
                audits[1]['effective']=42
                io['watch_scope']='wrong scope'
                movie.with_suffix('.json').write_text(json.dumps(io))
                self.assertRaises(ValueError,replay)

    def test_exit_boundary(self):
        import io
        # Simulated wall-clock rollback. Monotonic stage and sample clocks remain aligned.
        timeline = [(1,'decode',2),(200_000_000,'exit',0)]
        marker = dict(phase='decode', clip=2, ns=199_000_000, mono_ns=199_000_000,
                      board=8*G, board_ns=198_000_000)
        def replay(prev, event):
            trace = ('epoch_ns,used_bytes,total_bytes,gap_ms,mono_ns\n'
                     f'8000,1,{48*G},0,1\n7000,1,{48*G},{prev/1e6},{prev}\n'
                     f'6000,1,{48*G},3020,3200000000\n')
            with patch.object(Path,'open',return_value=io.StringIO(trace)), patch.object(Path,'is_file',return_value=True):
                return compare77.telemetry(Path('film'),12,timeline,[event])
        self.assertEqual(replay(180_000_000,marker),set())
        self.assertEqual(replay(179_999_999,marker),{2})
        self.assertEqual(replay(180_000_000,dict(marker,board_ns=100)),{2})
        self.assertEqual(replay(180_000_000,dict(marker,board=0)),{2})
        self.assertRaises(MemoryError,replay,180_000_000,dict(marker,board=11*G))

    def test_parent_sigterm(self):
        import io, signal
        before = signal.getsignal(signal.SIGTERM)
        child = Mock()
        child.poll.return_value = None
        def spawn(command):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
            return child
        with (patch.object(Path,'open',return_value=io.StringIO()), patch.object(board,'Board') as factory,
              patch.object(board.subprocess,'Popen',side_effect=spawn)):
            factory.return_value.__enter__.return_value.read.return_value = board.Memory(48*G,40*G,8*G)
            with self.assertRaises(SystemExit) as exc:
                board.supervise(12,'fixture',['simulated'])
        self.assertEqual(exc.exception.code,143)
        child.terminate.assert_called_once()
        child.wait.assert_called_once()
        self.assertEqual(signal.getsignal(signal.SIGTERM),before)

    def test_independent_board_handles(self):
        import low77_run
        def call(self,name,*args):
            if name == 'nvmlDeviceGetCount_v2':
                args[0]._obj.value = 1
            if name == 'nvmlDeviceGetMemoryInfo':
                obj = args[1]._obj
                obj.total,obj.used,obj.free = 48*G,8*G,40*G
        with (patch.dict(os.environ,CUDA_VISIBLE_DEVICES='0'),patch.object(board.c,'CDLL'),
              patch.object(board.Board,'call',call),patch.object(low77_run,'worker') as worker):
            with board.Board() as parent:
                low77_run.render()
                child = worker.call_args.args[0]
                self.assertIsNot(parent,child)
                self.assertEqual(parent.read().used,8*G)
                self.assertGreater(parent.last_sample_ns,0)
                worker.side_effect = OSError('NVML error')
                self.assertRaises(OSError,low77_run.render)
                self.assertEqual(parent.read().used,8*G)

    def test_watchdog_keeps_recording(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(board,'Board') as factory,
              patch.object(board.subprocess,'Popen') as spawn, patch.object(board.time,'sleep'),
              patch.object(board.time,'monotonic',side_effect=[0,1.276,4.604])):
            factory.return_value.__enter__.return_value.read.return_value = board.Memory(48*G,40*G,8*G)
            proc = spawn.return_value
            proc.poll.side_effect = [None,0,0]
            proc.returncode = 0
            trace = Path(tmp)/'trace'
            board.supervise(12,trace,['fixture'])
            proc.terminate.assert_not_called()
            self.assertIn('3328.0',trace.read_text())

    def test_watchdog(self):
        fake = Mock()
        fake.read.side_effect = [board.Memory(48*G,47*G,G),board.Memory(48*G,37*G,11*G)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(board,'Board') as factory, patch.object(board.subprocess,'Popen') as spawn:
            factory.return_value.__enter__.return_value = fake
            proc = spawn.return_value
            proc.poll.return_value = None
            self.assertRaises(MemoryError,board.supervise,12,Path(tmp)/'test.csv',['simulated'])
            proc.terminate.assert_called_once()
            proc.wait.assert_called_once()

    def test_compare(self):
        jobs = json.loads((compare77.REF/'jobs.json').read_bytes())
        for job,name in zip(jobs,('face','nightmarket')):
            ref = json.loads((compare77.REF/(name+'-public77.json')).read_bytes())
            self.assertEqual(job,{k:ref[k] for k in ('prompt','steps','seed')})
            compare77.compare(ref,ref)
            other = copy.deepcopy(ref)
            other['per_frame'][23] = '0'*64
            self.assertRaises(ValueError,compare77.compare,ref,other)
            self.assertRaises(ValueError,compare77.compare,ref,dict(ref,pcm='x'))
            self.assertRaises(ValueError,compare77.compare,ref,dict(ref,seed=43))

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    MODEL = Path(sys.argv.pop(1))
    unittest.main(verbosity=2)
