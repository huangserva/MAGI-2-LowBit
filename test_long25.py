"""CPU-only checks: bounds, end-to-end row lifetime, real attention adapter and projection layout."""
import sys, os
from pathlib import Path
sys.path[:0]=[str(Path(__file__).parent)]
import run, torch
from backend import hm_attention, stream
from backend import long25 as l
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(2)
torch.manual_seed(42)
assert stream.StreamingTransformer.__call__ is not l.sliced
for sizes in ([300510,1299,4096],[300510,1299,3874],[298920,1292,3874],[19080,80,3874],[l.ROWS-3,5,17001],[1,1,1]):
    n=sum(sizes)
    cuts=list(l.partitions(sizes))
    assert len(cuts)<=19 and list(map(sum,zip(*(z for _,z in cuts))))==sizes
    assert [i for sl,_ in cuts for i in range(sl.start,sl.stop)]==list(range(n))
    host=sum(sum(z) for sl,z in cuts[::4])
    assert host*49152 <= 4*l.GIB
    for sl,z in cuts:
        assert sum(z)*24576<2**31
    if n>300000:
        for stride in (8192,10240,24576):assert n*stride>=2**31
        assert (n*8+63)*512<2**31 and n*6144<2**31
        print('MAX_OFFSETS',n,'host',host*49152/l.GIB,'device_store',(n-host)*49152/l.GIB,
              'bank',n*16384/l.GIB,'shared',n*12288/l.GIB,'prepared_and_slots',n*16384/l.GIB,
              'routing',n*16*8*8/l.GIB)
# Real _compute with CPU proxy for Sage. Test independent query windows, head groups,
# tail lengths and sink application. A tail of length 64 is square in Sage's LSE.
def ref(q,k,v):
    parts=[]
    for j in range(k.shape[1]):
        dots=torch.einsum('thd,sd->hts',q[:,j*8:j*8+8].float(),k[:,j].float())/128**.5
        parts.append((torch.einsum('hts,sd->thd',dots.softmax(-1),v[:,j].float()).bfloat16(),dots.logsumexp(-1)))
    return torch.cat([a for a,b in parts],1)[None],torch.cat([b for a,b in parts],0)[None]
saved=l.ROWS
l.ROWS=128
for n in (157,192,261):
    q,k,v=[torch.randn(n,h,128).bfloat16() for h in (64,8,8)]
    sinks=torch.randn(64)
    for log2 in (False,True):
        hm_attention._state['log2']=log2
        expect=hm_attention._compute(ref,q.clone(),k,v,sinks,n)
        got=l.full_core(ref,q.clone(),k,v,sinks)
        assert torch.equal(got.view(torch.int16),expect.view(torch.int16)), (n,log2)
print('CPU_ATTENTION_BITWISE_OK 6 cases')
l.ROWS=saved
# Run the actual sliced control flow with small deterministic substitutes for GPU kernels.
from types import SimpleNamespace as NS
from unittest.mock import patch
def lifecycle():
    sizes=[13,3,5]
    n=sum(sizes)
    chunks=list(l.partitions(sizes,6))
    class Bank:
        def __init__(self,*a):
            self.data=torch.zeros(n,4,1,dtype=torch.bfloat16)
            self.passid=0
        def walk(self,read=True,write=True):
            self.passid+=1
            for sl,z in chunks:
                yield sl,z,self.data[sl]
        def close(self):
            assert self.passid==80
    def layer(model,i):
        moe=2<=i<38
        def branch(b,s,sizes):
            v=s[:,0].clone()
            return torch.ones(len(s),4),torch.zeros(len(s),4,4),v
        def project(p,b,sizes,out,add):
            assert add
            out[:,:1].add_(b[:,:1])
        gl=NS(branch_inputs=branch,project=project,rotate=lambda b,z:b,adapter=1 if moe else None,
              mlp=lambda a,b,c,x,ctx:x+1)
        return NS(attention=NS(sinks=None),mlp=NS(merge_linear=i,moe_mlp=i),mhc_attn=None,mhc_mlp=None),gl
    seen=[]
    def qkv(gl,att,x,sizes,perm,rope,q,k,v,gates):
        q[:,0,0].copy_(x[:,0])
    def core(sage,q,k,v,sinks,**kw):
        assert kw['layer']==len(seen)
        seen.append(q[:,0,0].clone())
        q[:,0,0].copy_(q[:,0,0].roll(1))
        return q
    def split(gl,mod,x,z,bank,shared):
        bank[:,:1].copy_(x)
        shared[:,:1].fill_(1)
    def experts(p,m,b,o,interrupt):
        b[:,0].copy_(b[:,0].roll(-1))
    def save(model,out,sl,z,s):out[sl,:1].copy_(s[:,0])
    def update(s,x,p,r):
        s[:,0].copy_((s[:,0]+x[:,:1])%113)
    model=NS(pre=NS(width=24576,rope=lambda x:x),post=NS(out_dim=1),_staging=NS(dmd2=True,begin=lambda *a:None,finish=lambda *a:None),
        direct=True,cfg=NS(num_layers=40),step=0,more=True,cache=NS(),options=NS(token_chunk=512),interrupt=lambda:None,on_layer=lambda:None)
    with patch.multiple(l,Store=Bank,next_layer=layer,attention_core=core,project_qkv=qkv,
        project_out=lambda g,a,q,*b:q[:,0,:1],split_mlp=split,expert_alias=experts,
        embed=lambda model,x,t,f,sl,z,s:s[:,0].copy_(x[sl]),extract=save),patch.object(l.post4090,'update',update),patch.object(stream,'expert_mode','int8'),patch.dict(hm_attention._state,sage=True,strict_story=True):
        x=torch.arange(n).float().reshape(n,1)
        mod=torch.repeat_interleave(torch.arange(3),torch.tensor(sizes))
        got=l.sliced(model,x,torch.zeros(5,1),torch.zeros(n,96),mod,None,n)
        want=x[:,0]
        for i in range(40):
            assert torch.equal(seen[i],want)
            want=(want+want.roll(1))%113
            want=(want+1+(want.roll(-1) if 2<=i<38 else want))%113
        assert torch.equal(got[:,0],want) and model.step==1
    print('CPU_40_LAYER_BITWISE_OK slices',len(chunks),'A/B passes',80,'deferred_merges',36)
lifecycle()
assert not torch.cuda.is_initialized()

from backend import dmd2
for length in (23174,305823):
    sizes=[min(16384,length-i) for i in range(0,length,16384)]
    assert sizes==[sum(z) for _,z in l.partitions([length-4099,85,4014])]
delta=dmd2.Delta(torch.randn(32,32).bfloat16(),torch.randn(64,32).bfloat16())
x=torch.randn(23174,32).bfloat16()
a=torch.randn(23174,64).bfloat16()
b=a.clone()
for inputs,out in zip(x.split(16384),a.split(16384)):delta.add(inputs,out)
for sl,_ in l.partitions([19080,80,4014]):delta.add(x[sl],b[sl])
assert torch.equal(a.view(torch.int16),b.view(torch.int16))
print('DMD2_ROW_PARITY_CPU_OK')

from backend import sampler, data_proxy, magi2, ear_vae
seconds=754/25
t,a=sampler.lengths(seconds,25)
assert seconds==30.16 and t==189 and a==1299 and 750/25==30
cfg=stream.config()
p=cfg.evaluation_config.data_proxy_config
seq=data_proxy.Sequence(p,grid=(t,30,53),fps=25,stride=4,audio_len=a,text=torch.zeros(4096,5120,dtype=torch.bfloat16),refs=data_proxy.References(),device=torch.device('cpu'))
N=seq.total
assert seq.valid==N==305905 and seq.V==300510 and seq.A==1299
vpos=seq.coords[:seq.V:1590,1]
apos=seq.coords[seq.V:seq.V+a,1]
assert len(vpos)==189 and vpos[0]==0 and vpos.diff().min()>0 and apos.diff().min()>0
assert 29.9<float(vpos[-1])/p.time_pos_fps<30.2 and abs(float(apos[-1])/p.time_pos_fps-seconds)<.024
def fake(x,text,coords,modality,features,n):
    assert n==N and len(text)==4096 and features.shape==(N,64)
    rope=magi2.FourierRope(cfg.arch_config.hidden_size//cfg.arch_config.num_heads_q,True)(coords)
    assert rope.shape==(N,96) and rope.isfinite().all()
    print('TIMELINE',N,len(vpos),vpos[-1].item(),len(apos),apos[-1].item(),p.time_pos_fps,tuple(rope.shape))
    return x
video=torch.randn(48,t,30,53)
audio=torch.randn(a,64)
vout,aout=seq.forward(fake,video,torch.ones(t),audio,1.0)
assert torch.equal(vout,video) and torch.equal(aout,audio)
assert N*4*6144>2**31 and N*10240>2**31 and N*8192>2**31 and N*6144<2**31
class TestAudio:
    def transformers(self,x):return x
    def decoder(self,x):return x[:,:2].repeat_interleave(1024,-1)
z=torch.arange(a,dtype=torch.float32)[None,:,None].expand(1,a,64)
wave=ear_vae.AudioDecoder.forward(TestAudio(),z)
assert wave.shape==(1,2,1330176) and torch.equal(wave[0,0],torch.arange(a).repeat_interleave(1024).float())

print('LONG_AUDIO_CPU_OK',wave.shape)
import argparse, json, tempfile
import clips, extended
parser = argparse.ArgumentParser()
clips.add_options(parser)
def config(**kw):
    args = parser.parse_args([])
    opts = dict(engine="fast", fps=25., seconds=30, dmd2=Path("v3"), output=tmp/"new")
    opts.update(kw)
    vars(args).update(opts)
    assert clips.configure(args)
    return args
def reject(fn,*args,**kwargs):
    try:
        fn(*args,**kwargs)
    except ValueError:
        return
    raise AssertionError((args,kwargs))
with tempfile.TemporaryDirectory() as folder:
    tmp=Path(folder)
    args=config()
    assert (args.frames,args.steps,args.video_keep)==(750,8,50)
    assert config(video_keep=100).video_keep==100
    assert clips.read(None,args,"hello")[0].steps==8
    for case in [dict(seconds=15),dict(fps=12.5),dict(frames=130),dict(engine="bf16"),
                 dict(steps=16),dict(dmd2=None),dict(chain=True),dict(first_frame="x"),
                 dict(inbox="in"),dict(expert_legacy=True),dict(force_same_seed=True)]:
        reject(config,**case)
    for jobs in [[{},{}],[{"first_frame":"x"}],[{"steps":6}],[{"previous":True}]]:
        path=tmp/"jobs.json"
        path.write_text(json.dumps(jobs))
        reject(clips.read,path,args,"hello")
for count,name,gb,sm in [(1,"4090",48,9),(2,"4090",48,9),(1,"4090",24,9),
                         (1,"4090",12,9),(1,"5090",48,9),(1,"4090",48,6)]:
    prop=NS(name="NVIDIA GeForce RTX "+name,total_memory=gb*2**30,major=8,minor=sm)
    with patch.multiple(torch.cuda,device_count=lambda:count,get_device_properties=lambda _:prop):
        if (count,name,gb,sm)==(1,"4090",48,9):
            extended.check_long_device(None)
        else:
            reject(extended.check_long_device,None)
assert not torch.cuda.is_initialized()
print("LONG30_CPU_OK")

# Check the real sliced QKV/output adapter dispatch, including the partial
# last video slice with both audio and text. No CUDA allocations or kernels.
def projection_test():
    class Kernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: None
    qkv_calls, proj_calls = [], []
    def add(x, raw):
        qkv_calls.append((len(x), len(raw)))
    def gated(q, perm, gates):
        proj_calls.append((len(q), len(perm)))
        return q.new_empty(len(q), 32)
    with torch.device('meta'), patch.multiple(l.hm_dense, _head_finish=Kernel(), _gate_rotate=Kernel()), \
            patch.object(l.hm_kernels, 'h16', lambda device: None):
        norm = NS(num_modality=1, weight=torch.empty(128))
        att = NS(pre_norm=norm, q_norm=norm, k_norm=norm, linear_proj=None, linear_qkv=None,
                 linear_g=NS(num_modality=1, weight=torch.empty(64,6144)))
        gl = NS(norm_rotate=lambda *a, **kw: None, project=lambda p,a,z,out:out,
                rows=lambda *a:[None]*3, spread=lambda z,f:f(0,sum(z),0,'int8'),
                adapter=NS(qkv=NS(add=add), proj=NS(gated=gated,b=torch.empty(6144,32))))
        for sl, sizes in l.partitions([300510,1299,4014]):
            n = sl.stop-sl.start
            q,k,v = [torch.empty(n,h,128) for h in [64,8,8]]
            gates, perm = torch.empty(n,64), torch.arange(n)
            l.project_qkv(gl,att,torch.empty(n,6144),sizes,perm,torch.empty(n,96),q,k,v,gates)
            assert l.project_out(gl,att,q,gates,sizes,perm).shape == (n,6144)
    assert qkv_calls == proj_calls == [(16384,16384)]*18 + [(10911,10911)]
    print('LONG30_DMD2_BOTH_PROJECTIONS_OK', len(qkv_calls), qkv_calls[-1])
projection_test()
assert not torch.cuda.is_initialized()

# Exercise actual selection, packing, global windows and sink logic at the
# full prompt length without allocating the attention tensors on a GPU.
def coverage_test():
    n, video = 305823, 300510
    def sage(q, k, v):
        assert k.shape == v.shape
        calls.append((len(q),len(k)))
        return q[None], q.new_empty(1,64,len(q))
    with torch.device("meta"):
        q, k, v = [torch.empty(n,h,128) for h in (64,8,8)]
        sinks = torch.empty(64)
        calls = []
        l.full_core(sage,q,k,v,sinks)
        assert calls == [(32768,n)]*9 + [(10911,n)]
        calls.clear()
        l.sparse25.attend(sage,q,k,v,sinks,n,video,50)
        blocks, keep = l.sparse25.budget(video,50)
        packed = n - (blocks-keep)*64
        assert calls == [(8192,packed)]*36 + [(video-36*8192,packed),(n-video,n)]
        print("LONG30_SPARSE_LAYOUT_OK",len(calls),calls[-2:])
coverage_test()
assert not torch.cuda.is_initialized()

def store_test():
    """Use the real two-lane traversal with small host-backed CPU buffers."""
    from contextlib import nullcontext
    from unittest.mock import Mock

    store = l.Store.__new__(l.Store)
    store.dev = 'cpu'
    store.cuts = list(l.partitions([53, 1, 1], 3))
    store.local = {}
    store.host = {}
    for i, (_, sizes) in enumerate(store.cuts):
        target = store.local if i % 4 else store.host
        target[i] = torch.zeros(sum(sizes))
    store.buf = [torch.zeros(3) for _ in range(2)]
    store.dma = [Mock(), Mock()]
    main = Mock()
    with patch.multiple(torch.cuda, current_stream=lambda _: main, stream=nullcontext):
        for p in range(80):
            for sl, _, rows in store.walk(read=p > 0, write=p != 79):
                expected = torch.arange(sl.start, sl.stop) + p
                if p:
                    assert torch.equal(rows, expected)
                rows.copy_(expected + 1)
        store.close()
    assert main.wait_event.call_count == 400
    for lane, events in zip(store.dma, (240,160)):
        assert lane.record_event.call_count == lane.wait_stream.call_count == events
        lane.synchronize.assert_called_once()
    print("LONG30_RESIDUAL_WALK_OK", len(store.host), len(store.local), 80)

store_test()
assert not torch.cuda.is_initialized()
