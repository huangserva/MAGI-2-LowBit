"""Eager low-bit MAGI loader. Read once in offset order, then close every shard.
Only packed expert indices and sign bytes can be offloaded. Mixed code streams
share power-of-two slabs. Include allocator rounding in the memory plan.
"""
import hashlib
import re
import math
import json
import os
from pathlib import Path
from contextlib import contextmanager
import torch
from .lowbit4090 import Resident,Shard,FORMATS
from . import mixed_layout as mixed
from .stream import StreamingTransformer,config
from .watch4090 import Watch,lock_libraries

G=1<<30
TYPES=dict(F32=torch.float32,F16=torch.float16,BF16=torch.bfloat16,
           F8_E4M3=torch.float8_e4m3fn,U8=torch.uint8,I8=torch.int8,I16=torch.int16)

class Plan(list):
    variant = None
    gains = None


class Probe:
    layout = None


class ShardCheck(Probe):
    """Hash the exact header bytes from planning and the payload as it is staged."""
    def __init__(self,path):
        self.path=path
        try:
            with path.with_suffix('.sha256').open('rb') as side:
                fields=side.read(256)
            match=re.fullmatch(rb'([a-fA-F0-9]{64})[ \t]+\*?'+re.escape(os.fsencode(path.name))+rb'\r?\n?',fields)
        except OSError as exc:
            raise OSError(f'Missing or unreadable SHA-256 for {path}') from exc
        if not match:raise ValueError(f'Invalid SHA-256 record for {path}')
        self.expected=match[1].decode().lower()
        self.digest=hashlib.sha256()
        self.identity=None

    def check_file(self,f):
        info=os.fstat(f.fileno())
        current=(info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
        if self.identity is not None and current!=self.identity:
            raise OSError(f'Shard changed during loading: {self.path}')
        self.identity=current

    def verify(self,f):
        self.check_file(f)
        actual=self.digest.hexdigest()
        if actual!=self.expected:
            raise OSError(f'SHA-256 mismatch for {self.path}: expected={self.expected} actual={actual}')


def header(path,check=None):
    with path.open('rb',buffering=0) as f:
        if isinstance(check,ShardCheck):check.check_file(f)
        prefix=f.read(8)
        n=int.from_bytes(prefix,'little')
        if not 0<n<=16<<20:raise ValueError(path)
        raw=f.read(n)
        if len(prefix)!=8 or len(raw)!=n:raise EOFError(path)
        if isinstance(check,ShardCheck):
            check.digest.update(prefix)
            check.digest.update(raw)
        try:h=json.loads(raw,object_pairs_hook=mixed.unique)
        except ValueError as exc:raise ValueError(f'Invalid header in {path}') from exc
        meta=h.pop('__metadata__',None)
        layout=mixed.inspect(f,h,n+8,meta,FORMATS)
        if check is not None:check.layout=layout
        if 2<=int(path.name.split('-')[1])-2<=37 and not any('.moe_mlp.W_' in k for k in h):
            raise ValueError('Missing expert banks')
        if not h:raise ValueError(f'Empty shard {path}')
        pos=n+8
        for key,meta in sorted(h.items(),key=lambda item:item[1]['data_offsets'][0]):
            start,end=meta['data_offsets']
            shape=tuple(meta['shape'])
            dtype=TYPES[meta['dtype']]
            if start+n+8!=pos or end-start!=math.prod(shape)*dtype.itemsize or any(d<=0 for d in shape):
                raise ValueError(f'Invalid storage interval {path} {key}')
            tier='gpu'
            if key.endswith('.comfy_quant'):tier='meta'
            elif layout and '.moe_mlp.W_' in key and key.endswith(('.weight_q1','.weight_q15','.weight_q2')):
                tier='codes'
            elif '.moe_mlp.W_' in key and key.endswith(('.weight','.weight_idx','.weight_signs')):
                tier='codes'
                if dtype!=torch.uint8 or end-start not in (G//2,G,2*G):
                    raise ValueError(f'Expected 1/2-bit expert payload at {path} {key}')
            yield [key,shape,dtype,pos,end-start,tier]
            pos+=end-start
        if pos!=os.fstat(f.fileno()).st_size:raise ValueError(path)

def plan(files,gpu_gib,host_gib,*,checks=None,rolling=False):
    if len(files)!=41 or len(set(files))!=41:raise ValueError('Expected 41 distinct ordered files')
    if any(path.name!=f'model-{i:05d}-of-00041.safetensors' for i,path in enumerate(files,1)):
        raise ValueError('Shards out of order')
    if not (math.isfinite(gpu_gib) and math.isfinite(host_gib) and gpu_gib>0 and host_gib>0):
        raise ValueError('Invalid memory budget')
    specs=Plan()
    layouts={}
    for i,path in enumerate(files,-1):
        check=Probe()
        if checks is not None:
            check=checks[path]=ShardCheck(path)
        try:
            specs.append(list(header(path,check)))
            if check.layout:layouts[i]=check.layout
        except (KeyError,TypeError,AttributeError,IndexError,ValueError) as exc:
            raise ValueError(f'Invalid header in {path}: {exc}') from exc
    if layouts:
        if rolling:raise ValueError('混合权重不支持 2bit 轮换。77+ 原生 25 fps 请用 --fps 25 --frames 130 --steps 8 和 --dmd2，Q1.5 仅支持 12.5 fps 65 帧')
        try:specs.variant,specs.gains=mixed.bind(files,layouts,ShardCheck,checks)
        except (KeyError,TypeError,AttributeError,IndexError) as exc:
            raise ValueError(f'Invalid mixed model metadata: {exc}') from exc
        gpu_gib=min(gpu_gib,38)
    gpu=sum(s[4] for group in specs for s in group if s[-1]=='gpu')
    host=0
    for group in specs:
        for s in group:
            if s[-1]!='codes':continue
            if gpu+s[4]<=gpu_gib*G:
                s[-1]='gpu'
                gpu+=s[4]
            else:
                s[-1]='host'
                host+=s[4]
    if rolling:
        from . import ssd_down as sd
        if (gpu_gib,host_gib)!=(30,82):
            raise ValueError("189 帧和 25 fps 须使用 30 GiB 权重预算和 82 GiB 锁页预算")
        sd.place(specs)
        slots=sd.SLOTS
        gpu=sum(s[4] for group in specs for s in group if s[-1]=='gpu')
        host=sum(s[4] for group in specs for s in group if s[-1]=='host')+slots*G
        if host!=82*G:
            raise ValueError("轮换计划未达到 82 GiB")
    if specs.variant:host=sum(slabs(specs)[0])
    if host>host_gib*G or gpu>gpu_gib*G:
        raise MemoryError(f'Model needs {gpu/G:.4f} GiB GPU + {host/G:.4f} GiB pinned')
    return specs,gpu,host

def slabs(specs):
    # No tensor crosses a slab boundary; account for PyTorch pinned rounding.
    sizes, loc = [], {}
    tensors = sorted(((n,key) for group in specs for key,_,_,_,n,tier in group
                      if tier=='host'),reverse=True)
    for n,key in tensors:
        if key in loc or not 0<n<=4*G:raise ValueError(key)
        j=next((i for i,used in enumerate(sizes) if used+n<=4*G),len(sizes))
        if j==len(sizes):sizes.append(0)
        loc[key]=(j,sizes[j])
        sizes[j]+=n
    return [1<<(n-1).bit_length() for n in sizes],loc

class Pinned:
    def __init__(self,specs):
        self.sizes,self.loc=slabs(specs)
        self.pool={}
    def view(self,key,shape):
        j,offset=self.loc[key]
        if j not in self.pool:
            n=self.sizes[j]
            protect(n)
            self.pool[j]=torch.empty(n,dtype=torch.uint8,pin_memory=True)
        return self.pool[j].narrow(0,offset,math.prod(shape)).view(shape)

def protect(n):
    mem=dict(row.split(':') for row in Path('/proc/meminfo').read_text().splitlines())
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip()[3:].lstrip('/')
    stats=dict((k,int(v)) for k,v in (row.split() for row in (cg/'memory.stat').read_text().splitlines()))
    if (cg/'memory.swap.max').read_text().strip()!='0':raise MemoryError('Run under MemorySwapMax=0')
    floor=max(float(os.getenv('MAGI_FLOOR','5')),5)+.5
    if int(mem['MemAvailable'].split()[0])*1024<n+floor*G:
        raise MemoryError(f'Available system memory would fall below {floor} GiB')
    if sum(stats[k] for k in ('anon','shmem','kernel'))+n+G>int((cg/'memory.max').read_text()):
        raise MemoryError('Process memory limit too low')

class Session:
    def __init__(self,pipe,files):
        self.pipe,self.files=pipe,tuple(files)
        self.config=config()
        self.active=False
    @contextmanager
    def open(self,root,swap,device,advance,interrupt,cfg,*,files=None):
        if self.active or not self.pipe.ready or (files is not None and tuple(map(Path,files))!=self.files):
            raise ValueError('Closed, busy or mismatched resident session')
        if swap.experts_per_batch!=16 or swap.token_chunk!=512 or not swap.prefetch:
            raise ValueError('Use the tested 16/512 prefetch schedule')
        self.active=True
        try:
            transformer = StreamingTransformer
            if getattr(self.pipe, "long_keep", None) is not None:
                from .long25 import LongTransformer
                transformer = LongTransformer
            model=transformer(root,swap,device,advance,interrupt,cfg,files=self.files,resident=self.pipe)
            try:yield model
            finally:model.close()
        finally:self.active=False
    def close(self):
        if self.active:raise RuntimeError('Session in use')
        try:self.pipe.finish()
        finally:
            if self.pipe.watch is not None:self.pipe.watch.close()
            if getattr(self.pipe,"rolling",None) is not None:
                self.pipe.rolling.close()
            self.pipe.ready=False
            self.pipe.handles.clear()

def exact(f,view,digest):
    while len(view):
        size=f.readinto(view)
        if not size:raise EOFError(f.name)
        digest.update(view[:size])
        view=view[size:]

@torch.inference_mode()
def load_resident(files,device,gpu_gib=40,host_gib=87,*,rolling=False,profile=None):
    files=tuple(map(Path,files))
    checks={}
    planner = profile.plan if profile else plan
    specs,gpu,host=planner(files,gpu_gib,host_gib,checks=checks,rolling=rolling)
    if profile:
        from . import low77
        profile.limit(device)
    device=torch.device(device)
    if rolling:
        from . import ssd_down as sd
        if torch.cuda.mem_get_info(device)[0]<gpu+15*G:
            raise MemoryError("Insufficient CUDA workspace for 189 frames or 25 fps")
        pipe=sd.Pipe(device)
        layers,count=sd.LAYERS,sd.SLOTS
        protect(G*count)
        slots=[torch.empty(G,dtype=torch.uint8,pin_memory=True) for _ in range(count)]
        records={}
    else:
        # Profile.limit already included resident CUDA allocations and reserved pages.
        if not profile and torch.cuda.mem_get_info(device)[0]<gpu+5.6*G:raise MemoryError('Insufficient CUDA workspace')
        pipe=low77.sd.Pipe(device) if profile and specs.stages else Resident(device)
    stages = trunk = None
    if profile:
        if specs.slot_size:trunk=low77.Slot(specs.offsets,specs.slot_size,device)
        if specs.stages:
            stages=low77.Stages(specs)
    pipe.gpu,pipe.host=gpu,host
    pinned=Pinned(specs) if specs.variant else None
    scratch=torch.empty(16<<20,dtype=torch.uint8,pin_memory=True)
    view=memoryview(scratch.numpy())
    for i,(path,group) in enumerate(zip(files,specs),-1):
        if trunk is not None and i>=0:
            h=pipe.handles[i]=low77.LayerShard()
            h.slot=trunk
        else:
            h=pipe.handles[i]=Shard()
        if specs.variant:h.alpha=specs.gains.get(i)
        with path.open('rb',buffering=0) as f:
            check=checks[path]
            check.check_file(f)
            f.seek(group[0][3])
            for key,shape,dtype,offset,size,tier in group:
                if f.tell()!=offset:raise ValueError(path)
                if tier=='disk77':
                    h.values[key]=stages.load(i,key,shape,path,f,check)
                    continue
                if tier=='ssd':
                    slot=slots[len(records)%count]
                    if size!=G or dtype!=torch.uint8 or not slot.is_pinned():
                        raise ValueError(key)
                    raw_view=memoryview(slot.numpy())
                    exact(f,raw_view,check.digest)
                    records[i]=sd.Range(path.resolve(strict=True),offset,check.identity,hashlib.sha256(raw_view).digest())
                    h.values[key]=slot.view(shape)
                    os.posix_fadvise(f.fileno(),offset,size,os.POSIX_FADV_DONTNEED)
                    continue
                if pinned and tier=='host':
                    tensor=pinned.view(key,shape)
                    if profile and dtype==torch.int8:tensor=tensor.view(dtype)
                else:
                    if tier=='host':protect(size)
                    tensor=torch.empty(shape,dtype=dtype,device=device if tier=='gpu' else 'cpu',
                                       pin_memory=tier=='host')
                raw=tensor.reshape(-1).view(torch.uint8)
                for j in range(0,size,len(view)):
                    dest=raw[j:j+len(view)]
                    if tier=='gpu':
                        exact(f,view[:dest.numel()],check.digest)
                        dest.copy_(scratch[:dest.numel()])
                    else:exact(f,memoryview(dest.numpy()),check.digest)
                h.values[key]=tensor
                if size>=128<<20:
                    os.posix_fadvise(f.fileno(),offset,size,os.POSIX_FADV_DONTNEED)
            if f.tell()!=os.fstat(f.fileno()).st_size:raise ValueError(path)
            check.verify(f)
        if 2<=i<38:
            for name,n,k in (('gate_up',4096,512),('down',512,2048)):
                h.bank(f'block.layers.{i}.mlp.moe_mlp.W_{name}',(4096,n,k))
    torch.cuda.synchronize(device)
    if os.getenv("MAGI_LOCK_LIBS")=="1":lock_libraries()
    watched = [f for i, f in enumerate(files, -1) if i not in layers] if rolling else files
    if stages:
        watched=[f for i,f in enumerate(files,-1) if i not in stages.records]
    pipe.watch=Watch(watched)
    pipe.watch.check_detached("loaded")
    if rolling:
        if tuple(records)!=layers:
            raise RuntimeError("固态盘轮换分片清单不符")
        pipe.rolling=sd.Rolling(records,[memoryview(slot.numpy()) for slot in slots],view,pipe.stream.synchronize)
    if stages:stages.attach(pipe,profile)
    pipe.ready=True
    return Session(pipe,files)
