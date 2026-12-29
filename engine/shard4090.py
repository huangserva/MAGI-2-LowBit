"""Direct-only loader for the fixed MAGI 41-file INT4 layout."""
import json
import logging
import resource
import math
import os
import time
from pathlib import Path
import torch
from . import timing4090 as trace

log=logging.getLogger(__name__)
PAGE=4096
M=1<<20
TYPES={'F32':torch.float32,'U8':torch.uint8,'I8':torch.int8}
GATE='mlp.moe_mlp.W_gate_up.weight'
DOWN='mlp.moe_mlp.W_down.weight'


def paths(root):
    files=[Path(root)/f'model-{i:05d}-of-00041.safetensors' for i in range(1,42)]
    if not all(p.is_file() and p.stat().st_size>8192 for p in files):
        raise ValueError('Expected 41 original MAGI INT4 shards')
    return files


def thread_counters():
    # Exactly one unbuffered proc read. Its own length and syscall appear in
    # the *next* snapshot; subtract both before comparing with preadv.
    with open('/proc/thread-self/io','rb',buffering=0) as f:
        data=f.read(4096)
    row=dict(line.split(b':') for line in data.splitlines())
    return int(row[b'rchar']),int(row[b'syscr']),int(row[b'read_bytes']),len(data)


def checked_read(fd,dst,offset,expected,*,loading):
    before=thread_counters()
    start=time.perf_counter()
    count=os.preadv(fd,[dst],offset)
    elapsed=time.perf_counter()-start
    after=thread_counters()
    if trace.detail:
        trace.cpu['direct'].append((start,elapsed))
    chars=after[0]-before[0]-before[3]
    calls=after[1]-before[1]-1
    physical=after[2]-before[2]
    # Only the last, short-at-EOF request has alignment bytes beyond its payload.
    aligned=(expected+PAGE-1)//PAGE*PAGE
    extra=physical-aligned
    if (count!=expected or calls!=1 or chars!=count or len(dst)!=aligned
            or extra<0 or extra%PAGE or extra>(4*PAGE if loading else 0)):
        path=os.readlink(f'/proc/self/fd/{fd}')
        raise OSError(f'MAGI direct read mismatch {path} {offset=} {expected=} {count=} '
                      f'{chars=} {calls=} {aligned=} {physical=}')
    return aligned,physical


def fetch(fd,dst,offset,expected):
    return checked_read(fd,dst,offset,expected,loading=False)[1]


def audit(path,step,expected,actual,*,verified=None):
    # 20261229 trace: preload only, 0..4 extra storage blocks per shard.
    # Require independent syscall accounting. No credit for missing bytes,
    # extra model reads, or any discrepancy during denoising.
    extra=actual-expected
    if verified is None:
        error=extra!=0
    else:
        error=(verified!=expected or extra<0 or extra%PAGE!=0 or extra>(4*PAGE if step==0 else 0))
    if trace.root:
        trace.emit('io',shard=path.name,step=step,planned=expected,actual=actual,
                   verified_aligned=verified,storage_extra=extra,failed=error)
    if error:
        raise OSError(f'MAGI storage discrepancy {path} step={step} planned={expected} actual={actual} {verified=}')
    if extra:
        log.warning('MAGI preload %s: verified aligned bytes %d, additional block IO %d',path.name,verified,extra)


def task_snapshot():
    """Physical reads for each live thread, plus completed child processes."""
    tasks={}
    for path in Path('/proc/self/task').iterdir():
        try:
            row=dict(line.split(':') for line in (path/'io').read_text().splitlines())
            tasks[int(path.name)]=int(row['read_bytes'])
        except (FileNotFoundError,ProcessLookupError):
            continue
    return tasks,resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock*512


def audit_process(step,planned,physical,readers,before):
    if physical==planned:return
    current,children=task_snapshot()
    base,previous_children=before
    delta={tid:n-base.get(tid,0) for tid,n in current.items() if n!=base.get(tid,0)}
    worker=sum(n for tid,n in delta.items() if tid in readers)
    others={tid:n for tid,n in delta.items() if tid not in readers}
    reaped=children-previous_children
    extra=physical-planned
    error=(worker!=planned or extra<=0 or extra%PAGE!=0 or reaped<0
           or any(n<0 for n in delta.values()) or sum(others.values())+reaped!=extra)
    fields=dict(step=step,planned=planned,process_bytes=physical,reader_bytes=worker,
                other_threads=others,reaped_child_bytes=reaped,extra=extra,failed=error)
    if trace.root:trace.emit('process_io',**fields)
    if error:raise OSError(f'MAGI unexplained process reads: {fields}')
    log.warning('MAGI non-reader storage IO, model readers matched exactly: %s',fields)


class Handle:
    def __init__(self):
        self.values={}

    def keys(self):
        return self.values.keys()

    def get_tensor(self,key):
        return self.values[key]

    def __enter__(self):
        return self

    def __exit__(self,*args):
        return False


def populate(pipe,layer,path,fd,heads,scratch):
    """Read metadata and resident spans once. Pack adjacent ranges before aligning.
    Only the volatile middle of each head will be read during denoising.
    """
    size=os.fstat(fd).st_size
    view=memoryview(scratch.numpy()).cast('B')
    verified,raw=checked_read(fd,view[:8192],0,8192,loading=True)
    header_size=int.from_bytes(view[:8],'little')
    base=8+header_size
    if base>8192:raise ValueError(f'Unexpected header {path}')
    hdr=json.loads(bytes(view[8:base]))
    hdr.pop('__metadata__',None)
    handle=Handle()
    spans=[]
    end=base
    for key,info in sorted(hdr.items(),key=lambda pair:pair[1]['data_offsets'][0]):
        begin,stop=[base+x for x in info['data_offsets']]
        shape=tuple(info['shape'])
        dtype=TYPES[info['dtype']]
        if (begin!=end or stop>size or min(shape,default=1)<1 or
                stop-begin!=math.prod(shape)*dtype.itemsize):
            raise ValueError(f'Malformed tensor {path}:{key}')
        end=stop
        if key.endswith((GATE,DOWN)):
            j=int(key.endswith(DOWN))
            target=((4096,4096,256),(4096,512,1024))[j]
            if shape!=target or dtype!=torch.int8 or len(heads)!=16:
                raise ValueError(f'Unexpected expert layout {path}:{key}')
            handle.values[key]=torch.empty(shape,device='meta',dtype=dtype)
            row=(stop-begin)//4096
            for idx,h in heads:
                a=begin+h.index*256*row
                h.offsets[j]=a
                spans.append((a,a+h.gpu*row,'gpu',(idx,j),dtype,(h.gpu,*shape[1:])))
                spans.append((a+(256-h.ram)*row,a+256*row,'ram',(idx,j),dtype,(h.ram,*shape[1:])))
        else:
            spans.append((begin,stop,'tensor',key,dtype,shape))
    if end!=size:raise ValueError(f'Unexpected trailing bytes {path}')
    groups=[]
    for span in spans:
        a,b=span[:2]
        if not groups or a>groups[-1][-1][1]:
            groups.append([])
        groups[-1].append(span)
    planned=8192
    last=8192
    for group in groups:
        lo=0 if group[0][0]<8192 else group[0][0]//PAGE*PAGE
        hi=(group[-1][1]+PAGE-1)//PAGE*PAGE
        start=max(lo,last)
        if hi-lo>len(view) or (lo<last and lo!=0):
            raise RuntimeError('Unaligned cache interval')
        jobs=[]
        for off in range(start,hi,16*M):
            stop=min(hi,off+16*M)
            jobs.append(pipe.io.submit(checked_read,fd,view[off-lo:stop-lo],off,min(stop,size)-off,loading=True))
        for job in jobs:
            aligned,physical=job.result()
            verified+=aligned
            raw+=physical
        planned+=hi-start
        last=hi
        for a,b,tier,key,dtype,shape in group:
            value=scratch[a-lo:b-lo].view(dtype).view(shape)
            if tier=='tensor':
                if key.endswith('.comfy_quant'):
                    handle.values[key]=value.clone()
                else:
                    handle.values[key]=value.to(pipe.device,non_blocking=True)
                    if layer>=0:pipe.cache.vram_used+=b-a
            elif tier=='gpu':
                idx,j=key
                pipe.gpu[idx][j]=value.to(pipe.device,non_blocking=True)
                pipe.cache.vram_used+=b-a
            else:
                idx,j=key
                pipe.ready[idx][j].copy_(value)
                pipe.cache.ram_used+=b-a
        torch.cuda.current_stream(pipe.device).synchronize()
    audit(path,0,planned,raw,verified=verified)
    if any(not all(h.offsets) for _,h in heads):
        raise ValueError('Missing expert weight')
    return handle
