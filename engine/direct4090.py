"""Opt-in Linux NVMe pipeline for the 41-shard INT4 ConvRot checkpoint.

All arithmetic, routing, and token/batch boundaries stay in stream.py.
In each head: a GPU prefix, a disk middle, a pinned RAM suffix. The suffix
and the disk ring are filled directly. No file modifications or global drops.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import time
import threading

import torch
from .shard4090 import populate, fetch, audit
from .weights import _available_ram, _GIB
from . import timing4090 as trace

M = 1 << 20
PAGE = 4096
ROWS = (M, M // 2)
SHAPES = ((4096, 256), (512, 1024))
KEYS = ('W_gate_up.weight', 'W_down.weight')


@dataclass(frozen=True)
class Head:
    layer: int
    index: int
    fd: int
    offsets: tuple
    gpu: int
    ram: int
    bin_id: int
    cursor: int


def distribute(n, items, i):
    return (i+1)*n//items - i*n//items


def layout(count, ram_gib, gpu_batches):
    # 42 batches of 16 experts fit 1008 MiB. Spare space is for 4K alignment.
    i = 0
    for bin_id in range(ram_gib):
        n = distribute(count, ram_gib, bin_id)
        cursor = 0
        for j in range(n):
            nr = 16 * distribute(42, n, j)
            ng = 16 * distribute(gpu_batches, count, i)
            if nr + ng >= 256 or not nr:
                raise ValueError("Unsupported head partition")
            yield ng, nr, bin_id, cursor
            cursor += nr*sum(ROWS) + 4*PAGE
            if cursor > _GIB:
                raise ValueError("Pinned cache overflow")
            i += 1


def read_into(fd, dst, offset):
    t = time.perf_counter()
    if os.preadv(fd, [dst], offset) != len(dst):
        raise OSError("Short MAGI direct read")
    if trace.detail:
        trace.cpu['direct'].append((t, time.perf_counter()))


def pinned(size):
    if _available_ram() < 13*_GIB + size:
        raise MemoryError('Stopping MAGI pinned allocations to protect available memory')
    raw = torch.empty(size, device='cpu', dtype=torch.int8, pin_memory=True)
    if raw.data_ptr() % PAGE:
        raise RuntimeError('CUDA host allocator did not return page-aligned storage')
    return raw


class Pipeline:
    def __init__(self, files, cache, device, *, workers=8, depth=9, gpu_batches=None):
        self.device = device
        self.cache = cache
        self.stream = torch.cuda.Stream(device=device)
        self.readers=set()
        self.io = ThreadPoolExecutor(workers, thread_name_prefix='magi-direct',
                                     initializer=lambda:self.readers.add(threading.get_native_id()))
        self.upload = ThreadPoolExecutor(1, thread_name_prefix='magi-dma')
        self.fds, self.heads, self.host, self.ring = [], [], {}, []
        self.gpu, self.ready = {}, {}
        self.future, self.pending = deque(), deque()
        self.depth, self.pos, self.stop = depth, 0, 0
        self.events = [None]*depth
        self.current = None
        self.handles,self.paths,self.expected,self.actual = {},{},{},{}
        self.limit = cache.vram_remaining
        start=time.perf_counter()
        try:
            if gpu_batches is None:
                gpu_batches = (cache.vram_remaining - int(11.6*_GIB))//(24*M)
            if gpu_batches < 0 or depth < 2:
                raise ValueError('Invalid GPU budget or disk queue')
            count = 16*sum(2<=i<38 for i,_ in files)
            plan = iter(layout(count, cache.remaining//_GIB, gpu_batches))
            scratch = pinned(_GIB)
            for i, path in files:
                self._open(i,Path(path),plan,scratch)
            if cache.vram_used > self.limit:
                raise MemoryError('Static GPU cache exceeds budget')
            self.cache.vram_remaining=self.limit-self.cache.vram_used
            self.cache.remaining-=self.cache.ram_used
            self.cache.frozen=True
            del scratch
            room=max((256-h.ram-h.gpu)*sum(ROWS)+2*PAGE for h in self.heads)
            self.ring = [pinned(1<<(room-1).bit_length()) for _ in range(depth)]
            if trace.root:
                trace.emit('preload',seconds=time.perf_counter()-start,ram=cache.ram_used,gpu=cache.vram_used)
        except BaseException:
            self.clear()
            raise

    def _open(self,i,path,plan,scratch):
        fd=os.open(path,os.O_RDONLY|os.O_DIRECT)
        self.fds.append(fd)
        self.paths[i]=path
        heads=[]
        if 2<=i<38:
            self.expected[i]=0
            for h in range(16):
                head=Head(i,h,fd,[0,0],*next(plan))
                idx=len(self.heads)
                self.heads.append(head)
                if head.bin_id not in self.host:
                    self.host[head.bin_id]=pinned(_GIB)
                buf=self.host[head.bin_id]
                self.gpu[idx]=[None,None]
                self.ready[idx]=[]
                pos=head.cursor
                for row,shape in zip(ROWS,SHAPES):
                    nb=row*head.ram
                    self.ready[idx].append(buf[pos:pos+nb].view(head.ram,*shape))
                    pos+=nb
                heads.append((idx,head))
        self.handles[i]=populate(self,i,path,fd,heads,scratch)
        prev=0
        for lo,hi in sorted((a+head.gpu*r, a+(256-head.ram)*r)
                            for _,head in heads for a,r in zip(head.offsets,ROWS)):
            first=lo//PAGE*PAGE
            last=(hi+PAGE-1)//PAGE*PAGE
            if first<prev:
                raise ValueError('Duplicate direct sectors')
            self.expected[i]+=last-first
            prev=last

    def _read(self, head, buf, cursor, start, stop, jobs):
        parts = []
        for base,row,shape in zip(head.offsets, ROWS, SHAPES):
            offset = base + start*row
            pad = offset % PAGE
            nb = (stop-start)*row
            count = ((pad+nb+PAGE-1)//PAGE)*PAGE
            if cursor+count > buf.numel():
                raise ValueError('Direct read exceeds buffer')
            view = memoryview(buf[cursor:cursor+count].numpy()).cast('B')
            for j in range(0,count,16*M):
                jobs.append(self.io.submit(fetch,head.fd,view[j:j+16*M],offset-pad+j,min(count-j,16*M)))
            parts.append(buf[cursor+pad:cursor+pad+nb].view(stop-start,*shape))
            cursor += count
        return parts

    def _issue(self, pos):
        idx = pos % len(self.heads)
        slot = pos % self.depth
        head = self.heads[idx]
        if hasattr(self,"resident"):
            self.pending.append((idx,slot,self.resident[idx],[]))
            return
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        jobs=[]
        disk=self._read(head,self.ring[slot],0,head.gpu,256-head.ram,jobs)
        self.pending.append((idx,slot,disk,jobs))

    @torch.inference_mode()
    def _transfer(self,idx,slot,disk,jobs):
        head=self.heads[idx]
        self.actual[head.layer]+=sum(f.result() for f in jobs)
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            if trace.detail:
                a = torch.cuda.Event(enable_timing=True)
                a.record()
            db=[v.to(self.device,non_blocking=True) for v in disk]
            rb = [v.to(self.device,non_blocking=True) for v in self.ready[idx]]
            end = torch.cuda.Event(enable_timing=trace.detail)
            end.record()
            if trace.detail:
                trace.events.append(('H2D',a,end))
            return head, slot, (self.gpu[idx],db,rb), end

    def _fill(self):
        while self.pos < self.stop and len(self.future)+len(self.pending) < self.depth:
            self._issue(self.pos)
            self.pos += 1
        while self.pending and len(self.future)<2:
            self.future.append(self.upload.submit(self._transfer,*self.pending.popleft()))

    def begin(self, step, more):
        self.actual=dict.fromkeys(self.expected,0)
        self.stop = (step+1)*len(self.heads)
        self._fill()

    def finish(self,step):
        if self.future or self.pending or self.pos!=self.stop:
            raise RuntimeError('Unconsumed expert heads')
        for layer,expected in self.expected.items():
            audit(self.paths[layer],step,expected,self.actual[layer])

    def take(self, layer, h):
        t = time.perf_counter()
        head,slot,banks,event = self.future.popleft().result()
        if trace.detail:
            trace.cpu['wait_batch'].append((t,time.perf_counter()))
        if (layer,h) != (head.layer,head.index):
            raise RuntimeError('Unexpected MAGI head order')
        self.events[slot] = event
        consumer = torch.cuda.current_stream(self.device)
        consumer.wait_event(event)
        for bank in banks:
            for tensor in bank:
                tensor.record_stream(consumer)
        self._fill()
        return head,banks

    def clear(self):
        self.upload.shutdown(wait=True,cancel_futures=True)
        self.io.shutdown(wait=True,cancel_futures=True)
        self.stream.synchronize()
        for fd in self.fds:
            os.close(fd)
        self.fds.clear()
        self.pending.clear()
        self.future.clear()
        if hasattr(self,"resident"):
            self.resident.clear()
        self.handles.clear()
        self.ready.clear()
        self.gpu.clear()
        self.host.clear()
        self.ring.clear()


class Reader:
    def __init__(self, pipe, gate, down):
        self.pipe, self.gate, self.down = pipe,gate,down
        self.layer = pipe.current
        # stream.py retains 4096-row batches on the first four MoE layers.
        self.pool = pipe
        self.last = -1
        self.data = None
        if gate.fmt != 'convrot_w4a4' or down.fmt != gate.fmt:
            raise ValueError('Only INT4 ConvRot is supported by this pipeline')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not exc[0]:
            self._advance(15)
        self.data = None

    def _advance(self,h):
        while self.last < h:
            self.last += 1
            self.data = self.pipe.take(self.layer,self.last)

    def batches(self, spans):
        for lo,hi in spans:
            h,a = divmod(lo,256)
            self._advance(h)
            head,banks = self.data
            b = a+hi-lo
            if b <= head.gpu:
                bank,start = banks[0],0
            elif b <= 256-head.ram:
                bank,start = banks[1],head.gpu
            else:
                bank,start = banks[2],256-head.ram
            if a < start or b > 256:
                raise ValueError('Expert batch crosses a storage boundary')
            yield tuple([weight[a-start:b-start], matrix.parts[1][lo:hi]]
                        for weight,matrix in zip(bank,(self.gate,self.down)))


def group_tables(schedule, limit, device, chunks, prepare):
    """One H2D for all routing tables. Tiny per-batch transfers otherwise
    queue behind bulk DMA on the copy engine, stalling the compute stream.
    Keep exactly the original row subdivisions and tile sizes.
    """
    groups, tiles, spans = [], [], []
    for _,_,_,lengths,_,_ in schedule:
        for _,_,_,count,sizes in chunks(lengths,limit):
            for start in range(0,count,limit):
                g = prepare(sizes if sizes is not None else (min(count-start,limit),))
                groups.append(g)
                pos, offset = len(tiles), 0
                for i,n in enumerate(g.counts):
                    end = offset+n
                    tiles.extend((a,end,i) for a in range(offset,end,g.bm))
                    offset = end
                spans.append((pos,len(tiles)))
    table = torch.tensor(tiles,dtype=torch.int32,device='cpu',pin_memory=True).to(device,non_blocking=True)
    stream = torch.cuda.current_stream(device)
    for g,(start,stop) in zip(groups,spans):
        g.stream = stream
        g.table = table[start:stop]
    return iter(groups)
