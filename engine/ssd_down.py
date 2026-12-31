"""MAGI-2 Q2 长片，用两个锁页槽预取 16 个 down 投影。基于本项目 C2 轮换实现。"""
import hashlib, os, time, ctypes, mmap
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from .lowbit4090 import Resident

G = 1 << 30
LAYERS = (8, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37)
SLOTS = 2


def check_direct(path):
    """Probe the actual filesystem before allocating any weights."""
    if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
        raise OSError("189 帧和 25 fps 要求 Linux 本地固态盘支持 O_DIRECT 和 preadv")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
        try:
            with mmap.mmap(-1, 4096) as buf:
                if os.preadv(fd, [buf], 0) != len(buf):
                    raise OSError("short read")
        finally:
            os.close(fd)
    except OSError as error:
        raise OSError(f"模型分片无法直接读取，请将模型放在支持 O_DIRECT 的本地固态盘上：{path} ({error})") from error


def place(specs):
    for i in LAYERS:
        key = f"block.layers.{i}.mlp.moe_mlp.W_down.weight"
        down = next((item for item in specs[i+1] if item[0] == key), None)
        if down is None or down[1] != (4096,512,512) or down[4:] != [G, "host"]:
            raise ValueError(f"轮换布局与 2bit 权重不符：{key}")
        down[-1] = "ssd"


def identity(st):
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)

@dataclass(frozen=True)
class Range:
    path: Path
    offset: int
    stamp: tuple
    sha: bytes

def direct(record,slot,scratch,*,expected=None,fd=None):
    """Read only aligned extents. Reuse loader scratch and hash the actual unpadded bank."""
    start=time.monotonic()
    addr=ctypes.addressof(ctypes.c_char.from_buffer(scratch))
    buf=scratch[(-addr)%4096:]
    size=(len(buf)//4096)*4096
    if expected is None:expected=G
    if size<8192 or len(slot)!=expected or expected<=0:
        raise ValueError('invalid stage geometry')
    digest=hashlib.sha256()
    used=physical=0
    own_fd=fd is None
    if own_fd:fd=os.open(record.path,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
    try:
        if identity(os.fstat(fd))!=record.stamp:
            raise OSError('shard changed before prefetch')
        while used<len(slot):
            pos=record.offset+used
            skip=pos%4096
            take=min(len(slot)-used,size-skip)
            n=(skip+take+4095)//4096*4096
            got=os.preadv(fd,[buf[:n]],pos-skip)
            if got<skip+take:
                raise EOFError(f'short read: {record.path} at {pos}')
            dest=slot[used:used+take]
            dest[:]=buf[skip:skip+take]
            digest.update(dest)
            used+=take
            physical+=got
        if identity(os.fstat(fd))!=record.stamp or identity(os.stat(record.path))!=record.stamp:
            raise OSError('shard changed during prefetch')
        if digest.digest()!=record.sha:
            raise OSError(f'wrong down projection digest {record.path}')
    finally:
        if own_fd:os.close(fd)
    return physical,time.monotonic()-start

class Rolling:
    def __init__(self,records,pool,scratch,sync,*,read=None,workers=1,on_step=None):
        self.on_step=on_step
        self.read_fn=read
        self.rows=sorted(records.items())
        self.sync=sync
        if len(pool) != SLOTS or len({id(v.obj) for v in pool}) != len(pool):
            raise ValueError("预取槽必须独立")
        self.pool=pool
        self.scratch=scratch
        self.executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='q2-down')
        self.futures={}
        self.active=None
        self.runs=0
        self.running=False

    def _start(self,j):
        if j<len(self.rows):
            i,rec=self.rows[j]
            self.futures[i]=self.executor.submit(self.read_fn or direct,rec,self.pool[j%len(self.pool)],self.scratch)

    def begin(self):
        if self.running or self.futures:
            raise RuntimeError('unfinished SSD step')
        self.running=True
        self.sync_wait=self.wait=self.read=0.
        self.bytes=self.next=0
        for j in range(len(self.pool)):
            self._start(j)

    def enter(self,i):
        if not self.running:
            raise RuntimeError('SSD step not initialized')
        if self.active is not None:
            # All H2D reads from the old pinned bank were queued on Resident.stream.
            # No producer may reuse its storage before the last copy completes.
            t=time.monotonic()
            self.sync()
            self.sync_wait+=time.monotonic()-t
            self._start(self.active+len(self.pool))
            self.active=None
        if self.next>=len(self.rows) or i<self.rows[self.next][0]:
            return
        if i!=self.rows[self.next][0]:
            raise RuntimeError('unexpected layer order')
        t=time.monotonic()
        n,elapsed=self.futures.pop(i).result()
        self.wait+=time.monotonic()-t
        self.read+=elapsed
        self.bytes+=n
        self.active=self.next
        self.next+=1

    def finish(self,complete):
        if not self.running:
            return
        try:
            for f in self.futures.values():
                f.result()
            if complete:
                if self.next!=len(self.rows):
                    raise RuntimeError('missing SSD projection')
                self.runs+=1
                stats=dict(step=self.runs,banks=self.next,direct_bytes=self.bytes,
                           read_and_sha_s=round(self.read,4),wait_s=round(self.wait,6),sync_s=round(self.sync_wait,6))
                print('SSD_STEP',stats,flush=True)
                if self.on_step is not None:
                    self.on_step(stats)
        finally:
            # Do not let a second producer write into a restarted step after a read error.
            if self.futures:
                from concurrent.futures import wait
                wait(self.futures.values())
            self.active=None
            self.running=False
            self.futures.clear()

    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)

class Pipe(Resident):
    rolling=None
    @property
    def current(self):
        return self._current

    @current.setter
    def current(self,i):
        if self.rolling is not None and i is not None:
            self.rolling.enter(i)
        self._current=i

    def begin(self,*args):
        if self.rolling.running:
            # Sage 重试前排空复制和后台任务，不把失败步计作完成。
            self.finish()
        super().begin(*args)
        self.rolling.begin()

    def finish(self,step=None):
        super().finish(step)
        if self.rolling is not None:
            self.rolling.finish(step is not None)
