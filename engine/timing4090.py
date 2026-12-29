"""Optional, single-sampler diagnostics for the local benchmark."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import functools, hashlib, json, os, time
from pathlib import Path
import torch

clock = time.perf_counter
root = os.environ.get("MAGI_TRACE")
check = os.environ.get("MAGI_HASH") == "1"
detail = os.environ.get("MAGI_DETAIL") == "1"
cpu, events = defaultdict(list), []
pool = buf = jobs = None


def emit(name, **fields):
    with (Path(root) / 'trace.jsonl').open('a') as f:
        print(json.dumps(dict(tag=name, epoch=time.time(), **fields)), file=f)


def timed(name, fn):
    @functools.wraps(fn)
    def wrap(*args, **kw):
        t = clock()
        result = fn(*args, **kw)
        cpu[name].append((t, clock()))
        return result
    return wrap


def gpu(name, fn):
    @functools.wraps(fn)
    def wrap(*args, **kw):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        value = fn(*args, **kw)
        b.record()
        events.append((name, a, b))
        return value
    return wrap


def union(items):
    total = last = 0
    for a, b in sorted(items):
        total += max(0, b - max(last, a))
        last = max(last, b)
    return round(total, 6)


def disk():
    s = Path('/sys/block/nvme0n1/stat').read_text().split()
    return int(s[9])/1000, int(s[2])*512/1e9


def start(i):
    global first, number
    number = i+1
    first = disk()
    cpu.clear()
    events.clear()


def finish(seconds, nbytes):
    flush()
    now = disk()
    g = defaultdict(float)
    for key, a, b in events:
        g[key] += a.elapsed_time(b)/1000
    emit('step', step=number, seconds=seconds, gb=nbytes/1e9,
         busy=now[0]-first[0], nvme=now[1]-first[1],
         spans={k:union(v) for k,v in cpu.items()}, gpu=dict(g))
    events.clear()


def flush():
    global jobs
    if jobs:
        i, pending = jobs
        emit('digest', step=number, layer=i, sha256=[j.result().hexdigest() for j in pending])
        jobs = None


def layer(fn):
    @functools.wraps(fn)
    def wrapped(path, i, *args, **kw):
        global pool, buf, jobs
        t = clock()
        result = fn(path, i, *args, **kw)
        end = clock()
        if check:
            flush()
            if pool is None:
                pool = ThreadPoolExecutor(8)
            if buf is None or buf.shape != result.shape:
                buf = torch.empty_like(result, device="cpu", pin_memory=True)
            buf.copy_(result)
            raw = memoryview(buf.view(torch.uint8).numpy()).cast('B')
            jobs = i, [pool.submit(hashlib.sha256, raw[a:a+2**26]) for a in range(0,len(raw),2**26)]
            cpu['verify'].append((end, clock()))
        emit('layer', step=number, layer=i, seconds=end-t, verify=clock()-end)
        return result
    return wrapped


def install(mod):
    from . import weights as w
    mod.run_layer = layer(mod.run_layer)
    if not detail:
        return
    w._pread_exact = timed('pread', w._pread_exact)
    if w._LIBC_MEMCPY:
        w._LIBC_MEMCPY = timed('memcpy', w._LIBC_MEMCPY)
    w.ShardWarmer._read_worker = timed('warm', w.ShardWarmer._read_worker)
    w.PinnedStaging.stage_to = timed('stage', w.PinnedStaging.stage_to)
    mod._load = timed('load', mod._load)
    for m, name in [(mod,'rotate'), (mod,'unpack'), (w,'unpack'), (mod,'grouped_mm'),
                    (torch,'mm'), (mod.F,'linear')]:
        setattr(m, name, gpu(name, getattr(m,name)))
