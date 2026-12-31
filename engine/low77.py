"""Experimental placement for the pinned 77+ release. No changes to expert math."""
import hashlib
import json
import math
import threading
import time
import os
from pathlib import Path

import torch
from . import loader4090 as ld, lowbit4090 as lb, ssd_down as sd

G = 1 << 30
SLOT = 2 * G
DISK_CAP = 40 * G
CODES = ('.weight_q1', '.weight_q15', '.weight_q2')


def require_ram(available, host):
    if not math.isfinite(available) or available < host / G + 15:
        raise MemoryError(f"need {host/G+15:g} GiB available before load, have {available:.3f}")


def dense_layout(specs):
    offsets, maximum = {}, 0
    for group in specs[1:]:
        offset = 0
        for key, shape, dtype, _, size, tier in group:
            if dtype != torch.int8:
                continue
            if (tier != "host" or not key.endswith(".weight") or ".moe_mlp.W_" in key
                    or key in offsets or size != math.prod(shape) or offset % 256):
                raise ValueError("bad trunk tensor " + key)
            offsets[key] = offset
            offset += size
        if not 0 < offset <= 594 << 20:
            raise ValueError("trunk slot overflow or missing layer")
        maximum = max(maximum, offset)
    return offsets, maximum


class Slot:
    """One shared buffer. Trunk copies and uses are ordered on one compute stream."""
    def __init__(self, offsets, size, device):
        self.offsets = offsets
        self.buf = torch.empty(size, device=device, dtype=torch.int8)
        self.owner = None
        self.stream = None

    def enter(self, shard):
        if self.owner is not None:
            raise RuntimeError("trunk slot busy")
        if self.buf.is_cuda:
            current = torch.cuda.current_stream(self.buf.device)
            if self.stream is not None and self.stream != current:
                raise RuntimeError("trunk compute stream changed")
            self.stream = current
        views = {}
        for key, x in shard.values.items():
            if key not in self.offsets:
                continue
            if x.dtype != torch.int8 or not x.is_cpu or (self.buf.is_cuda and not x.is_pinned()):
                raise ValueError("trunk source must be pinned INT8")
            target = self.buf.narrow(0, self.offsets[key], x.numel()).view_as(x)
            views[key] = target.copy_(x, non_blocking=True)
        self.owner = shard
        return views


class LayerShard(lb.Shard):
    slot = None

    def __enter__(self):
        if self.slot is not None:
            self.views = self.slot.enter(self)
        return self

    def get_tensor(self, key):
        if self.slot is not None and key in self.slot.offsets:
            if self.slot.owner is not self:
                raise RuntimeError("trunk outside active layer")
            return self.views[key]
        return super().get_tensor(key)

    def __exit__(self, *exc):
        if self.slot is not None:
            self.views.clear()
            self.slot.owner = None
        return False


def arrange(specs, target, disk=False):
    if specs.variant != '77+' or target not in (12, 24) or len(specs) != 41:
        raise ValueError('Only 77+ with 12 or 24 GB is supported')
    codes = {}
    fixed = 0
    for i, group in enumerate(specs, -1):
        for row in group:
            key, _, dtype, _, size, tier = row
            if '.moe_mlp.W_' in key and key.endswith(CODES):
                if dtype != torch.uint8 or tier not in ('gpu', 'host'):
                    raise ValueError(key)
                row[-1] = 'host'
                codes.setdefault(i, []).append(row)
            elif i >= 0 and dtype == torch.int8 and target == 12:
                row[-1] = 'host'
            elif tier == 'gpu':
                fixed += size
            elif tier != 'meta':
                raise ValueError(key)
    if set(codes) != set(range(2, 38)) or any(len(group) != 6 for group in codes.values()):
        raise ValueError('missing expert codes')
    offsets, size = dense_layout(specs) if target == 12 else ({}, 0)
    if target == 24:
        for group in codes.values():
            for row in group:
                if fixed + row[4] <= 14*G:
                    row[-1] = 'gpu'
                    fixed += row[4]
    if (fixed + size) / G + 4.5 + 1.25 + 1.5 > target * 1e9 / G:
        raise MemoryError('Insufficient board headroom')
    stages = {}
    if disk:
        # Spread evictions across the step to give the reader time to prefetch.
        candidates = [i for i, group in codes.items() if all(r[-1] == 'host' for r in group)]
        for count in range(1, len(candidates)+1):
            for i in candidates:
                for row in codes[i]:
                    row[-1] = 'host'
            stages.clear()
            for j in range(count):
                i = candidates[(2*j+1)*len(candidates)//(2*count)]
                pos = 0
                for row in codes[i]:
                    row[-1] = 'disk77'
                    stages[row[0]] = (j % sd.SLOTS, pos)
                    pos += row[4]
                if pos > SLOT:
                    raise ValueError('expert slot overflow')
            if sum(ld.slabs(specs)[0]) + SLOT*sd.SLOTS <= DISK_CAP:
                break
        else:
            raise MemoryError('not enough host capacity even with disk')
    specs.stages = stages
    specs.offsets, specs.slot_size = offsets, size
    specs.disk_bytes = sum(r[4] for g in specs for r in g if r[-1] == 'disk77')
    specs.transfer = specs.disk_bytes + sum(r[4] for g in specs for r in g if r[-1] == 'host')
    host = sum(ld.slabs(specs)[0]) + (SLOT*sd.SLOTS if disk else 0)
    return specs, fixed + size, host


CHUNK = 16 << 20
PAGE = 4096
_LOCAL = threading.local()


def scratch():
    # These pages never pass through cudaHostRegister. Each reader owns its buffer.
    if not hasattr(_LOCAL, "buffer"):
        _LOCAL.buffer = bytearray(CHUNK + PAGE)
    return memoryview(_LOCAL.buffer)


def device_for(path):
    dev = os.stat(path).st_dev
    node = (Path('/sys/dev/block') / f'{os.major(dev)}:{os.minor(dev)}').resolve(strict=True)
    if (node/'partition').exists():
        node = node.parent
    if (node/'queue/rotational').read_text().strip() != '0':
        raise OSError(f'读盘档要求可确认的非机械盘，当前设备 {node.name}')
    return node


def probe_disk(paths):
    if not paths:
        raise ValueError("没有可轮换的分片")
    devices = {}
    for path in paths:
        real = path.resolve(strict=True)
        devices.setdefault(device_for(real), real)
        sd.check_direct(real)
    for device, path in devices.items():
        # Two uncached reads of a bounded prefix, checking alignment, copy and digest.
        n = 2 * CHUNK
        if path.stat().st_size < n:
            raise ValueError('分片不足以预检直读吞吐')
        dest = memoryview(bytearray(n))
        stamp = sd.identity(path.stat())
        with path.open('rb', buffering=0) as f:
            ld.exact(f, dest, hashlib.sha256())
            os.posix_fadvise(f.fileno(), 0, n, os.POSIX_FADV_DONTNEED)
        rec = sd.Range(path, 0, stamp, hashlib.sha256(dest).digest())
        rates = []
        for _ in range(2):
            got, seconds = sd.direct(rec, dest, scratch(), expected=n)
            if got != n or seconds <= 0:
                raise OSError('分片直接读取异常')
            rates.append(n / seconds / G)
        print('LOW77 disk probe', device.name, 'O_DIRECT+copy+SHA GiB/s', rates, flush=True)
        if min(rates) < 1.0:
            raise OSError('读盘档试验门槛未达 1 GiB/s，拒绝启动')


def read_layer(records, slot, unused):
    physical = 0
    elapsed = 0.
    path = records[0][2].path
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
    try:
        end = 0
        for offset, n, record in records:
            if record.path != path or offset != end or n <= 0 or offset + n > len(slot):
                raise ValueError('invalid disk span')
            got, seconds = sd.direct(record, slot[offset:offset+n], scratch(), expected=n, fd=fd)
            physical += got
            elapsed += seconds
            end += n
    finally:
        os.close(fd)
    return physical, elapsed


class Stages:
    def __init__(self, specs):
        self.layout = specs.stages
        self.pool = []
        self.records = {}
        self.seen = set()
        self.slots = {}
        for _ in range(sd.SLOTS):
            ld.protect(SLOT)
            self.pool.append(torch.empty(SLOT, dtype=torch.uint8, pin_memory=True))

    def load(self, layer, key, shape, path, f, check):
        index, start = self.layout[key]
        n = math.prod(shape)
        expected = self.slots.setdefault(layer, len(self.slots) % sd.SLOTS)
        if key in self.seen or index != expected:
            raise ValueError('duplicate tensor or unexpected prefetch slot')
        self.seen.add(key)
        tensor = self.pool[index].narrow(0, start, n).view(shape)
        data = memoryview(tensor.reshape(-1).numpy())
        pos = f.tell()
        digest = hashlib.sha256()
        for j in range(0, n, CHUNK):
            ld.protect(CHUNK)
            piece = data[j:j+CHUNK]
            ld.exact(f, piece, check.digest)
            digest.update(piece)
            os.posix_fadvise(f.fileno(), pos+j, len(piece), os.POSIX_FADV_DONTNEED)
        rec = sd.Range(path.resolve(strict=True), pos, check.identity, digest.digest())
        self.records.setdefault(layer, []).append((start, n, rec))
        return tensor

    def attach(self, pipe, profile):
        if (self.seen != self.layout.keys() or list(self.records) != sorted(self.records)
                or any(len(group) != 6 for group in self.records.values())):
            raise RuntimeError('missing or unordered disk ranges')
        pool = [memoryview(x.numpy()) for x in self.pool]
        # Two independent queues. Reuse only after the prior H2D has finished.
        pipe.rolling = sd.Rolling(self.records, pool, None, pipe.stream.synchronize,
                                  read=read_layer, workers=sd.SLOTS, on_step=profile.step)


def fraction(target, gpu, free, total, reserved, board_used=0):
    outside = max(1.25*G, max(total-free, board_used)-reserved)
    ceiling = int(min(target*10**9, total) - outside - 1.5*G)
    if ceiling < gpu + 4.5*G or ceiling < reserved:
        raise MemoryError('Insufficient CUDA workspace, including external allocations')
    return ceiling / total


class Profile:
    def __init__(self, target, disk, available):
        self.target, self.disk, self.available = target, disk, available
        self.signature = None
        self.probes = None
        self.ceiling = 1.
        self.board = self.output = None
        self.phase = 'initialize'
        self.index = 0

    def start(self, output):
        self.output = output
        if self.disk:
            plan = dict(banks=len(self.probes), payload=self.payload, target=self.target)
            (output/'disk-plan.json').write_text(json.dumps(plan))

    def event(self, **fields):
        if self.output:
            # Record existing child NVML observations, without introducing a new query.
            if 'board' in fields and self.board is not None:
                fields['board_ns'] = self.board.last_sample_ns
            row = dict(ns=time.time_ns(), mono_ns=time.monotonic_ns(),
                       phase=self.phase, clip=self.index, **fields)
            with (self.output/'stages.jsonl').open('a') as log:
                print(json.dumps(row, allow_nan=False), file=log)

    def mark(self, phase, index=0):
        self.phase, self.index = phase, index
        self.event(ram=self.available())

    def step(self, stats):
        if stats['banks'] != len(self.probes) or stats['direct_bytes'] < self.payload:
            raise OSError('轮换层数或字节数不符')
        self.event(SSD_STEP=stats)

    def preflight(self):
        if self.disk and not getattr(self, '_tested', False):
            probe_disk(self.probes)
            self._tested = True

    def board_used(self):
        if self.board is None:
            return 0
        from board77 import check
        m = self.board.read()
        check(self.target, m.total, m.used, 0)
        return m.used

    def plan(self, files, gpu_cap, host_cap, *, checks, rolling):
        if rolling:
            raise ValueError('Only 65 frames at 12.5 fps')
        specs, _, _ = ld.plan(files, gpu_cap, host_cap, checks=checks)
        specs, gpu, host = arrange(specs, self.target, self.disk)
        signature = (gpu, host, specs.disk_bytes, tuple((p, checks[p].identity,
                     checks[p].expected, checks[p].digest.digest()) for p in files))
        if self.signature is not None and self.signature != signature:
            raise ValueError('shards changed since preflight')
        self.signature, self.gpu, self.host = signature, gpu, host
        self.minimum = host/G + 15
        self.payload = specs.disk_bytes
        self.disk_gib = specs.disk_bytes/G
        if self.probes is None:
            self.probes = [p for p,group in zip(files,specs) if any(r[-1] == 'disk77' for r in group)]
        if host > host_cap * G:
            raise MemoryError('pinned pool too large')
        print('LOW77', self.target, 'GB', 'disk' if self.disk else 'RAM',
              'fixed_GiB', (gpu-specs.slot_size)/G, 'slot_GiB', specs.slot_size/G,
              'H2D_GiB', specs.transfer/G, 'disk_GiB', self.disk_gib, 'pinned_GiB', host/G,
              'available_GiB', self.minimum, flush=True)
        return specs, gpu, host

    def limit(self, device):
        require_ram(self.available(), self.host)
        ld.protect(self.host + CHUNK * (4 if self.disk else 1))
        self.preflight()
        free, total = torch.cuda.mem_get_info(device)
        self.ceiling = min(self.ceiling, fraction(self.target, self.gpu, free, total,
                                                torch.cuda.memory_reserved(device), self.board_used()))
        torch.cuda.set_per_process_memory_fraction(self.ceiling, device)
        print('LOW77 allocator GiB', self.ceiling*total/G, flush=True)

    def margin(self, device):
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        reserve = torch.cuda.memory_reserved(device)
        peak = torch.cuda.max_memory_reserved(device)
        used = self.board_used()
        outside = max(total-free, used) - reserve
        allocated = torch.cuda.max_memory_allocated(device)
        self.event(allocated_peak=allocated, reserved_peak=peak, reserved=reserve,
                   board=used, outside=outside)
        print('LOW77 peak reserved GiB', peak/G, 'outside GiB', outside/G, flush=True)
        # The historical peak and current external usage need not be simultaneous.
        # Enforce the actual board threshold, never abort on their synthetic sum.
        if peak + outside + 1.5*G > min(total, self.target*10**9):
            print('LOW77 预留峰值加当前框架外占用逼近限额，详见整卡记录', flush=True)
