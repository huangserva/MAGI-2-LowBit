"""Whole-device watchdog. Parent owns exactly one renderer. No CUDA context here."""
import ctypes as c
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

G = 1 << 30


class Memory(c.Structure):
    _fields_ = [('total', c.c_ulonglong), ('free', c.c_ulonglong), ('used', c.c_ulonglong)]


class Board:
    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f'{name} failed ({rc})')

    def __enter__(self):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise RuntimeError('dedicated GPU 0 required')
        self.lib = c.CDLL('libnvidia-ml.so.1')
        self.call('nvmlInit_v2')
        try:
            count = c.c_uint()
            self.call('nvmlDeviceGetCount_v2', c.byref(count))
            if count.value != 1:
                raise RuntimeError('single GPU host required')
            self.handle = c.c_void_p()
            self.call('nvmlDeviceGetHandleByIndex_v2', 0, c.byref(self.handle))
            return self
        except BaseException:
            self.call('nvmlShutdown')
            raise

    def __exit__(self, *exc):
        self.call('nvmlShutdown')

    def read(self):
        data = Memory()
        self.call('nvmlDeviceGetMemoryInfo', self.handle, c.byref(data))
        self.last_sample_ns = time.monotonic_ns()
        return data


RESERVE = 3 * G // 2
GAP = .250


def limit(target, total):
    if target not in (12, 24) or total <= RESERVE:
        raise RuntimeError('invalid board capacity')
    return min(total, target * 10**9) - RESERVE


def check(target, total, used, gap):
    if not 0 <= used <= total or not math.isfinite(gap) or gap < 0:
        raise RuntimeError('invalid board sample')
    if used > limit(target, total):
        raise MemoryError('整卡超过限额，剩余显存不足 1.5 GiB')
    return gap > GAP


def supervise(target, trace, command):
    # Never raise from a signal handler while Popen may have forked but not returned.
    stopping = threading.Event()
    def request_stop(signum, frame):
        stopping.set()
    main = threading.current_thread() is threading.main_thread()
    if main:
        old = signal.signal(signal.SIGTERM, request_stop)
    try:
        _supervise(target, trace, command, stopping)
    finally:
        if main:
            signal.signal(signal.SIGTERM, old)


def _supervise(target, trace, command, stopping):
    with Path(trace).open('x', buffering=1) as out, Board() as board:
        print('epoch_ns,used_bytes,total_bytes,gap_ms,mono_ns', file=out)
        previous = None
        peak = 0
        def sample():
            nonlocal previous, peak
            if stopping.is_set():
                raise SystemExit(128 + signal.SIGTERM)
            m = board.read()
            tick = time.monotonic()
            gap = 0 if previous is None else tick-previous
            previous = tick
            print(time.time_ns(), m.used, m.total, round(gap*1000, 4), round(tick*1e9), sep=',', file=out)
            peak = max(peak, m.used)
            if check(target, m.total, m.used, gap):
                print('NVML_GAP_MS', time.time_ns(), gap*1000, flush=True)
            if stopping.is_set():
                raise SystemExit(128 + signal.SIGTERM)
        sample()
        proc = subprocess.Popen(command)
        try:
            while proc.poll() is None:
                sample()
                time.sleep(.02)
            sample()
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            print('LOW77 board peak bytes', peak, flush=True)
