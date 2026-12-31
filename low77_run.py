"""Opt-in 77+ runner. Use run.py for the unmodified default placement."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from board77 import Board, supervise


def options():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--vram-gb', required=True, type=int, choices=(12,24))
    p.add_argument('--disk', action='store_true', help='explicit slow fallback, 40 GiB pinned')
    p.add_argument('--plan', action='store_true', help='CPU: check mixed layout, no full weight loading')
    p.add_argument('--jobs', type=Path, default=ROOT/'low77_refs/jobs.json')
    p.add_argument('--aux', type=Path)
    p.add_argument('--dmd2', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--sage', type=Path, help='optional local SageAttention import directory')
    args = p.parse_args()
    if not args.plan and not all((args.aux, args.dmd2, args.output)):
        p.error('rendering needs --aux --dmd2 --output')
    return args


def pin_config():
    # Configure before importing torch. Preserve unrelated options (including nested lists).
    raw = os.getenv('PYTORCH_ALLOC_CONF') or os.getenv('PYTORCH_CUDA_ALLOC_CONF', '')
    fields = dict(expandable_segments='True', pinned_use_cuda_host_register='True',
                  pinned_num_register_threads='8')
    import re
    keep = [item for item in re.split(r',(?![^\[]*\])', raw) if item.strip()
            and item.partition(':')[0].strip() not in fields]
    value = ','.join(keep + [k+':'+v for k,v in fields.items()])
    os.environ.update(PYTORCH_CUDA_ALLOC_CONF=value, PYTORCH_ALLOC_CONF=value)
    return value


def worker(board=None):
    args = options()
    os.environ.update(MAGI_FAST='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if args.sage:
        sys.path.insert(0, str(args.sage))
    import run
    from backend import low77, weights
    import torch
    profile = low77.Profile(args.vram_gb, args.disk, run.available)
    profile.board = board
    if args.plan:
        files = weights.inspect_checkpoint(args.model)
        profile.plan(files, 40, 87, checks={}, rolling=False)
        profile.preflight()
        if torch.cuda.is_initialized():
            raise RuntimeError('unexpected CUDA initialization')
        return
    import extended
    from backend import hm_attention, dmd2
    from sageattention.core import SM89_ENABLED
    if not SM89_ENABLED:
        raise RuntimeError('SageAttention sm_89 required for this comparison')
    args.steps, args.frames, args.fps, args.engine = 8, 65, 12.5, 'fast'
    args.chain = args.force_same_seed = False
    args.inbox = args.idle_seconds = args.first_frame = None
    run.clips.configure(args)
    original = run.movie
    index = 0
    def capture(rgb, wave, **kw):
        nonlocal index
        result = original(rgb, wave, **kw)
        if index:
            sha = lambda x: hashlib.sha256(x).hexdigest()
            job = profile.jobs[index-1]
            record = dict(prompt=job.prompt, seed=profile.effective, steps=job.steps, adapter=dmd2.SHA256,
                          video_shape=rgb.shape, audio_shape=wave.shape, rgb=sha(rgb),
                          pcm=sha(wave), per_frame=[sha(x) for x in rgb], mp4=sha(result),
                          sage=hm_attention._state.get('sage') is not None,
                          limit=args.vram_gb, disk=args.disk)
            with (args.output/f'hash-{index}.json').open('x') as out:
                json.dump(record, out, ensure_ascii=False)
        index += 1
        return result
    run.movie = capture
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    with torch.inference_mode():
        extended.render(args,ROOT,run.available,run.monitor,run.decoders,run.finish,profile=profile)
    if index != 1+len(profile.jobs):
        raise RuntimeError('incomplete batch')


def render():
    with Board() as board:
        worker(board)


def main():
    args = options()
    if args.plan:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        worker()
    else:
        print('LOW77 allocator', pin_config(), flush=True)
        # Spawn under NVML observation before importing torch or touching the device.
        script = f'import sys; sys.path.insert(0,{str(ROOT)!r}); import low77_run; low77_run.render()'
        supervise(args.vram_gb, str(args.output)+'.board.csv',
                  [sys.executable,'-IBu','-c',script,*sys.argv[1:]])
        (args.output/'board-complete').touch(exist_ok=False)


if __name__ == '__main__':
    import subprocess
    try:
        main()
    except (OSError, ValueError, MemoryError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'77+ 低显存任务失败，请检查前面的预检或渲染记录。{exc}') from exc
