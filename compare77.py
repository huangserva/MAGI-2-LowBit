"""Compare raw RGB and PCM captured before muxing, plus full-board telemetry."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import board77

REF = ROOT/'low77_refs'


def compare(expected, got):
    for key in ('steps','seed','prompt','adapter','video_shape','audio_shape','sage'):
        if got[key] != expected[key]:
            raise ValueError('different inputs or runtime: '+key)
    frame_hashes = expected['per_frame']
    if len(got['per_frame']) != 65 or len(frame_hashes) != 65:
        raise ValueError('missing frames')
    bad = [i for i,(a,b) in enumerate(zip(frame_hashes,got['per_frame'])) if a != b]
    audio = expected['pcm'] == got['pcm']
    if bad or not audio or expected['rgb'] != got['rgb']:
        raise ValueError(f'different RGB frames (1-based) {[i+1 for i in bad]}, PCM equal={audio}')


def stages(path, order):
    log = path/'stages.jsonl'
    if log.exists():
        events = [json.loads(line) for line in log.read_text().splitlines()]
    else:
        # The recorded 4090 pilot predates stages.jsonl. It logged prompt names.
        events = [json.loads(line[8:]) for line in (path.parent/'batch.log').read_text().splitlines()
                  if line.startswith('STAGE12 ')]
        for e in events:
            name, _, suffix = e['phase'].partition('-')
            if name in order:
                e.update(phase='decode' if suffix else 'clip', clip=order.index(name)+1)
    if events and 'mono_ns' in events[0]:
        for e in events:
            e['ns'] = e['mono_ns']
    if not events or any(a['ns'] > b['ns'] for a,b in zip(events,events[1:])):
        raise ValueError('missing or unordered stage events')
    timeline = []
    for e in events:
        state = e['phase'], e.get('clip',0)
        if not timeline or timeline[-1][1:] != state:
            timeline.append((e['ns'],*state))
    expected = [('load',0), ('warmup',0), ('clip',1), ('decode',1), ('clip',2), ('decode',2), ('exit',0)]
    phases = [(phase,i) for _,phase,i in timeline]
    if phases and phases[0] == ('initialize',0):
        phases.pop(0)
    # The pilot used a distinct warmup decoder marker.
    if phases[4:5] == [('warmup-decode',0)]:
        phases.pop(4)
    if phases != [('text',0),('decoders',0)] + expected:
        raise ValueError('incomplete phase coverage')
    return timeline, events


def exit_boundary(previous, tick, timeline, events):
    # Post-sync independent child sample must cover the last <=20 ms before exit.
    # Keep the full parent gap in the report. Never forgive a longer overlap.
    end, phase, _ = timeline[-1]
    if phase != 'exit' or not previous < end <= tick or end-previous > 20_000_000:
        return False
    for event in reversed(events):
        if event['phase'] == 'decode' and event.get('clip') == 2:
            return (event.get('board',0) > 0 and
                    0 < event.get('board_ns',-1) <= event['ns'] <= end and
                    end-event['board_ns'] <= 20_000_000)
    return False


def telemetry(path, target, timeline, events=()):
    peak = max_gap = count = previous = total = 0
    gaps = set()
    mono = bool(events and 'mono_ns' in events[0])
    with Path(str(path)+'.board.csv').open() as f:
        for row in csv.DictReader(f):
            if mono != ('mono_ns' in row):
                raise ValueError('inconsistent telemetry clocks')
            tick, used = int(row['mono_ns' if mono else 'epoch_ns']), int(row['used_bytes'])
            capacity, gap = int(row['total_bytes']), float(row['gap_ms'])
            board77.check(target,capacity,used,gap/1000)
            if not count:
                if tick > timeline[0][0] or gap:
                    raise ValueError('missing start of trace')
                total = capacity
            elif tick <= previous or capacity != total:
                raise ValueError('inconsistent NVML trace')
            else:
                # Keep the monotonic measurement unless the wall clock exposes missing rows.
                elapsed = (tick-previous)/1e6
                if elapsed > gap + 2:
                    gap = elapsed
            if gap > 250:
                affected = [(name,i) for j,(t,name,i) in enumerate(timeline)
                            if t <= tick and (j+1 == len(timeline) or timeline[j+1][0] > previous)]
                if mono and affected == [('decode',2),('exit',0)] and exit_boundary(previous,tick,timeline,events):
                    print('EXIT_BOUNDARY covered by final child NVML sample')
                    affected = [('exit',0)]
                print('NVML_GAP_MS',round(gap,3), 'at',tick, affected or [('initialize',0)])
                gaps.update(i for _,i in affected if i)
            peak, max_gap, count = max(peak,used), max(max_gap,gap), count+1
            previous = tick
    if count < 2 or previous < timeline[-1][0] or not (path/'board-complete').is_file():
        raise ValueError('missing or incomplete supervision')
    for event in events:
        if 'board' in event:
            board77.check(target,total,event['board'],0)
            peak = max(peak,event['board'])
    print('board bytes',peak,'max gap ms',round(max_gap,3),'samples',count,
          'formal limit bytes',board77.limit(target,total))
    return gaps


def check_disk(path, target, events):
    banks, payload = {12:(20,36144021504),24:(13,23586275328)}[target]
    plan = json.loads((path/'disk-plan.json').read_text())
    if plan != dict(target=target,banks=banks,payload=payload):
        raise ValueError('unexpected 77+ disk plan')
    steps = [e for e in events if 'SSD_STEP' in e]
    expected = [('warmup',0)] + [('clip',1)]*8 + [('clip',2)]*8
    if [(e['phase'],e['clip']) for e in steps] != expected:
        raise ValueError('missing, extra or misplaced SSD_STEP')
    for j,e in enumerate(steps,1):
        s = e['SSD_STEP']
        if (s['step'] != j or s['banks'] != banks
                or not payload <= s['direct_bytes'] <= payload + banks*6*8192
                or any(not 0 <= s[k] < float('inf') for k in ('read_and_sha_s','wait_s','sync_s'))):
            raise ValueError(f'invalid SSD_STEP {j}')
    print('SSD_STEP verified',len(steps),'payload per step',payload)


def verify(path, target, disk):
    if not (path/'board-complete').is_file():
        raise ValueError('incomplete batch or supervision')
    seeds = [json.loads(x) for x in (path/'seed-audit.jsonl').read_text().splitlines()]
    if len(seeds) != 2:
        raise ValueError('expected exactly two clips')
    refs = {k:json.loads((REF/(k+'-public77.json')).read_bytes()) for k in ('face','nightmarket')}
    order = []
    for i,audit in enumerate(seeds,1):
        got = json.loads((path/f'hash-{i}.json').read_bytes())
        key = next((k for k,r in refs.items() if r['prompt']==got['prompt']),None)
        if key is None or key in order:
            raise ValueError('unknown or duplicate prompt')
        order.append(key)
        expected = refs[key]
        movie = path/f'q2-{i:02d}-42-s8.mp4'
        if (got['limit'] != target or got['disk'] is not disk or audit['effective'] != expected['seed']
                or audit['requested'] != expected['seed'] or audit['clip'] != i or audit['output'] != movie.name):
            raise ValueError('different run profile, seed or audit')
        compare(expected,got)
        if hashlib.sha256(movie.read_bytes()).hexdigest() != got['mp4']:
            raise ValueError('wrong MP4')
        io = json.loads(movie.with_suffix('.json').read_bytes())
        if (io['shard_watch_clear'] is not True or io['shard_error'] is not None
                or io['stage'] != f'muxed-{i}' or ('watch_scope' in io) != disk
                or (disk and io['watch_scope'] != 'non-rolling shards')):
            raise ValueError('unexpected shard read or scope mismatch')
        print(key,'RGB 65/65 PCM exact', 'process_read_bytes',io['process_read_bytes'],
              'major_faults',io['major_faults'], 'disk fallback' if disk else io['verdict'])
    timeline, events = stages(path, order)
    if disk:
        check_disk(path,target,events)
    elif any('SSD_STEP' in e for e in events) or (path/'disk-plan.json').exists():
        raise ValueError('unexpected SSD_STEP in RAM mode')
    gaps = telemetry(path,target,timeline,events)
    for i,name in enumerate(order,1):
        print(name,'峰值采样有空档' if i in gaps else '出片采样间隔合格')
    return not gaps


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--vram-gb',required=True,type=int,choices=(12,24))
    p.add_argument('--disk',action='store_true')
    args = p.parse_args()
    if not verify(args.path,args.vram_gb,args.disk):
        sys.exit(2)
