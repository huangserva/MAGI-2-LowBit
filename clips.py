"""Opt-in Q2 clip lists. No model imports and no work at import time."""
from dataclasses import dataclass
import errno
import io
import json
import os
import stat
import struct
import zlib
from pathlib import Path
import re
import time

from PIL import Image

MAX_CLIPS = 10
DMD2_STEPS = (6, 8)
STEPS = (*DMD2_STEPS, 12, 16)
FRAMES = (65, 130, 150, 186, 189)
IMAGE_SIZES = ((848, 480), (1664, 936))


def add_options(parser):
    group = parser.add_argument_group("Q2 fast · 多段与长片")
    group.add_argument("--steps", type=int, choices=STEPS, help="短片未指定为 16，每条可单独指定。30 秒固定 8 步")
    group.add_argument("--expert-legacy", action="store_true", help="77+ 短片常驻版默认 4096/8，使用此参数回退到 16384/1")
    group.add_argument("--no-fused-gate", action="store_true",
                       help="77+ 常驻版关闭门控合并，保留 4096/8 调度。--expert-legacy 会同时关闭门控合并")
    group.add_argument("--seconds", type=int, help="仅支持 77+ 单条 30 秒，须加 --fps 25 和 --dmd2，固定 8 步")
    group.add_argument("--video-keep", type=int, choices=(50, 100),
                       help="实验功能，77+ 纯文生视频 8 步，短片默认全量，30 秒默认 50，只有 30 秒可传 100 关闭筛选。筛选可能改变细节和小字")
    group.add_argument("--fps", type=float, choices=(12.5, 25), help="原生采样帧率，默认 12.5")
    group.add_argument("--frames", type=int, choices=FRAMES, help="12.5 fps 选 65 或 189 帧，25 fps 选 130（77+）、150 或 186 帧，整批固定")
    group.add_argument("--dmd2", type=Path, help="6、8 步专用的外置 Alissonerdx g0042")
    group.add_argument("--first-frame", type=Path, help="第一条的 PNG 首帧")
    group.add_argument("--chain", action="store_true", help="从第二条起使用上一条的无损末帧")
    group.add_argument("--force-same-seed", action="store_true",
                       help="续接也照用清单种子（未填为 42），可能导致片尾回跳和过饱和")
    group.add_argument("--inbox", type=Path, help="运行时追加清单的专用目录")
    group.add_argument("--idle-seconds", type=int, help="队列耗尽后等候秒数，默认 30")


def resident_experts(args, variant):
    """Use the same validated settings for the plan and the loaded pipeline."""
    legacy = getattr(args, "expert_legacy", False)
    separate = getattr(args, "no_fused_gate", False)
    if variant != "77+":
        if legacy or separate:
            raise ValueError("--expert-legacy 和 --no-fused-gate 只支持 77+ 常驻版")
        return None
    fast = not legacy
    fused = fast and not separate
    print("77+ experts", "4096/8" if fast else "16384/1",
          "gate", "fused" if fused else "separate", flush=True)
    return fast, fused


def check_inbox(box):
    info = box.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ValueError("--inbox 须为当前用户所有，且组和其他人不可写的普通目录")
    return info.st_dev, info.st_ino


def open_inbox(box):
    box.mkdir(mode=0o700, parents=True, exist_ok=True)
    identity = check_inbox(box)
    if any(box.iterdir()):
        raise ValueError("--inbox 启动时须为空目录")
    return identity


def read_regular(path, limit):
    """Check the opened file. Nonblocking open prevents a FIFO from stalling a batch."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError(f"清单和首帧均不接受符号链接：{path}") from error
        raise
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f"需要不超过 {limit} 字节的普通文件：{path}")
        data = f.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError(f"读取时文件大小变化：{path}")
        return data


def configure(args):
    duration = getattr(args, "seconds", None)
    if duration is not None:
        if duration != 30 or args.fps != 25 or args.frames is not None:
            raise ValueError("长片仅支持 --fps 25 --seconds 30，固定输出 750 帧，请勿合用 --frames")
        if args.engine != "fast" or args.steps not in (None, 8) or not args.dmd2:
            raise ValueError("30 秒仅支持 77+ fast 常驻版、8 步和 --dmd2 指定的 v3 g0042")
        if (args.chain or args.first_frame or args.inbox or args.idle_seconds is not None
                or args.force_same_seed or getattr(args, "expert_legacy", False)):
            raise ValueError("30 秒仅支持 4096/8 单条纯文生视频，不支持首帧、续接、追加或旧调度")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output 须为新目录")
        args.frames, args.steps = 750, 8
        args.video_keep = 50 if args.video_keep is None else args.video_keep
        return True
    if getattr(args, "video_keep", None) == 100:
        raise ValueError("--video-keep 100 只用于关闭 30 秒档筛选，短片全量请省略 --video-keep")
    if not args.chain and all(x is None for x in (
            getattr(args, "video_keep", None), args.fps, args.steps, args.frames, args.dmd2, args.first_frame, args.inbox, args.idle_seconds)):
        if args.force_same_seed:
            raise ValueError("--force-same-seed 不能单独使用，请配合 --steps、--first-frame 或 --chain")
        return False
    if args.engine != "fast":
        raise ValueError("新增参数仅支持 --engine fast")
    if args.idle_seconds is not None and (not args.inbox or not 1 <= args.idle_seconds <= 3600):
        raise ValueError("--idle-seconds 需要 --inbox 且须在 1 至 3600 秒内")
    if args.inbox and (args.inbox.is_symlink() or
                       (args.inbox.exists() and (not args.inbox.is_dir() or any(args.inbox.iterdir())))):
        raise ValueError("--inbox 需要新的目录或现有空目录")
    if args.inbox and args.inbox.exists():
        check_inbox(args.inbox)
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("--output 须为新目录")
    if args.inbox and (args.output.resolve().is_relative_to(args.inbox.resolve())
                       or args.inbox.resolve().is_relative_to(args.output.resolve())):
        raise ValueError("--output 与 --inbox 须为独立目录")
    args.steps = 16 if args.steps is None else args.steps
    args.fps = args.fps or 12.5
    args.frames = args.frames or (150 if args.fps == 25 else 65)
    if (args.fps == 25) != (args.frames in (130, 150, 186)):
        raise ValueError("25 fps 须选 130（77+）、150 或 186 帧，12.5 fps 须选 65 或 189 帧")
    if getattr(args, "video_keep", None) or args.frames == 130:
        if args.frames not in (65, 130) or args.chain or args.first_frame or args.inbox:
            raise ValueError("--video-keep 和 130 帧限 77+ 纯文生视频。25 fps 请写 --fps 25 --frames 130，不能续接或追加")
    args.idle_seconds = args.idle_seconds or 30
    return True


@dataclass(frozen=True)
class Job:
    prompt: str
    seed: int
    steps: int
    first: Path | None
    previous: bool
    explicit_seed: bool = False


def next_seed(seed, used):
    seed = (seed + 1) % (1 << 64)
    while seed in used:
        seed = (seed + 1) % (1 << 64)
    return seed


def continuation_seed(job, sources, force, ancestors=()):
    """Sources are (clip number, effective seed) pairs with identical tail pixels."""
    if not sources:
        return job.seed, "independent"
    used = set(ancestors).union(seed for _, seed in sources)
    if force:
        return job.seed, "forced"
    if job.explicit_seed and job.seed not in used:
        return job.seed, "explicit"
    return next_seed(sources[-1][1], used), "derived"


def read(path, args, default, offset=0):
    """Validate the whole JSON batch before yielding any jobs from it."""
    if path is None:
        rows = [{}]
    else:
        rows = json.loads(read_regular(path, 1_000_000).decode("utf-8"))
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CLIPS - offset:
        raise ValueError(f"请提供非空任务数组，本次最多还能接收 {MAX_CLIPS-offset} 条")
    if getattr(args, "seconds", None) is not None and (offset or len(rows) != 1):
        raise ValueError("30 秒仅允许单条任务")
    if not offset and args.chain and len(rows) == 1 and not args.inbox:
        raise ValueError("--chain 需要多条任务或 --inbox")
    jobs = []
    for index, row in enumerate(rows, offset):
        if not isinstance(row, dict) or row.keys() - {"prompt", "seed", "steps", "first_frame", "previous"}:
            raise ValueError(f"第 {index+1} 条字段不符")
        prompt, seed = row.get("prompt", default), row.get("seed", 42)
        steps = row.get("steps", args.steps)
        if not isinstance(prompt, str) or not prompt.strip() or type(seed) != int or not 0 <= seed < 2**64:
            raise ValueError(f"第 {index+1} 条需要非空提示词和无符号 64 位种子")
        prompt.encode("utf-8")  # Reject lone JSON surrogates before calling the tokenizer.
        if type(steps) != int or steps not in STEPS:
            raise ValueError(f"第 {index+1} 条步数只能是 6、8、12、16")
        if getattr(args, "seconds", None) is not None and (
                steps != 8 or "first_frame" in row or row.get("previous", False)):
            raise ValueError("30 秒仅允许单条 8 步纯文生视频，不支持首帧或续接")
        image = args.first_frame if index == 0 else None
        if "first_frame" in row:
            name = row["first_frame"]
            if image is not None or not isinstance(name, str) or not name.strip() or "\x00" in name:
                raise ValueError("首帧路径为空、无效或重复指定")
            name.encode("utf-8")
            if offset and (name in (".", "..") or Path(name).name != name or (path.parent / name).is_symlink()):
                raise ValueError("追加首帧须为收件目录内的普通 PNG 文件")
            image = path.parent / name
        previous = row.get("previous", False)
        if type(previous) != bool:
            raise ValueError("previous 必须为布尔值")
        previous = previous or (index > 0 and args.chain)
        if previous and (not index or image is not None):
            raise ValueError("第一段不能续接，续接时不能同时指定首帧")
        if steps == 12 and (previous or image is not None):
            raise ValueError("12 步仅支持纯文生视频，首帧和续接请选择 6、8 或 16 步")
        if steps in DMD2_STEPS and not args.dmd2:
            raise ValueError(f"第 {index+1} 条的 {steps} 步需要 --dmd2 指向 Alissonerdx 新版 g0042 LoRA")
        if (getattr(args, "video_keep", None) or args.frames == 130) and (
                steps != 8 or image is not None or previous):
            raise ValueError("130 帧和 --video-keep 仅支持 77+ 8 步纯文生视频")
        jobs.append(Job(prompt, seed, steps, image, previous, "seed" in row))
    if not offset and args.dmd2 and not any(j.steps in DMD2_STEPS for j in jobs):
        raise ValueError("--dmd2 仅用于含 6 或 8 步的启动清单")
    return jobs


def image_rgb(path):
    try:
        with Image.open(io.BytesIO(read_regular(path, 50_000_000)), formats=["PNG"]) as image:
            if image.size not in IMAGE_SIZES or image.is_animated:
                raise ValueError(f"{path} 首帧须为 848×480 或 1664×936 的单帧 PNG，收到 {image.size}")
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError, struct.error, zlib.error, IndexError, OverflowError) as error:
        raise ValueError(f"首帧 PNG 无法解码：{path}") from error


def batches(initial, args, default, validate):
    """Only consume complete files published by rename. No commands or code in the inbox."""
    yield initial
    box = args.inbox
    count = len(initial)
    if box is None:
        return
    identity = getattr(args, "inbox_identity", None) or check_inbox(box)
    until = time.monotonic() + args.idle_seconds
    while count < MAX_CLIPS and time.monotonic() < until:
        if check_inbox(box) != identity:
            raise ValueError("收件目录已被替换，停止接收")
        if (box / "stop").exists():
            break
        candidates = sorted(p for p in box.glob("*.json") if re.fullmatch(r"[0-9]{3}\.json", p.name))
        for src in candidates:
            dest = box / f"{src.stem}-{time.time_ns()}.running"
            try:
                # Move the entry itself, even if it is a symlink or a directory.
                src.rename(dest)
            except FileNotFoundError:
                continue
            except OSError as error:
                print("REJECT", src.name, error, flush=True)
                continue
            try:
                if not stat.S_ISREG(dest.lstat().st_mode):
                    raise ValueError("追加清单必须是普通文件")
                jobs = read(dest, args, default, count)
                validate(jobs)
            except MemoryError:
                raise  # Resource protection must still terminate the process.
            except Exception as error:
                # Confine parser and tokenizer failures to this incoming manifest.
                # Execution, CUDA and writeout errors remain outside this handler.
                receipt(dest, ".rejected")
                print("REJECT", src.name, error, flush=True)
                continue
            print("APPEND", src.name, len(jobs), flush=True)
            yield jobs
            receipt(dest, ".done")
            count += len(jobs)
            until = time.monotonic() + args.idle_seconds
            break  # Rescan for stop or an earlier number submitted during rendering.
        else:
            time.sleep(.25)


def receipt(dest, suffix):
    try:
        dest.rename(dest.with_suffix(suffix))
    except OSError as error:
        print("RECEIPT", dest.name, error, flush=True)
