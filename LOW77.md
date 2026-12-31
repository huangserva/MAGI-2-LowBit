# 77+ 低显存入口（实验功能）

**默认关闭。12 GB 档装载前至少需要 85 GiB 空闲系统内存**，其中 70 GiB 用作锁页内存。查看 Linux 的 `MemAvailable`。电脑还需为系统和其他程序留出空间。这个入口用更多电脑内存换取较低的显存用量，每步从内存向显卡传约 69.1 GiB。主权重首次需从存储设备装入内存。内存不够会退出，按步读盘的 `--disk` 档默认关闭且未实拍。

只在 **48 GB RTX 4090 上按 12 GB 预算限额**测过两条片。未在真 12 GB 或 24 GB 卡上跑过。要求 Linux、主机上只有一张 NVIDIA 显卡、GPU 0 独占、NVML、cgroup v2、用户级 systemd 及 sm_89 SageAttention。仅适用于 77+ 的 8 步、65 帧、12.5 fps、848×480 批次，一次预编码所有提示词。普通 `run.py` 入口保持原布局。

**Experimental, opt-in.** The 12 GB profile needs at least 85 GiB of available host RAM before loading. Tested only with a 12 GB budget on a 48 GB RTX 4090. Both clips matched the reference before encoding. Shard access was detected, so the full comparison failed. Native 12 GB cards, the 24 GB profile and the optional disk mode remain untested.

## 实测范围

公开版同题同种子对照，种子 42，先夜市后人脸，各 5.2 秒。主权重装载 432.22 秒，两条共用。下表用时从采样开始算到写完 MP4。不同机器、磁盘负载和编码环境会影响结果。

| 题目 | 采样到成片 | 封装前 RGB 和 PCM | 出片期间 NVML 最大间隔 |
|---|---:|---|---:|
| 夜市炒面 | 105.18 秒 | 65 帧、整轨声音逐位相同 | 20.96 ms |
| 人脸近景 | 105.22 秒 | 65 帧、整轨声音逐位相同 | 20.92 ms |

- 整卡 NVML 采样最高 **8.481 GiB**，中止线 9.676 GiB。装载时两次超过 250 ms 的监控间隔为 413、559 ms，退出时一次为 2289 ms。两条采样到封装期间均无超时空档。离散采样可能漏掉瞬时峰值。
- 渲染进程组内存峰值 90.15 GiB（含文件缓存）。按 250 ms 采样扣除文件缓存、加回共享内存，峰值 72.67 GiB，未使用交换空间。
- 两条 MP4 回解后从第 1 帧起均有像素差异，声音相同。逐位相同的结论限于送入编码器的原始数据。
- **完整核对未通过。** 两条都记录到第 9 片的访问事件，`compare77.py` 返回 1。Linux 的文件监控也记录其他进程访问，不能据此确定读取者。渲染进程在两条片内分别有 908 和 144 KiB 物理读，未证实全程零读盘。复核时请避开上传、校验、备份等同时读取同一组分片的任务。

## CPU 预检

先阅读[许可协议](LICENSE)与 [NOTICE](NOTICE)，仅限非商用。按[混合版说明](1bit/README.md)准备依赖、77+ 完整快照和外置 g0042 补丁。用这版 `prepare.py` 重新生成 `runtime/`，确认 `runtime/backend` 与 `engine` 中同名文件一致。在引擎根目录激活推理虚拟环境，设置 `MODEL` 为 77+ 目录的绝对路径。以下预检不分配显存，`--plan` 仅报告布局，不能保证运行时内存足够。

```sh
CUDA_VISIBLE_DEVICES='' python -IB low77_run.py --plan --model "$MODEL" --vram-gb 12
CUDA_VISIBLE_DEVICES='' python -IB low77_run.py --plan --model "$MODEL" --vram-gb 24
CUDA_VISIBLE_DEVICES='' python -IB test_low77.py "$MODEL"
```

| 档位 | 常驻主权重与主干槽 GiB | 锁页 GiB | 装载前可用内存下限 GiB | 每步搬运 GiB | 每步回读分片 GiB |
|---|---:|---:|---:|---:|---:|
| 12 GB | 3.187 | 70 | 85 | 69.101 | 0 |
| 24 GB | 13.984 | 58 | 73 | 57.724 | 0 |
| 12 GB --disk | 3.187 | 40 | 55 | 69.101 | 33.662 |
| 24 GB --disk | 13.984 | 40 | 55 | 57.724 | 21.966 |

主选档冷装后分片关闭。12 GB 档 40 层 INT8 主干复用 594 MiB 显存，专家码在主存，文本先编码。24 GB 档保留主干和部分码流。内存不足会退出，不自动改读盘。装载有额外缓冲与 cgroup 余量检查，运行中全机可用内存低于 5.2 GiB 退出。

## 生成两条参考片

默认题目文件是 [jobs.json](low77_refs/jobs.json)，顺序为人脸、夜市。要复现实测顺序，可把两项对调后另存并在生成命令中加 `--jobs "$JOBS"`。对照工具按题目识别两条参考片，仅限这两个固定题目。

先设置 MODEL、AUX、DMD2、SAGE、OUT、CACHE（均用绝对路径）。AUX 为辅助组件目录，DMD2 为 g0042，SAGE 为本地 SageAttention 导入目录，OUT 为全新目录名，父目录存在。CACHE 位于可执行的本地文件系统。以下示例适用于已取得独占锁、有外层超时和恢复守护的空闲 Linux 主机，不管理其他服务。94G 指内存组上限，仍需满足全机可用下限。

```sh
mkdir -p "$CACHE"
systemd-run --user --collect --wait --pipe --same-dir \
  -p MemoryMax=94G -p MemorySwapMax=0 -p Nice=15 -p KillMode=control-group \
  -p IOSchedulingClass=best-effort -p IOSchedulingPriority=7 \
  --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=2 \
  --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=MAGI_FAST=1 --setenv=MAGI_LOCK_LIBS=1 \
  --setenv=TMPDIR="$CACHE" --setenv=TRITON_CACHE_DIR="$CACHE/triton" \
  --setenv=CUDA_CACHE_PATH="$CACHE/cuda" --setenv=XDG_CACHE_HOME="$CACHE/xdg" \
  --setenv=TORCHINDUCTOR_CACHE_DIR="$CACHE/torch" \
  "$(command -v python)" -IBu "$PWD/low77_run.py" --model "$MODEL" \
  --aux "$AUX" --dmd2 "$DMD2" --sage "$SAGE" --output "$OUT" --vram-gb 12
python -IB compare77.py "$OUT" --vram-gb 12
```

正式入口在子进程导入 torch 前设置 expandable_segments:True、pinned_use_cuda_host_register:True、pinned_num_register_threads:8。先用 8 线程触页再注册锁页。整卡线取物理容量与十进制目标的较小值，再减 1.5 GiB（通常为 9.676 / 20.852 GiB）。余量用于给驱动、后台进程和采样间尖峰留空间。分配器还扣除至少 1.25 GiB 框架外开销，取 CUDA 和 NVML 的较高用量，12 GB 档最高 8.426 GiB。每次复核用整卡实际值执行保护，历史预留峰值与当前框架外用量相加只作提示，两者可能不同时出现。监控数据无效、读错、内存或显存不足会报错。

父进程覆盖启动到退出，每约 20 ms 记录 OUT.board.csv。间隔超过 250 ms 只记日志。保存 OUT 内的 stages.jsonl、board-complete、seed-audit.jsonl、每条的摘要和 MP4。对照程序按提示词匹配两条固定题目，可互换顺序，核有效种子、Sage、步数、封装前每帧 RGB 和整轨 PCM、本次 MP4 文件完整性及监控范围。装载、退出空档单列，跨界空档归到所有受影响阶段。出片含解码有空档时明确标注，复核命令返回 2，成片保留。访问分片、内容不符或记录不完整会导致核对失败。整条进程零读盘还要求物理读取、主缺页都为零。基线来自 77+ 公开读端同题同参数的两条封装前摘要，详见 [low77_refs](low77_refs/)。

## 读盘备选（尚未实拍）

仅在空闲、独立且可确认的非机械本地 SSD 上执行。预检会真实读取目标文件的小段数据，避免与其他任务共盘。

```sh
CUDA_VISIBLE_DEVICES='' python -IB low77_run.py --plan --model "$MODEL" --vram-gb 12 --disk
```

对轮换分片逐个查设备和 4 KiB O_DIRECT。每个设备另取 32 MiB 前缀建摘要，做两次对齐直读、拷贝和校验，任一次低于试验下限 1 GiB/s 即拒绝。该下限只筛除明显慢盘，未证明持续速度。实拍与比较命令都要加 --disk。每步 20 / 13 层，每层 6 张量，两个 2 GiB 槽各有独立的普通内存直读缓冲，复制入锁页槽后校验，上一轮 H2D 完成后才复用。保留逐次身份和 SHA-256 检查。预取失败不可作为正确结果。比较程序要求预热 1 次及两条各 8 次有效 SSD_STEP，检查层数、字节、顺序和非轮换分片的监控范围。32 GB 电脑内存不支持。
