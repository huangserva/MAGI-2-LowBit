# MAGI-2 混合量化读端

主模型 77+ 的 147,456 个专家里，116,920 个用 1bit，24,679 个用 1.5bit，5,857 个用 2bit。41 片主权重共 76,996,447,232 字节。分组尺度、逐行尺度和非专家投影也占空间。[旧图](../assets/nightmarket-4-2-1.jpg)最右边的彩色斑纹来自早期试验。另行下载 77+ 权重（[魔搭](https://modelscope.cn/models/servasyy/MAGI-2-LowBit-77GB) · [Hugging Face](https://huggingface.co/huangserva/MAGI-2-LowBit-77GB)）和外置补丁。仅限非商用。

**[12 GB 实验功能](../LOW77.md)** 仅支持 77+，单独使用 `low77_run.py`。主权重常驻内存时，装载前至少需要 **85 GiB 可用系统内存**，两条各约 105 秒，分片访问检查未通过。按步读盘默认关闭，显式加 `--disk` 后至少需要 **55 GiB 可用系统内存**。

在 48 GB RTX 4090 上限到 12 GB，只把轮换的 20 片放到 NVMe 固态盘，持续读取约 2.2 GiB/s。夜市、人脸从采样到成片分别用时 124.81 和 125.33 秒，封装前画面与声音均与不限额基线逐位一致。渲染进程组含缓存峰值 53.002 GiB，整卡观测峰值 8.422 GiB。轮换分片放在机械盘（含 USB 机械盘）会被拒绝。不支持 USB 盘和 32 GB 系统内存。尚未测试原生 12 GB 卡、64 GiB 内存整机及 24 GB 读盘档。

下表仍按默认入口计算。

| 模型 | 显存中常驻权重 | 锁页内存 | 引擎预检下限，非实测最低配置 |
| --- | ---: | ---: | ---: |
| 77+ | 37.990 GiB | 34 GiB | ≥70 GiB |
| [魔搭 Q1.5 实验版](https://modelscope.cn/models/servasyy/MAGI-2-Q1.5/files) | 37.990 GiB | 48 GiB | ≥70 GiB |

上表是 65 帧的内存计划。前后两次 77+ 对照启动前分别可用约 92.26 和 93.57 GiB，未在 70 GiB 边界试拍。推理还需要显存放激活、解码器和工作区。77+ 在 48 GB 显存的 4090 上测过整片，24 GB 显存未测。旧 Q1.5 在本版引擎上只做过 CPU 核对，未跑真机整片。混合版使用 `fast` 档，848×480、65 帧、12.5 fps，77+ 的 25 fps 例外见下文。混合版暂不支持长片轮换、`legacy` 或 `bf16`。

## 一次拍 30 秒

**77G 一次生成 30 秒有声视频，25 fps，共 750 帧。** 单张 48 GiB RTX 4090、128 GB 系统内存，风暴灯塔从采样到写完 MP4 约 40 分钟。仅支持单条纯文生视频，848×480、8 步，启动前至少需要 **90 GiB 可用系统内存**。 仅限非商用。

[下载风暴灯塔原片（12.6 MB）](https://huggingface.co/huangserva/MAGI-2-LowBit-77GB/resolve/main/lighthouse-30s.mp4)。提示词改编自 @johnAGI168。原片在几处换镜头时有几帧叠影，对外发布的展示片另做了转场修复。

按[使用说明](#使用)准备 77+ 权重和外置 DMD2 v3 g0042，使用新版引擎生成新的 `runtime/`。需要通过 sm_89 SageAttention 2++ 自检。

```bash
printf '%s\n' '[{"prompt":"夜晚，风暴中的灯塔扫过海面，海浪拍打礁石。","seed":42}]' > lighthouse.json
film=(--model "$MODEL" --engine fast --steps 8 --dmd2 "$LORA" --jobs lighthouse.json --fps 25 --seconds 30)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I -B run.py "${film[@]}" --plan
bash render.sh "${film[@]}" --output outputs/long30
```

示例是简短新提示词。任务数组只能有一项，输出目录须不存在。不要同时传 `--frames`。不支持其他时长、首帧、续接、追加、旧专家调度、低显存档、Q1.5 或 2bit。原来的短片命令不加 `--seconds`。`--plan` 只做 CPU 预检，正式运行才核对显卡和可用内存。

**30 秒默认只看一半。** 仍然逐步算满 8 步。第 3–7 步的第 2–37 层（层号从 0 起）筛选约一半完整视频块，保留音频、文本、视频尾块和 sink。筛选会改变细节和声音，小字容易写坏。要关闭筛选，在上述命令加 `--video-keep 100`，换一个新输出目录。

公开入口实测一条，种子 42。采样 2,353.27 秒，含解码封装 **2,392.40 秒（39 分 52 秒）**，不含装载。整卡观测峰值 **39.762 GiB**，启动时可用系统内存 93.45 GiB，运行中最低 **16.840 GiB**。观测最长间隔 4.14 秒，可能漏掉瞬时峰值。采样到落盘期间进程读盘 142,061,568 字节，首个模型分片也记录到打开事件，监测范围包括其他进程，无法据此确定谁打开了分片。

这条原片与旧试验版同题同种子的 MP4 逐字节一致。视频及双声道音频各 30.000 秒，逐帧检查未发现黑帧或冻帧。全量整条尚未实拍。按第 1、2、8 步平均 366.38 秒乘八，再加解码封装 39.13 秒，**推算约 49 分 30 秒**。

程序自动安排约 11.994 GiB 常驻显存权重、60 GiB 锁页内存和单独的 3.75 GiB 残差池（预算 4 GiB）。启动前至少需要 90 GiB 可用系统内存，运行中低于 12 GiB 中止。门槛未做边界实测。按 4096/8 调度，保持旧长片的独立门控计算。每层按 16,384 行切 19 片，DMD2 的 QKV 与输出投影按同一边界计算，5 片经两个交替缓冲区放在主机，14 片留在显卡。主流等待读入事件，写回等主流消费完成。全量注意力每次最多处理 32,768 个查询，每个查询仍看全片。

一次采样用 189 个视频时间点和 1,299 个音频位置。提示词含结束标记最多 4,096 个位置，拒绝截断。分窗解码 753 帧，取前 750 帧，不补尾帧、不插帧、不接片。音频每次解码 128 行，左右各保留最多 16 行上下文，裁到每声道 1,323,000 个采样点。两轨均为 30 秒。切片思路参考 [sandpies 的 long_film](https://github.com/sandpies/ComfyUI-MAGI2-Tied-Experts/blob/acef7fe/engine/long_film.py)，独立实现，未移植第三方代码。

**One 30-second clip at 25 fps (750 frames).** The 77 GB model rendered [this unedited lighthouse clip](https://huggingface.co/huangserva/MAGI-2-LowBit-77GB/resolve/main/lighthouse-30s.mp4) in 39 min 52 s from sampling to MP4, excluding loading. The prompt was adapted from @johnAGI168. A few frames overlap at scene changes. The separately published showcase had those transitions corrected.

Only one 848×480 text-only job at eight steps is supported on a single 48 GiB RTX 4090. Start with at least 90 GiB of available RAM. This run on a 128 GB host peaked at 39.762 GiB of sampled board usage. Available RAM fell to 16.840 GiB. The process read 135.48 MiB from storage. Use `--fps 25 --seconds 30` with the external DMD2 v3 g0042 adapter and sm_89 SageAttention 2++. The default 50% video selection can alter detail and sound. Add `--video-keep 100` for full attention. Full attention is estimated at 49 min 30 s. Only the default selection was tested end to end.

## 只看一半

**65 帧和 130 帧建议先用默认全量。** 77+ 短片常驻版默认用 4096/8 专家调度，并将门控计算和还原合为一次调用。加 `--no-fused-gate` 只关闭合并，保留上一版的 4096/8。加 `--expert-legacy` 同时关闭合并并退回 16384/1。低显存档和 Q1.5 不变。 原 16 步入口仍是 16 步，该入口的合并门控只做了 CPU 回归。

短片的 `--video-keep 50` 默认关闭。只支持 **77+、fast 常驻、8 步、848×480、纯文生视频**。能缩短这次夜市样片的采样时间，但画面细节会变，小字容易写坏，声音也可能改变。要保留招牌、字幕或小物件时，建议用全量。

### 65 帧实测

单张 48 GB RTX 4090、128 GB 系统内存。夜市炒面、种子 42、848×480、65 帧、12.5 fps，外置 v3 g0042，8 步。每档预热后各拍一条。采样到 MP4 含解码和封装，不含装载和预热。

| 测试 | 77+ 档位 | 秒/步 | 采样到 MP4 |
| --- | --- | ---: | ---: |
| 前一窗 | 原调度、全量 | 12.39（估算） | 105.94 秒 |
| 前一窗 | 4096/8、只看一半、未合并 | 10.97（估算） | 93.45 秒 |
| 本窗 | 上一版默认、全量 | 11.44 | 97.76 秒 |
| 本窗 | 本版默认、全量、合并门控 | 11.20 | 94.56 秒 |

前一窗在第 3 步做了分项计时。表中前两行用第 4–7 步均值代替第 3 步，八步原始均值分别为 12.44、11.10 秒。本窗两条未插分项计时，采样总时间分别为 91.55、89.57 秒，除以 8 得到表中后两行。两窗全部实算 8 步。只比较本窗两条，合并门控平均每步省约 0.248 秒，音视频潜变量、封装前 RGB 和 PCM 逐位一致。

本版全量与同机早先的 2bit 记录（11.30 秒/步）速度相当。2bit 未做同样优化，本轮未重测。过去几组样片里，77+ 整体表现略逊于 2bit。前一窗只看一半时，人物和动作正常，招牌上的“烧烤”变成不成形的字，调料瓶消失，声音也有变化。一条样片无法估计问题出现的频率。

### 拍两条对照

按[使用说明](#使用)准备 `MODEL`、`LORA`、`opts`，在全新目录生成新版 runtime。下例用原生 25 fps。改拍 12.5 fps 时把第一行改成 `size=(--fps 12.5 --frames 65)`。两个输出目录均须事先不存在。

```bash
size=(--fps 25 --frames 130)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I -B run.py "${opts[@]}" "${size[@]}" --plan
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I -B run.py "${opts[@]}" "${size[@]}" --video-keep 50 --plan
bash render.sh "${opts[@]}" "${size[@]}" --output outputs/full
bash render.sh "${opts[@]}" "${size[@]}" --video-keep 50 --output outputs/half
```

如果已有外层任务管理器提供与 `render.sh` 相同的进程组内存限制（94 GiB、禁用交换）、离线环境和独占显卡保护，请用下面的公开 Python 入口代替最后两行，避免创建嵌套任务。

```bash
.venv/bin/python -I -B run.py "${opts[@]}" "${size[@]}" --output outputs/full
.venv/bin/python -I -B run.py "${opts[@]}" "${size[@]}" --video-keep 50 --output outputs/half
```

两种帧率都输出 5.20 秒，音频每声道 229320 个样本。130 帧沿用上游做法，在 25 fps 时间轴解出 129 帧，再重复一次末帧。权重常驻显存 29.978 GiB，锁页内存 42 GiB。130 帧或启用筛选都要求通过 sm_89 SageAttention 2++ 自检，见[安装说明](../README.md)。这两个选项不接首帧、不续接、不追加任务，不支持低显存档或 Q1.5。

### 130 帧实测

同一台 48 GB RTX 4090、128 GB 系统内存，夜市炒面、种子 42、848×480、25 fps、130 帧、8 步，外置 v3 g0042。以下各条均用 4096/8、未合并门控，对应本版加 `--no-fused-gate`。**本版默认门控在 130 帧的全量和半量都未实拍。** 表中使用全部 8 步，时间不含装载、预热。整卡和内存通常每 50 毫秒采样一次，观测间隔最长 5.59 秒，可能漏掉瞬时峰值。

| 档位 | 秒/步 | 采样到 MP4（秒） | 整卡峰值（GiB） | 启动前可用内存（GiB） | 运行中最低可用内存（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全量，首次 | 24.84 | 205.88 | 38.05 | 92.86 | 43.19 |
| 只看一半，复测一次 | 22.72 | 188.72 | 38.05 | 93.88 | 46.87 |

首次全量采样 198.75 秒，后段 7.13 秒。首次只看一半共 206.16 秒，采样 182.09 秒，后段偶尔变慢，用了 24.07 秒。只重测了一次半量，采样 181.80 秒，后段 6.92 秒。首次同机有人压片，不能据此确定原因。

启动前可用内存是实际观测值。引擎预检会拒绝低于 70 GiB 的可用系统内存，但未验证接近 70 GiB 时能否出片。运行中最低可用内存是系统剩余量，不能当作装机需求。普通 24 GB 4090 未测。

筛选只在第 3–7 步、层号 2–37（从 0 开始）生效。每组最多 8192 个视频查询，各 KV 头按相关性选约一半完整的 64 行视频块，保留邻近块、全片锚点和末尾零头。音频、文字的查询与键值保持全量，每个头保留 sink。开启后检查日志中的 `VIDEO_KEEP_OK 50 [0, 0, 36, 36, 36, 36, 36, 0]`。

调度参考 [Triton 分块教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。视频分块与条件保护借鉴 [Sol-Attn](https://owen718.github.io/pubs/43-2026-arxiv-solattn/)、[kijai 的 H3 实验](https://github.com/kijai/ComfyUI-SolAttn_triton)、[RLD](https://github.com/sdpwh7-ux/rld-magi2-turbo)、[Spark 选项](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/ATTENTION.md)和 [FLARE 说明](https://huggingface.co/acronjob/MAGI-2-NVFP4-TP4-FLARE)的思路。筛选与调度改动自行编写，未移植这些项目代码或增加其依赖，未采用跨步预测。Triton 和 RLD 代码标注 MIT，Alissonerdx 与 FLARE 标注 MAGI 社区许可。Sol-Attn 论文只作方法参考，查阅的 [H3 版本 5e2a2a09](https://github.com/kijai/ComfyUI-SolAttn_triton/tree/5e2a2a09) 未附许可文件，后来的主分支另标 Apache-2.0。沿用 [MAGI 非商用协议](../LICENSE)和[现有第三方许可](../THIRD_PARTY_LICENSES.md)。

## 使用

先读[协议](../LICENSE)与 [NOTICE](../NOTICE)，仅限非商用。按[主文档](../README.md#安装和-cpu-核对)准备全新引擎目录、固定版本上游、`runtime/`、推理依赖、文本编码器和音视频解码器。跳过 2bit 权重下载及其专用的 `selftest.py`。混合模型单独放到一个目录，保留 41 个主分片、音频统计、所有同名 `.sha256`、索引、配置、`allocation.json`、`gains.json` 和 `SHA256SUMS`。请勿混用不同快照的文件。Q1.5 包里的旧引擎可原样保留。

下例从本引擎根目录执行。按[补丁说明](../README.md#可选的少步数长片与首帧续接)单独取得 Alissonerdx v3 g0042。8 步时校验长度和 SHA-256，强度固定为 1。

```bash
MODEL="$HOME/models/magi2-mixed"
LORA="$HOME/models/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
(cd "$MODEL" && sha256sum -c SHA256SUMS)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I -B test_mixed.py --model "$MODEL" --dmd2 "$LORA"
opts=(--model "$MODEL" --engine fast --steps 8 --dmd2 "$LORA")
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I -B run.py "${opts[@]}" --plan
bash render.sh "${opts[@]}"
```

`test_mixed.py` 依赖推理环境中的 PyTorch 和 Triton，使用 CPU 解释器。它检查 36 层专家映射、外置补丁、路由和第 3 层的部分真实权重。`--plan` 只核对元数据、侧文件摘要及内存预算。正式装载时边读边核对每片的完整 SHA-256。程序会拒绝未知格式、混用的补偿表、档内编号错位和长度不符的码流。旧 Q1.5 的部分层没有 1bit 专家，按该包自己的分配表处理。输出文件名沿用 `q2-01-42-s8.mp4`，请以模型目录和日志里的 `Mixed experts` 行确认版本。

**English.** Short resident 77+ clips use 4096/8 expert scheduling with fused gates. Use `--no-fused-gate` to keep 4096/8 with separate kernels or `--expert-legacy` for the original 16384/1 schedule with separate kernels. Low-memory mode and Q1.5 are unchanged.

On one 48 GB RTX 4090 with 128 GB RAM, the 848×480 night market clip used 65 frames at 12.5 fps, seed 42 and eight steps. An earlier run put the original schedule at 12.39 s/step after adjusting for profiling overhead. In a new session, sampling time divided by eight was 11.44 s/step for the previous default and about 11.20 s/step with fusion. Both used full attention. Video and audio latents, raw RGB and PCM matched bit for bit. Speed was comparable to an earlier 2-bit result of 11.30 s/step on the same machine. The 2-bit engine did not receive these changes or a new benchmark. Earlier samples showed slightly lower overall quality with 77+. The original 16-step entry has CPU coverage only for this change.

For eight-step text-to-video, choose `--fps 12.5 --frames 65` or `--fps 25 --frames 130`. Both produce 5.20 seconds. The latter repeats the last frame once. Optional `--video-keep 50` selects about half the video KV blocks on steps 3–7 in layers 2–37 (zero-based). Audio, text and sinks are retained. Selection is off by default for these two short modes. It changed the audio and fine details in this one 65-frame example. Small lettering broke and a condiment bottle disappeared. Both selection and 130 frames require working sm_89 SageAttention 2++ and text-only input. Use the direct Python commands above only under equivalent external resource controls. The 70 GiB available-RAM check is not a verified minimum configuration.

The 130-frame tests at 25 fps and eight steps used separate gate kernels. A single repeat with video selection took **188.72 s** from sampling to MP4. The previous run took 206.16 s, mostly because post-sampling work took 24.07 s then and 6.92 s on the repeat. Neither 130-frame mode has been filmed with fused gates. Use `--no-fused-gate` to reproduce those settings. Full attention took 205.88 s at 24.84 s/step. Selection averaged 22.72 s/step on the repeat. Both peaked at about 38.05 GiB of sampled board memory. Available RAM started at 92.86 and 93.88 GiB and fell to 43.19 and 46.87 GiB respectively.

Use a separate, complete 77+ or Q1.5 snapshot and the fast engine at 65 frames and 12.5 fps. Set up the runtime and components as described in the [main guide](../README.md), skip its Q2-only self-test and use the commands above. Full clips were tested with 77+ on a 48 GB RTX 4090. The 24 GB card is untested. Q1.5 has only been checked on CPU with this engine. The optional eight-step adapter is external. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE). Non-commercial use only.

**[Experimental 77+ disk mode](../LOW77.md).** Streaming is off by default. With a 12 GB budget on a 48 GB RTX 4090, `low77_run.py` needs 85 GiB of available RAM before loading, or 55 GiB with `--disk`. Only the 20 rotating shards were on NVMe. Sustained reads averaged about 2.2 GiB/s. The night market and face clips took 124.81 s and 125.33 s from sampling to MP4, up from about 105 s each in RAM mode. The RAM run failed the shard access check. The disk run passed. Its raw RGB and PCM matched the uncapped reference bit for bit. The render cgroup peaked at 53.002 GiB including file cache. The sampled board peak was 8.422 GiB. Rotational drives, including USB hard disks, are rejected for streaming. USB drives and 32 GB RAM systems are unsupported. Native 12 GB cards, a 64 GiB host and 24 GB disk mode remain untested.
