# MAGI-2 混合量化读端

主模型 77+ 的 147,456 个专家里，116,920 个用 1bit，24,679 个用 1.5bit，5,857 个用 2bit。41 片主权重共 76,996,447,232 字节。分组尺度、逐行尺度和非专家投影也占空间。[旧图](../assets/nightmarket-4-2-1.jpg)最右边的彩色斑纹来自早期试验。此仓库只含读端，未附 77+ 权重或少步数补丁。

**[12 GB 实验功能](../LOW77.md)** 仅支持 77+，单独使用 `low77_run.py`。主权重常驻内存时，装载前至少需要 **85 GiB 可用系统内存**，两条各约 105 秒，分片访问检查未通过。按步读盘默认关闭，显式加 `--disk` 后至少需要 **55 GiB 可用系统内存**。

在 48 GB RTX 4090 上限到 12 GB，只把轮换的 20 片放到 NVMe 固态盘，持续读取约 2.2 GiB/s。夜市、人脸从采样到成片分别用时 124.81 和 125.33 秒，封装前画面与声音均与不限额基线逐位一致。渲染进程组含缓存峰值 53.002 GiB，整卡观测峰值 8.422 GiB。轮换分片放在机械盘（含 USB 机械盘）会被拒绝。不支持 USB 盘和 32 GB 系统内存。尚未测试原生 12 GB 卡、64 GiB 内存整机及 24 GB 读盘档。

下表仍按默认入口计算。

| 模型 | 显存中常驻权重 | 锁页内存 | 启动前可用系统内存 |
| --- | ---: | ---: | ---: |
| 77+ | 37.990 GiB | 34 GiB | ≥70 GiB |
| [魔搭 Q1.5 实验版](https://modelscope.cn/models/servasyy/MAGI-2-Q1.5/files) | 37.990 GiB | 48 GiB | ≥70 GiB |

上表是 65 帧的内存计划。推理还需要显存放激活、解码器和工作区。77+ 在 48 GB 显存的 4090 上测过整片，24 GB 显存未测。旧 Q1.5 在本版引擎上只做过 CPU 核对，未跑真机整片。混合版使用 `fast` 档，848×480、65 帧、12.5 fps，77+ 的 25 fps 例外见下文。混合版暂不支持长片轮换、`legacy` 或 `bf16`。

## 只看一半

仅限 **77+、fast 常驻、8 步、848×480、纯文生视频**。按下节准备好 `MODEL`、`LORA`、`opts`，重新生成新版 runtime。选一个规格，先预检再拍。全量和筛选使用不同输出目录。

```bash
size=(--fps 12.5 --frames 65)
# 改拍原生 25 fps 时换成下行
# size=(--fps 25 --frames 130)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -I -B run.py "${opts[@]}" "${size[@]}" --video-keep 50 --plan
bash render.sh "${opts[@]}" "${size[@]}" --output outputs/full
bash render.sh "${opts[@]}" "${size[@]}" --video-keep 50 --output outputs/half
```

两档都是 5.20 秒，音频每声道 229320 个样本。130 帧沿用上游做法，原生 25 fps 时间轴解出 129 帧，再重复一次末帧。需要约 29.978 GiB 显存放权重、42 GiB 锁页内存，引擎预检要求启动前至少 70 GiB 系统可用内存。先前 130 帧实拍窗口要求 93 GiB，尚未验证接近 70 GiB 时能否出片。130 帧或启用筛选都要求通过 sm_89 SageAttention 2++ 自检，见[安装说明](../README.md)。这两个选项不接首帧、不续接、不追加任务，不支持低显存档或 Q1.5。

默认计算全量注意力。`--video-keep 50` 只在第 3 到第 7 步、层号 2 到 37（从 0 开始）筛选。每组最多 8192 个视频查询，各 KV 头按相关性选约一半完整的 64 行视频块，保留邻近块、全片锚点和末尾零头。音频和文字作为查询与键值都保留全量，保留每个头的 sink。全部 8 步仍实算。检查日志中 `VIDEO_KEEP_OK 50 [0, 0, 36, 36, 36, 36, 36, 0]`。筛选、重排也花时间，短片未必更快。远处细节、跨镜头一致性、声音和口型都要看同题同种子的实片。

77+ 的上述常驻入口默认每批 4096 行、每组 8 个块。需要回退时加 `--expert-legacy`，恢复 16384/1。原 16 步默认入口本来就用 16384/1，单加该参数不会切换入口。旧试验用的 MAGI25 调度环境变量不再生效。专家调度只重新排独立块，先前设备小测逐位相同。公开版合并后的两档目前通过 CPU 检查，整片速度、音画逐位核对及筛选版画质仍待上卡。旧试验中 130 帧全量和更长片的筛选已分别出过片。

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

**English.** For resident 77+ eight-step text-to-video, use `--fps 12.5 --frames 65` or `--fps 25 --frames 130`. Both produce 5.2 seconds. The 25 fps decoder repeats the last frame once. Add `--video-keep 50` to select about half the video KV blocks on steps 3–7 in layers 2–37 (zero-based). Audio, text and sinks are retained. Selection is off by default, may change both audio and video, and may cost more on short clips. Both selection and 130 frames require working sm_89 SageAttention 2++. Use `--expert-legacy` to revert grouped expert scheduling. The combined entry has CPU coverage only. Earlier 130-frame trials required 93 GiB available system RAM in the test wrapper, and the engine's 70 GiB minimum is untested at the boundary.

Use a separate, complete 77+ or Q1.5 snapshot and the fast engine at 65 frames and 12.5 fps. Set up the runtime and components as described in the [main guide](../README.md), skip its Q2-only self-test and use the commands above. Full clips were tested with 77+ on a 48 GB RTX 4090. The 24 GB card is untested. Q1.5 has only been checked on CPU with this engine. The optional eight-step adapter is external. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE). Non-commercial use only.

**[Experimental 77+ disk mode](../LOW77.md).** Streaming is off by default. With a 12 GB budget on a 48 GB RTX 4090, `low77_run.py` needs 85 GiB of available RAM before loading, or 55 GiB with `--disk`. Only the 20 rotating shards were on NVMe. Sustained reads averaged about 2.2 GiB/s. The night market and face clips took 124.81 s and 125.33 s from sampling to MP4, up from about 105 s each in RAM mode. The RAM run failed the shard access check. The disk run passed. Its raw RGB and PCM matched the uncapped reference bit for bit. The render cgroup peaked at 53.002 GiB including file cache. The sampled board peak was 8.422 GiB. Rotational drives, including USB hard disks, are rejected for streaming. USB drives and 32 GB RAM systems are unsupported. Native 12 GB cards, a 64 GiB host and 24 GB disk mode remain untested.
