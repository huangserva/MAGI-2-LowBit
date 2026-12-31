# MAGI-2 混合量化读端

主模型 77+ 的 147,456 个专家里，116,920 个用 1bit，24,679 个用 1.5bit，5,857 个用 2bit。41 片主权重共 76,996,447,232 字节。分组尺度、逐行尺度和非专家投影也占空间。[旧图](../assets/nightmarket-4-2-1.jpg)最右边的彩色斑纹来自早期试验。此仓库只含读端，未附 77+ 权重或少步数补丁。

**[12 GB 实验功能](../LOW77.md)** 仅支持 77+，单独使用 `low77_run.py`。主权重常驻内存时，装载前至少需要 **85 GiB 可用系统内存**，两条各约 105 秒，分片访问检查未通过。按步读盘默认关闭，显式加 `--disk` 后至少需要 **55 GiB 可用系统内存**。

在 48 GB RTX 4090 上限到 12 GB，只把轮换的 20 片放到 NVMe 固态盘，持续读取约 2.2 GiB/s。夜市、人脸从采样到成片分别用时 124.81 和 125.33 秒，封装前画面与声音均与不限额基线逐位一致。渲染进程组含缓存峰值 53.002 GiB，整卡观测峰值 8.422 GiB。轮换分片放在机械盘（含 USB 机械盘）会被拒绝。不支持 USB 盘和 32 GB 系统内存。尚未测试原生 12 GB 卡、64 GiB 内存整机及 24 GB 读盘档。

下表仍按默认入口计算。

| 模型 | 显存中常驻权重 | 锁页内存 | 启动前可用系统内存 |
| --- | ---: | ---: | ---: |
| 77+ | 37.990 GiB | 34 GiB | ≥70 GiB |
| [魔搭 Q1.5 实验版](https://modelscope.cn/models/servasyy/MAGI-2-Q1.5/files) | 37.990 GiB | 48 GiB | ≥70 GiB |

上表是 65 帧的内存计划。推理还需要显存放激活、解码器和工作区。77+ 在 48 GB 显存的 4090 上测过整片，24 GB 显存未测。旧 Q1.5 在本版引擎上只做过 CPU 核对，未跑真机整片。混合版使用 `fast` 档，848×480、65 帧、12.5 fps，暂不支持长片轮换、25 fps、`legacy` 或 `bf16`。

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

**English.** Use a separate, complete 77+ or Q1.5 snapshot and the fast engine at 65 frames and 12.5 fps. Set up the runtime and components as described in the [main guide](../README.md), skip its Q2-only self-test and use the commands above. Full clips were tested with 77+ on a 48 GB RTX 4090. The 24 GB card is untested. Q1.5 has only been checked on CPU with this engine. The optional eight-step adapter is external. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE). Non-commercial use only.

**[Experimental 77+ disk mode](../LOW77.md).** Streaming is off by default. With a 12 GB budget on a 48 GB RTX 4090, `low77_run.py` needs 85 GiB of available RAM before loading, or 55 GiB with `--disk`. Only the 20 rotating shards were on NVMe. Sustained reads averaged about 2.2 GiB/s. The night market and face clips took 124.81 s and 125.33 s from sampling to MP4, up from about 105 s each in RAM mode. The RAM run failed the shard access check. The disk run passed. Its raw RGB and PCM matched the uncapped reference bit for bit. The render cgroup peaked at 53.002 GiB including file cache. The sampled board peak was 8.422 GiB. Rotational drives, including USB hard disks, are rejected for streaming. USB drives and 32 GB RAM systems are unsupported. Native 12 GB cards, a 64 GiB host and 24 GB disk mode remain untested.
