# 改动、来源与分发条件 / Changes and attribution

**Based on MAGI-2.** 本项目是在 [Sand AI MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 基础上修改的非官方版本。未获官方背书。Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## 77+ 单条 30 秒 / Single-pass 30-second T2V

- `clips.py`、`extended.py` 和 `engine/loader4090.py` 仅为 `--fps 25 --seconds 30` 选择长片装载方案。77+ 单条，8 步，默认筛选 50% 视频块，传 `--video-keep 100` 关闭。沿用 4096/8 和独立门控。
- `engine/long25.py` 分片计算并保留完整时间轴，残差、DMD2 投影按 16,384 行对齐。`run.py`、`mux.py` 输出 750 帧和 30 秒双声道音频。新增 `test_long25.py`。权重、补丁、短片及低显存计算路径保持不变。

New experimental 77+ single-job path with sliced residuals, aligned projections and cropped audio and video. See [instructions and credits](1bit/README.md#一次拍-30-秒). Non-commercial use only.

## 77+ 常驻版门控合并 / Fused gates for resident 77+

- `engine/mixed_kernels.py` 和 `engine/hm_q2.py` 把路由专家门控乘法、旋转还原、激活及 INT8 转换合为一次调用，保留原来的半精度舍入。沿用 HmAI、mesmerlord、FlashInfer 相关实现与署名。
- `clips.py`、`run.py`、`extended.py` 默认只在 77+ 常驻版启用。增加 `--no-fused-gate`，保留 `--expert-legacy`。更新入口、低显存和混合权重测试、两份 README、NOTICE 和清单。权重及外置补丁不变。

Resident 77+ now fuses gate projection, inverse rotation, activation and INT8 conversion in one kernel. Both rollback options use the original pair of kernels. Low-memory mode, Q1.5 and 2-bit execution are unchanged.

## 77+ 运行时修改 / 77+ runtime changes

- `clips.py`、`extended.py`、`mux.py`、`engine/loader4090.py` 新增 77+ 原生 25 fps、130 帧常驻入口和参数检查。
- `run.py`、`engine/hm_q2.py`、`engine/mixed_kernels.py` 调整 77+ 专家批次及独立块次序，提供原调度回退。原有 HmAI、mesmerlord 和 FlashInfer 归属保留。
- `engine/hm_attention.py` 与新增的 `engine/sparse25.py` 提供默认关闭的视频块筛选。思路来源见 [1bit/README.md](1bit/README.md#只看一半)。独立编写筛选逻辑，不包含参考项目的源代码。
- 修改 `test_release.py`、`test_native.py`，新增 `test_sparse25.py`，更新两份 README 和校验清单。未更改或随附主模型及外置适配器。

**English.** The resident 77+ path adds native 130-frame 25 fps output, opt-in video KV selection for eight-step text-to-video, and grouped expert scheduling with a legacy switch. Optional selection rejects clean first frames, including direct sampler calls. See [usage and references](1bit/README.md#只看一半) and [NOTICE](NOTICE). The default resident schedule also applies to the original 16-step 77+ entry, which has CPU regression coverage. See the mixed guide for eight-step results and limitations on a 48 GB RTX 4090.

## 接收者须知

[协议全文](LICENSE)及 [NOTICE](NOTICE) 随附。对适用的模型、代码和文档，接受者须遵守完整协议、附件 1 可接受使用政策、第 VI 条使用限制和第 VII 条免责与责任限制。涉及第三方独立权利的部分按各自许可处理。

- 仅供免费、非商用分发及合规非商用研究、个人创作。模型和生成结果的商业使用均须先取得 Sand AI 单独书面许可。营利机构内部评估、代其开展的工作、引流变现和免费对外提供托管推理也在限制内。授权咨询可联系 opensource@sand.ai。
- 未经事先专项书面授权，禁止自行、委托或协助利用模型、衍生模型、输出、中间特征、嵌入、日志或合成数据训练、微调、蒸馏、对齐、提取或改进其他 AI 模型，禁止为此批量调用或提供训练集。第 V.2 条保留非商用、基于 MAGI-2 或其衍生模型权重或参数的衍生开发例外。
- 再分发须随附原协议、版权声明和 NOTICE，显著标明修改，注明基于 MAGI。须确保下游受不低于原协议的同等限制，显著告知使用、商业和训练限制及附件 1，提供全文或链接；不得减弱免责和责任限制或另设冲突条件。知道或应当知道接收者违规商用时，不得继续向其提供相关材料或技术支持。
- 仅分享输出不构成分发模型，输出仍受使用限制。设备预装属于分发。无副本的终端服务仅有第 IV.4 条的随附文件例外，仍受其他条款约束。

## 权重 / Weights

本版基于 [Sand AI MAGI-2 BF16](https://huggingface.co/sand-ai/MAGI-2)、[mesmertech MAGI-2 INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) 和本项目早期 2bit 版，均保留 MAGI 社区许可。采用五题校准矩阵，分别对路由专家的两组投影做反馈量化，并按行重拟合非专家投影。36 个专家层均通过压制阶段的逐层误差核验。此项只衡量校准输入上的误差，不能用来推断成片质量的提升比例。配套的 `quant/` 仍是此前无校准基线的实验脚本。

| 文件 | 来源及改动 |
| --- | --- |
| 第 4 至 39 片 | 第 2 至 37 层的 W_gate_up、W_down 重新压制为每权重 2 位的 64 状态 QTIP 风格码流，分组尺度为 FP8、逐行尺度为 FP16。每层还更新 8 组非专家 INT4 投影及配套尺度。 |
| 第 2、3、40、41 片 | 第 0、1、38、39 层不含路由专家，每层重拟合 4 组非专家 INT4 投影及配套尺度。共计 36 × 8 + 4 × 4 = 304 组。 |
| 第 1 片、音频统计 | 沿用此前的 INT4-ConvRot 来源，音频统计不含音频解码器权重。 |
| reference.json | 对新版第 4 片的第 2 层全部 4096 个专家，分别解码两个投影并记录 BF16 字节 SHA-256。 |
| config.json、LICENSE | 沿用原版 MAGI-2。config 描述网络结构，量化标记在分片内。 |
| model.safetensors.index.json、各 .sha256、SHA256SUMS | 索引与此前快照一致。分片摘要与新权重配套，模型站 SHA256SUMS 覆盖其自身以外的模型快照文件。 |

## 77+ 和 Q1.5 混合版读端

- 基于 MAGI-2。新增 `engine/mixed_layout.py`、`engine/mixed_kernels.py` 和 `test_mixed.py`。在 `loader4090.py`、`lowbit4090.py` 中校验分区长度、原始专家顺序、分片与补偿表绑定，按实际长度合并分配锁页缓冲。保留旧 2bit 的直接装载和长片轮换。
- `hm_q2.py` 与 `hm_kernels.py` 沿用下文列明来源的 HmAI 双遍计算，混合分支以独立实现的 L12V2、L11V2 和 2bit 码流读取权重。门控输出在激活前逆旋转，每位专家的 down 投影在路由加权前乘一次本层本档的 FP32 系数。
- `run.py`、`extended.py` 自动识别两套混合包。外置补丁另取。混合版的可用范围及核对命令见[说明](1bit/README.md)。

### 77+ 低显存实验功能

新增 [独立入口和核对方法](LOW77.md)、固定题目和原始音视频摘要。`engine/low77.py` 安排主干及专家的内存位置，`board77.py` 记录整卡显存。`extended.py` 及装载、轮换和读盘监控模块只在显式传入低显存配置时切换布局。默认入口不启用，按步读盘也须单独选择。未包含权重、少步数补丁、样片或本地服务管理脚本。

## 2bit 推理引擎

- 同批续接跳过祖先用过的种子。省略时从最近来源种子加一开始。所有首图都与每个时间格的噪声做相关性检查，包括跨进程读回的 `.last.png`。峰值绝对相关达到 0.025 或手填祖先种子时提醒并改号，除非同时传入 `--force-same-seed`。新增 `seed-audit.jsonl`。原 16 步入口不变。自动换种只影响首帧和续接任务。
- 在 65 帧炒面试验中，同种续接末 8 帧出现回跳和过饱和，手动换种后未复现。修订版在同批续接和跨批读取尾图两次实机测试中均自动换到 43，末 8 帧未见相同异常。该对照未比较旧权重，无法归因于某个量化版本。

- 基于 MAGI-2。使用同一份 QTIP 2bit 权重，默认使用 `fast`，保留 `legacy` 和 `bf16` 两档。`run.py` 增加 `--engine` 及耗时、显存记录，`engine.patch` 修改层分派和步计时精度。原 NOTICE 末尾增加本次来源说明。
- 改编 Hearmeman24 / HmAI 75fc074 和 mesmerlord 4ce06d8 的实现（MAGI Model Community License v1.0，非商用）。`engine/hm_q2.py` 以按行解码替换原 INT4 专家入口，提供 INT8 重标定与 BF16 两档。`hm_kernels.py` 修改两趟专家计算、旋转、舍入与累加，保留 HmAI 引用的 FlashInfer sm120_d512 布局署名（Apache-2.0）。`hm_dense.py` 接入稠密层及残差投影。
- `hm_attention.py` 适配外置 SageAttention 2++（SageAttention team，Apache-2.0），检查 sm_89 和数值，未安装、显卡架构不匹配或自检失败时改用原注意力。在正式计算中遇到可恢复异常时，丢弃该步中间结果，从同一音视频潜变量重算整个采样步。用户自行编译。项目没有打包其源码或二进制。见[第三方许可](THIRD_PARTY_LICENSES.md)。

## 原有代码 / Original code

- 引擎基于 [mesmerlord/ComfyUI-MAGI2Wrapper，4ce06d8](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/4ce06d8a6962b66ae15bd92aca74572e2e00354a)。上游带 MAGI 社区许可、NOTICE 和[第三方条款](THIRD_PARTY_LICENSES.md)。本包提供补丁及新增模块，使用者另取上游。保留其原始声明和[Apache 2.0 文本](licenses/Apache-2.0.txt)。
- `engine.patch` 修改上游 `backend/memory.py`（资源检查）、`sampler.py`（会话和计时）、`stream.py`（分片常驻、分组调度）、`weights.py`（低位解码分派）。`engine/` 中新增 direct4090、loader4090、lowbit4090、parity4090、post4090、resident4090、shard4090、timing4090、watch4090 九个模块。只验证文档所列的 2bit 路径。
- 本项目新增 `prepare.py`、`selftest.py`、`run.py`、`mux.py`、`render.sh`、`quant/pack.py` 和 `quant/viterbi.cu`。包括打包和 CUDA Viterbi 搜索、CPU 核对、Triton 解码、常驻推理、单片与批量入口。整理时删除服务控制及专机路径，合并渲染入口，移除其他压制分支。样片、对比图和提示词随附。对本项目可授权的 MAGI 衍生部分适用根目录协议。
- [LatentFlow](https://github.com/alisson-anjos/LatentFlow/tree/5cd0eff08c81ee15846024ca676bf5bdf2409137)，Copyright (c) 2026 Alisson Anjos，[MIT 原文](licenses/LatentFlow-MIT.txt)。原实验调用其 `grids.py` 和 `convrot.py`。发布版在 `quant/pack.py` 适配旋转及码表生成逻辑，保留 MIT 声明。码表由 1,024 个正态分位数、两次随机排列（种子 1337）及逐列标准化生成。
- [Cornell-RelaxML/QTIP](https://github.com/Cornell-RelaxML/qtip) 为 GPL-3.0。这里借鉴格形量化思路，没有打包其源码或外部码表文件。未纳入 [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) 代码。上游和第三方各自保留其权利。

**English.** Continuations skip seeds used earlier in their chain. Every first frame is compared to every noise grid, including tails loaded in a new process. Reusing a known ancestor seed or reaching an absolute correlation of 0.025 triggers a warning and automatic reseeding, including for explicit values. Use `--force-same-seed` with extended options to keep the requested value. `seed-audit.jsonl` records the decision. Manual and automatic seed changes were tested on a 48 GB RTX 4090 at 65 frames. Both automatic tests switched to 43 and showed no visible jump in the last eight frames.

Shards 4–39 replace both routed banks with rotated two-bit trellis codes, per-row FP16 and per-64 FP8 scales. Both routed projections use feedback quantization with calibration data. We refit 304 non-expert INT4 projection groups across layers 0–39. Shards 2–41 and their checksums changed. Shard 1, the index, configuration and audio statistics match the previous snapshot. The CPU reference digests have been updated. The patch changes memory, sampling, streaming and weight handling in the four named files. The original nine engine modules and standalone entry points are joined by four modules. The default is now `fast`. Use `--engine legacy` or `--engine bf16` to switch modes. Based on Hearmeman24/HmAI and mesmerlord, hm_q2.py decodes QTIP rows into INT8 or BF16 expert inputs, hm_kernels.py adapts two-pass routing with the FlashInfer kernel layout, hm_dense.py fuses dense and residual projections, and hm_attention.py integrates optional SageAttention. The sampler retries a failed SageAttention step from the original audio and video latents with stock attention. The launcher reports memory errors in Chinese. See NOTICE and THIRD_PARTY_LICENSES.md for attribution. LatentFlow-derived code retains its MIT notice. No third-party encoder or VAE weights are included. Preserve all notices, identify modifications, bind recipients to the full license and AUP, and retain equally protective disclaimers and liability limits.

## 可选的 2bit 采样与长片入口

- 基于 Sand AI 的 MAGI-2 和上列 mesmerlord / ComfyUI-MAGI2Wrapper（4ce06d8）。`run.py`、`clips.py`、`extended.py`、`mux.py` 增加可选清单、运行中追加、12.5 fps 的 189 帧长片、25 fps 的 150 与 186 帧原生音画时轴和封装前 PNG 续接。用上游首帧采样逻辑及 [Wan-AI / Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 在 CPU 编码首帧。
- `engine/dmd2.py`、`engine.patch`、`engine/hm_dense.py` 和 `engine/hm_q2.py` 在 6 步和 8 步 Euler 采样时，在原 HmAI 投影上给第 2 至 37 层的 QKV、注意力输出及共享 MLP 的两个投影加 LoRA 旁路，沿用原 ConvRot 坐标变换，不改路由专家或原权重。[Alissonerdx 的 MAGI-2 DMD2 v3 g0042](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/DISTILL_LORAS.md) 是非商用半成品，适用 [MAGI Model Community License Agreement v1.0](LICENSE)。文件由作者提供，下载与校验信息见 README，未随本项目分发。
- `engine/fewsteps.py` 参照 [hibalos 的阻尼 AB2 公式](https://github.com/hibalos/magi2-single-gpu-bench/blob/main/patches/magi2_damped_ab2.py) 独立实现 12 步积分器。见[原项目许可说明](https://github.com/hibalos/magi2-single-gpu-bench/blob/main/LICENSE)，采样补丁适用 MAGI 社区许可。未引入第三方采样补丁源码、QTIP 官方 GPL 代码或 tela 的 BUSL 代码。
- `engine/loader4090.py`、`engine/ssd_down.py` 与 `engine/watch4090.py` 在本项目原有装载器上实现长片双槽预取、逐块核验与分开计量。`engine/hm_attention.py` 对 189 帧和 25 fps 强制检查外部 SageAttention 扩展。上列作者、版权和许可证声明继续适用。
