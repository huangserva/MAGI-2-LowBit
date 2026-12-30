# 改动、来源与分发条件 / Changes and attribution

**Based on MAGI-2.** 本项目是在 [Sand AI MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 基础上修改的非官方版本。未获官方背书。Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## 接收者须知

[协议全文](LICENSE)及 [NOTICE](NOTICE) 随附。对适用的模型、代码和文档，接受者须遵守完整协议、附件 1 可接受使用政策、第 VI 条使用限制和第 VII 条免责与责任限制。涉及第三方独立权利的部分按各自许可处理。

- 仅供免费、非商用分发及合规非商用研究、个人创作。模型和生成结果的商业使用均须先取得 Sand AI 单独书面许可。营利机构内部评估、代其开展的工作、引流变现和免费对外提供托管推理也在限制内。授权咨询可联系 opensource@sand.ai。
- 未经事先专项书面授权，禁止自行、委托或协助利用模型、衍生模型、输出、中间特征、嵌入、日志或合成数据训练、微调、蒸馏、对齐、提取或改进其他 AI 模型，禁止为此批量调用或提供训练集。第 V.2 条保留非商用、基于 MAGI-2 或其衍生模型权重或参数的衍生开发例外。
- 再分发须随附原协议、版权声明和 NOTICE，显著标明修改，注明基于 MAGI。须确保下游受不低于原协议的同等限制，显著告知使用、商业和训练限制及附件 1，提供全文或链接；不得减弱免责和责任限制或另设冲突条件。知道或应当知道接收者违规商用时，不得继续向其提供相关材料或技术支持。
- 仅分享输出不构成分发模型，输出仍受使用限制。设备预装属于分发。无副本的终端服务仅有第 IV.4 条的随附文件例外，仍受其他条款约束。

## 权重 / Weights

| 文件 | 来源及改动 |
| --- | --- |
| model-00004-of-00041.safetensors 至 model-00039-of-00041.safetensors（含两端） | 第 2–37 层。将原版 BF16 路由专家 W_gate_up 和 W_down 改为 64 状态、每两权重 4 位的 QTIP 风格码流。按 256 维旋转，64 个权重共享 FP8 相对尺度，每行 FP16 绝对尺度。无校准。其余张量沿用下述 INT4 来源。 |
| 第 1、2、3、40、41 片和 audio_latent_stats.safetensors | 原样沿用 [mesmertech/MAGI-2-INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)（同一 MAGI 社区许可）。音频统计不含解码器权重。 |
| config.json、LICENSE | 沿用原版 MAGI-2。config 描述网络结构，量化标记在分片内。 |
| model.safetensors.index.json、各 .sha256、SHA256SUMS | 重建索引与摘要。SHA256SUMS 覆盖其自身以外的模型快照文件。 |

## 2bit 推理引擎

- 基于 MAGI-2。使用同一份 QTIP 2bit 权重，默认使用 `fast`，保留 `legacy` 和 `bf16` 两档。`run.py` 增加 `--engine` 及耗时、显存记录，`engine.patch` 修改层分派和步计时精度。原 NOTICE 末尾增加本次来源说明。
- 改编 Hearmeman24 / HmAI 75fc074 和 mesmerlord 4ce06d8 的实现（MAGI Model Community License v1.0，非商用）。`engine/hm_q2.py` 以按行解码替换原 INT4 专家入口，提供 INT8 重标定与 BF16 两档。`hm_kernels.py` 修改两趟专家计算、旋转、舍入与累加，保留 HmAI 引用的 FlashInfer sm120_d512 布局署名（Apache-2.0）。`hm_dense.py` 接入稠密层及残差投影。
- `hm_attention.py` 适配外置 SageAttention 2++（SageAttention team，Apache-2.0），检查 sm_89 和数值，未安装、显卡架构不匹配或自检失败时改用原注意力。在正式计算中遇到可恢复异常时，丢弃该步中间结果，从同一音视频潜变量重算整个采样步。用户自行编译。项目没有打包其源码或二进制。见[第三方许可](THIRD_PARTY_LICENSES.md)。

## 原有代码 / Original code

- 引擎基于 [mesmerlord/ComfyUI-MAGI2Wrapper，4ce06d8](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/4ce06d8a6962b66ae15bd92aca74572e2e00354a)。上游带 MAGI 社区许可、NOTICE 和[第三方条款](THIRD_PARTY_LICENSES.md)。本包提供补丁及新增模块，使用者另取上游。保留其原始声明和[Apache 2.0 文本](licenses/Apache-2.0.txt)。
- `engine.patch` 修改上游 `backend/memory.py`（资源检查）、`sampler.py`（会话和计时）、`stream.py`（分片常驻、分组调度）、`weights.py`（低位解码分派）。`engine/` 中新增 direct4090、loader4090、lowbit4090、parity4090、post4090、resident4090、shard4090、timing4090、watch4090 九个模块。只验证文档所列的 2bit 路径。
- 本项目新增 `prepare.py`、`selftest.py`、`run.py`、`mux.py`、`render.sh`、`quant/pack.py` 和 `quant/viterbi.cu`。包括打包和 CUDA Viterbi 搜索、CPU 核对、Triton 解码、常驻推理、单片与批量入口。整理时删除服务控制及专机路径，合并渲染入口，移除其他压制分支。样片、对比图和提示词随附。对本项目可授权的 MAGI 衍生部分适用根目录协议。
- [LatentFlow](https://github.com/alisson-anjos/LatentFlow/tree/5cd0eff08c81ee15846024ca676bf5bdf2409137)，Copyright (c) 2026 Alisson Anjos，[MIT 原文](licenses/LatentFlow-MIT.txt)。原实验调用其 `grids.py` 和 `convrot.py`。发布版在 `quant/pack.py` 适配旋转及码表生成逻辑，保留 MIT 声明。码表由 1,024 个正态分位数、两次随机排列（种子 1337）及逐列标准化生成。
- [Cornell-RelaxML/QTIP](https://github.com/Cornell-RelaxML/qtip) 为 GPL-3.0。这里借鉴格形量化思路，没有打包其源码或外部码表文件。未纳入 [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) 代码。上游和第三方各自保留其权利。

**English.** Shards 4–39 replace both routed banks with rotated two-bit trellis codes, per-row FP16 and per-64 FP8 scales. The remaining tensors, shards 1–3 and 40–41, and audio statistics come from mesmertech INT4-ConvRot. The index and checksums were regenerated. The patch changes memory, sampling, streaming and weight handling in the four named files. The original nine engine modules and standalone entry points are joined by four modules. The default is now `fast`. Use `--engine legacy` or `--engine bf16` to switch modes. Based on Hearmeman24/HmAI and mesmerlord, hm_q2.py decodes QTIP rows into INT8 or BF16 expert inputs, hm_kernels.py adapts two-pass routing with the FlashInfer kernel layout, hm_dense.py fuses dense and residual projections, and hm_attention.py integrates optional SageAttention. The sampler retries a failed SageAttention step from the original audio and video latents with stock attention. The launcher reports memory errors in Chinese. See NOTICE and THIRD_PARTY_LICENSES.md for attribution. LatentFlow-derived code retains its MIT notice. No third-party encoder or VAE weights are included. Preserve all notices, identify modifications, bind recipients to the full license and AUP, and retain equally protective disclaimers and liability limits.

## 可选的 2bit 采样与长片入口

- 基于 Sand AI 的 MAGI-2 和上列 mesmerlord / ComfyUI-MAGI2Wrapper（4ce06d8）。`run.py`、`clips.py`、`extended.py`、`mux.py` 增加可选清单、运行中追加、12.5 fps 的 189 帧长片、25 fps 的 150 与 186 帧原生音画时轴和封装前 PNG 续接。用上游首帧采样逻辑及 [Wan-AI / Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 在 CPU 编码首帧。
- `engine/dmd2.py`、`engine.patch`、`engine/hm_dense.py` 和 `engine/hm_q2.py` 在 6 步和 8 步 Euler 采样时，在原 HmAI 投影上给第 2 至 37 层的 QKV、注意力输出及共享 MLP 的两个投影加 LoRA 旁路，沿用原 ConvRot 坐标变换，不改路由专家或原权重。[Alissonerdx 的 MAGI-2 DMD2 v3 g0042](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/DISTILL_LORAS.md) 是非商用半成品，适用 [MAGI Model Community License Agreement v1.0](LICENSE)。文件由作者提供，下载与校验信息见 README，未随本项目分发。
- `engine/fewsteps.py` 参照 [hibalos 的阻尼 AB2 公式](https://github.com/hibalos/magi2-single-gpu-bench/blob/main/patches/magi2_damped_ab2.py) 独立实现 12 步积分器。见[原项目许可说明](https://github.com/hibalos/magi2-single-gpu-bench/blob/main/LICENSE)，采样补丁适用 MAGI 社区许可。未引入第三方采样补丁源码、QTIP 官方 GPL 代码或 tela 的 BUSL 代码。
- `engine/loader4090.py`、`engine/ssd_down.py` 与 `engine/watch4090.py` 在本项目原有装载器上实现长片双槽预取、逐块核验与分开计量。`engine/hm_attention.py` 对 189 帧和 25 fps 强制检查外部 SageAttention 扩展。上列作者、版权和许可证声明继续适用。
