# 2bit 专家量化版，基于 MAGI-2 / Based on MAGI-2

[![2bit 成片，点开看有声版](assets/nightmarket-q2.gif)](assets/nightmarket-q2.mp4)

**把 965 GB 的 MAGI-2 主模型压到 135 GB，一张 48 GB 显存的 4090 加 128 GB 内存就能出片，采样时不再从硬盘读模型分片。** / MAGI-2 main weights reduced from 965 GB to 135 GB, running on one 48 GB RTX 4090 with 128 GB RAM.

**[▶ 播放我们的 2bit 成片（MP4，有声，5.20 秒）](assets/nightmarket-q2.mp4)**　·　AI 生成，非官方实验 / Unofficial, AI-generated sample

**仅限非商用，免费再分发。Non-commercial use only.** 下载或使用协议所涉材料即受 [MAGI Model Community License v1.0](LICENSE) 全文约束，包括第 III、IV、V.2、VI、VII 条及附件 1 的可接受使用政策、免责和责任限制。未经专项书面授权不得用模型或输出训练其他模型，非商用 MAGI 权重衍生例外见第 V.2 条。营利机构内部使用、引流变现和免费对外托管推理也须单独取得书面授权。下游接收者须遵守同等限制。详见[改动、来源与分发条件](CHANGES.md)及 [NOTICE](NOTICE)。

![同帧对照。左列 4bit，中列 2bit，右列 1bit。各行依次为第 0、14、20、30、46、62 帧](assets/nightmarket-4-2-1.jpg)

[Hugging Face 模型与校验清单](https://huggingface.co/huangserva/MAGI-2-Q2) · [GitHub 代码与装机说明](https://github.com/huangserva/MAGI-2-Q2)

左到右依次为 4bit、2bit、1bit。三版使用[同一提示词](nightmarket.txt)和种子 42，行号按第 0、14、20、30、46、62 帧取样。**2bit 能出片，但颠锅时面条会鼓成球**，厨师从画面偏右移到正中，外观和构图也变了。1bit 从头到尾只剩彩色斑纹，未提供权重。只测了这一道题，未测对白准确率、口型或其他题材。

> **Terms for all recipients.** The [full license](LICENSE), including Sections III–VII, Annex 1, disclaimers and limitations of liability, binds recipients. No commercial use of the model or outputs, including for-profit evaluation or free hosted inference, without a separate written license. No training or improving other AI models with the model or outputs without specific prior written authorization. The Section V.2 exception covers non-commercial MAGI-2 weight-based derivatives. Keep the same restrictions and notices when redistributing.

## 实测条件

这里的 2bit 只指 36 层路由专家。每层 16 头，每头 256 个专家。其余部分沿用 [mesmertech 的 INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)，含更高精度张量。主模型 41 片共 **134,778,731,872 字节**，约 134.78 GB / 125.52 GiB。另需文本编码器与音视频解码器。自定义格式，需下方补丁引擎。

| 项目 | 单次实测 |
| --- | --- |
| 硬件 | 单张 RTX 4090 48 GiB，Ryzen 9 9950X，系统识别 123.46 GiB 内存 |
| 规格 | 文生视频，848 × 480，16 步，12.5 fps，65 帧，双声道 44.1 kHz |
| 权重常驻 | 显存 39.522 GiB，锁页内存 86 GiB |
| 峰值 | PyTorch 显存 42.81 GiB，进程组内存 89.5 GiB，系统最低可用内存 6.13 GiB |
| 冷启动到出片 | 1,243.376 秒，含机械盘装载与校验 771.616 秒，一步预热等 30.158 秒 |
| 预热后 | 采样 407.205 秒，解码 3.366 秒，封装 0.677 秒，共 411.248 秒 |

采样到封装期间没观察到分片回读，进程仍有 2,170,880 字节物理读取。4bit 对照用另一种缓存策略，不能用两条片推断加速比。计时来自原实验脚本，整理后的命令未重跑整片。批量入口可列 1–3 项，尚未实测多条完整片。未验证 24 GiB 版、其他卡、多卡、图生视频、其他分辨率或操作系统。

## 安装和 CPU 核对

在 Linux x86-64、Python 3.12、Git、venv 下，从本项目根目录执行。权重、索引、同名 .sha256、配置和音频统计文件放在同一个目录。完整模型仓库可直接在根目录运行。若只拿到代码，请将[配套模型快照](https://huggingface.co/huangserva/MAGI-2-Q2/tree/main)放到 `model/`。安装了 hf 命令行的用户可先在代码根目录执行 `hf download huangserva/MAGI-2-Q2 --local-dir model`。所有命令使用 Bash。

```bash
export MODEL="$PWD"
if [ ! -f "$MODEL/model.safetensors.index.json" ]; then export MODEL="$PWD/model"; fi
python3 -I -m venv .venv
source .venv/bin/activate
python -I -m pip install --only-binary=:all: -r requirements-cpu.txt
git clone --no-checkout https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper.git upstream
git -C upstream checkout --detach 4ce06d8a6962b66ae15bd92aca74572e2e00354a
python -I prepare.py upstream
CUDA_VISIBLE_DEVICES="" python -I selftest.py "$MODEL"
```

也可用[同提交的源码归档](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/archive/4ce06d8a6962b66ae15bd92aca74572e2e00354a.tar.gz)解压为 `upstream/`，替代两条 Git 命令。`prepare.py` 核对上游后端逐文件 SHA-256，应用 `engine.patch`，加入 `engine/` 的模块，生成 `runtime/backend/`。只运行一次，保留上游许可。CPU 测试只需 NumPy，核对 41 片文件名与总长，再解码第 4 片的第 2 层全部 4,096 个专家，对照原压制端的 BF16 字节摘要。成功显示 `PASS`。验证完整下载可另运行 `(cd "$MODEL" && sha256sum -c SHA256SUMS)`，会读取整套模型。

## 单片与批量

在独占的 48 GiB 卡上运行，启动前系统可用内存至少 97 GiB。需要支持 CUDA 13.0 的驱动、cgroup v2 和可用的 systemd 用户管理器。脚本限制进程组内存为 94 GiB，禁用该组交换，不管理其他服务。预留主模型、约 18 GB 辅助权重、Python 环境和输出空间。以下继续使用上一节的终端。安装 GPU 依赖会将 NumPy 切换到出片环境版本。

```bash
python -I -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
python -I -m pip install -r requirements.txt
python upstream/download.py --components-only --text-encoder q4_k_m --models-dir "$PWD/components"
CUDA_VISIBLE_DEVICES="" python -I run.py --model "$MODEL" --plan
```

**单片运行命令**（默认夜市炒面，种子 42）

```bash
bash render.sh --model "$MODEL"
```

批量运行 `bash render.sh --model "$MODEL" --jobs batch.json`。每项可填 `prompt` 和 `seed`，省略时用夜市提示词和 42。先编码所有提示词，装载一次模型，预热一次，依次保存到 `outputs/时间戳/`。进程退出会释放模型。

辅助权重不随包分发，使用前请分别核对其条款。下载脚本只取文生视频所需文件。

| 用途 | 来源 | 放在 components/ 下 |
| --- | --- | --- |
| 文本编码 | [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | Qwen3.5-27B-Q4_K_M.gguf |
| 分词与模板 | [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9) | qwen35-tokenizer/ |
| 视频解码 | [MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) | turbo_vae/ |
| 音频解码 | [εar-VAE](https://huggingface.co/earlab/EAR_VAE/blob/main/pretrained_weight/ear_vae_44k.pyt) | ear_vae.pyt |
| 首帧编码，本例不用 | [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth) | Wan2.2_VAE.pth |

## 从 BF16 重做（可选）

使用现成模型可跳过。需另备并校验完整的 [MAGI-2 BF16](https://huggingface.co/sand-ai/MAGI-2) 与 [INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) 快照，分别放在 `bf16/` 和 `int4/`。需要额外输出空间约 135 GB，以及 nvcc 与 g++-12。仅在独占 GPU 环境执行。

```bash
nvcc -ccbin g++-12 -O3 -arch=sm_89 --shared -Xcompiler -fPIC -o quant/vit.so quant/viterbi.cu
python -I quant/pack.py --bf16 bf16 --int4 int4 --output rebuilt
```

输出目录须不存在。仅重做 2bit，无校准。发布脚本改用标准 safetensors 写入，文件头、张量顺序和摘要可能不同。已检查编译，尚未用整理后的压制入口重做全套。重做结果用于本地实验，分发还须补齐[许可和说明](CHANGES.md)。

## English

This unofficial modification based on MAGI-2 quantizes only the routed experts in 36 layers. Other tensors come from mesmertech INT4-ConvRot. The 41 shards total 134.78 GB. The clip above is the only full prompt tested. Left to right the comparison shows 4-bit, 2-bit and failed 1-bit frames. The noodles balloon during the toss and the framing changes. No 1-bit weights are provided.

The test system ran Linux with one 48 GiB RTX 4090 and 123.46 GiB system RAM. Peak PyTorch allocation was 42.81 GiB with 86 GiB pinned for weights. The 65-frame 848 × 480 run took 1,243.376 seconds from startup, including 771.616 seconds to load and verify. Sampling through muxing took 411.248 seconds. Other hardware, multi-clip performance and new prompts are unverified.

Run the Bash blocks above in order. Set MODEL to the snapshot directory. The first block builds the patched runtime and checks a full expert layer on CPU. The second installs GPU dependencies and downloads external components. Use the single-clip command or append `--jobs batch.json` for up to three jobs. The last block is optional repacking. See [changes and attribution](CHANGES.md), [license](LICENSE) and [notice](NOTICE).

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
