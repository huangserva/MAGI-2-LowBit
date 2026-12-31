# MAGI-2 低比特版，基于 MAGI-2 / Low-bit builds based on MAGI-2

[![2bit 成片，点开看有声版](assets/nightmarket-q2.gif)](assets/nightmarket-q2.mp4)

**把 965 GB 的 MAGI-2 主模型压到 135 GB，一张 48 GB 显存的 4090 加 128 GB 内存就能出片，批量实测一次装载连出三条。** / MAGI-2 main weights reduced from 965 GB to 135 GB, running on one 48 GB RTX 4090 with 128 GB RAM.

**[▶ 播放我们的 2bit 成片（MP4，有声，5.20 秒）](assets/nightmarket-q2.mp4)**　·　AI 生成，非官方实验 / Unofficial, AI-generated sample

**仅限非商用，免费再分发。Non-commercial use only.** 下载或使用协议所涉材料即受 [MAGI Model Community License v1.0](LICENSE) 全文约束，包括第 III、IV、V.2、VI、VII 条及附件 1 的可接受使用政策、免责和责任限制。未经专项书面授权不得用模型或输出训练其他模型，非商用 MAGI 权重衍生例外见第 V.2 条。营利机构内部使用、引流变现和免费对外托管推理也须单独取得书面授权。下游接收者须遵守同等限制。详见[改动、来源与分发条件](CHANGES.md)及 [NOTICE](NOTICE)。

![同帧对照。左列 4bit，中列 2bit，右列 1bit。各行依次为第 0、14、20、30、46、62 帧](assets/nightmarket-4-2-1.jpg)

## 版本 / Versions

> **2bit 新权重已经上了[魔搭](https://modelscope.cn/models/servasyy/MAGI-2-Q2/files)，请直接用魔搭包里自带的代码。这里的代码和 Hugging Face 正在更新，今晚完成。** The new 2-bit weights are on [ModelScope](https://modelscope.cn/models/servasyy/MAGI-2-Q2/files). Please use the code included in that package. We’re updating this repository and Hugging Face and will finish tonight.

| 版本 | 主模型大小 | 状态 | 下载 |
| --- | --- | --- | --- |
| **2bit** | 134.78 GB | 已发布，能出片 / Released | [魔搭](https://modelscope.cn/models/servasyy/MAGI-2-Q2/files)（41 片齐全） · [Hugging Face](https://huggingface.co/huangserva/MAGI-2-Q2)（41 片齐全） |
| 1bit + 2bit 混合 | 118.67 GB | 实验中，出过一条正常短片 / Experimental | 未提供 / Not available |
| 1bit | 约 77 GB | 旧版整条花屏，正在改压法 / In progress | 未提供 / Not available |

本页下面的安装、命令和实测都是 2bit 版的。1bit 的进展和文件以后放在 [1bit/](1bit/README.md)。

左到右依次为 4bit、2bit、1bit。三版使用[同一提示词](nightmarket.txt)和种子 42，行号按第 0、14、20、30、46、62 帧取样。**2bit 能出片，但颠锅时面条会鼓成球**，厨师从画面偏右移到正中，外观和构图也变了。1bit 从头到尾只剩彩色斑纹，未提供权重。

> **Terms for all recipients.** The [full license](LICENSE), including Sections III–VII, Annex 1, disclaimers and limitations of liability, binds recipients. No commercial use of the model or outputs, including for-profit evaluation or free hosted inference, without a separate written license. No training or improving other AI models with the model or outputs without specific prior written authorization. The Section V.2 exception covers non-commercial MAGI-2 weight-based derivatives. Keep the same restrictions and notices when redistributing.

## 一条 5.2 秒的视频要跑多久？

**同样一条 2bit 视频，以前要等 7 分钟左右，现在差不多 3 分钟就能出片。**

我用一张 48 GB 显存的 RTX 4090 跑了夜市炒面、人脸近景说中文和中英文招牌。三条都是 848×480、65 帧（5.2 秒），每条跑满 16 步，种子都用 42。

| 2bit 引擎 | 每步用时 | 从开始采样到写完 MP4 |
| --- | --- | --- |
| 旧版 `legacy` | 夜市炒面约 25.5 秒 | 每条约 414 秒 |
| 默认档 `fast`，INT8 专家 + SageAttention 2++ | 三题共 48 步，平均 10.9 秒，最慢 11.0 秒 | 每条约 178 秒 |

这三条视频的出片速度约为旧版的 **2.3 倍**，不含装载和预热。用机械硬盘装载、校验模型还要约 745 秒。你要是想连出几条，用下面的批量命令，模型只用装一次。

这次 PyTorch 峰值显存占了 43.2 GiB，启动前系统可用内存至少要有 97 GiB。普通 24 GB 显存的 4090 没测过。

`fast` 用了 HmAI 的 INT8 专家计算和 SageAttention 的近似算法，画面不会和旧版逐像素一样。比如同样的提示词和种子，旧版里有两个人骑车从招牌前经过，新版里只有一个。视频、声音和文字都会经过近似计算，台词和口型也可能变。

**不装 SageAttention 也能跑，但会慢一些。** 程序会提示一次，自动换回标准注意力，专家仍用 INT8。这个组合只测过单层，还没测过整片。

想跑到每步 10.9 秒左右，请按下面的说明编译安装 SageAttention。想用跑过整片的旧版，加上 `--engine legacy` 就可以。

## 已经下过模型，怎么更新？

**135 GB 的模型不用重新下。** 如果你按本页说明装过旧版，先进入原来的代码目录，在 Bash 里执行下面这段命令。它会新建一个代码目录，沿用原来的环境、上游源码、模型和辅助组件。模型放在别处的话，先把 `MODEL` 设成那个目录的绝对路径。

```bash
export OLD="$PWD"
export MODEL="${MODEL:-$OLD}"
if [ ! -f "$MODEL/model.safetensors.index.json" ]; then export MODEL="$OLD/model"; fi
export NEW="$OLD/../MAGI-2-LowBit-fast"
bash -eu <<'UPDATE'
  test -f "$MODEL/model.safetensors.index.json"
  test -x "$OLD/.venv/bin/python"
  test -d "$OLD/components"
  test -d "$OLD/upstream/backend"
  git clone --branch main --depth 1 --filter=blob:none --sparse https://github.com/huangserva/MAGI-2-LowBit.git "$NEW"
  cd "$NEW"
  git sparse-checkout set engine licenses
  ln -s "$OLD/.venv" .venv
  ln -s "$OLD/components" components
  .venv/bin/python -I prepare.py "$OLD/upstream"
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -I run.py --model "$MODEL" --plan
UPDATE
if [ "$?" -eq 0 ]; then cd "$NEW" && source .venv/bin/activate; fi
```

看到 `ENGINE fast` 和显存、内存预算，就可以跳过下面的新装步骤，直接看「2bit 推理引擎选项」。旧目录要保留。

如果你只下了权重，还没装过引擎，按「安装和 CPU 核对」操作，跳过下载模型的命令就可以。

## 旧引擎的六条 2bit 短片实测

共五个题目、六条有声短片。每条设为 5 秒，实际为 65 帧、5.20 秒。前三题另用同一提示词、种子 42 和相同采样参数做了 4bit 对照。

| 题目 | 看见和听见的结果 |
| --- | --- |
| [人脸近景 · 中文对白](assets/face-zh-q2.mp4) | 两版都说对了“大家好，今天我们包饺子”。2bit 的开口、停顿、收嘴与声音大致同步，未逐音素打分。 |
| 双人打斗 | 踢腿、格挡和闪躲都能看清。快速踢腿时脚和前臂交叠发糊，4bit 也有拖影。 |
| [中英文招牌](assets/shop-signs-q2.mp4) | 两版的大字“和平饭店”和“BLUE CAFE”都对，门上小字看不清。提示词只要求一名骑车人，2bit 多出一人，4bit 为一人。 |
| 四人同框 | 人数和站位正确，三名男子长得很像，挥手时手指发糊。 |
| 夜市炒面 · 种子 42 和 43 | 两次颠锅时面条都整团拱起，很少散开。原始对照见页首。 |

这些结果只描述本次样片，不能据此估计成功率或把差异全部归因于量化。另一次实验用三个片段首帧衔接，拼成 14.72 秒打戏。该实验用了单独修改的推理程序，**本发布包没有首帧续拍入口**。

### 旧引擎批量命令的实际用时

旧版一次装载连出三条，从启动到写完一共用了 38 分 15 秒。进程组内存峰值 93.5 GiB，接近 94 GiB 上限。

## 旧引擎夜市炒面单片基线

这里的 2bit 只指 36 层路由专家。每层 16 头，每头 256 个专家。其余部分沿用 [mesmertech 的 INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)，含更高精度张量。主模型 41 片共 **134,778,731,872 字节**，约 134.78 GB / 125.52 GiB。另需文本编码器与音视频解码器。自定义格式，需下方补丁引擎。

| 项目 | 单次实测 |
| --- | --- |
| 硬件 | 单张 RTX 4090 48 GiB，Ryzen 9 9950X，系统识别 123.46 GiB 内存 |
| 规格 | 文生视频，848 × 480，16 步，12.5 fps，65 帧，双声道 44.1 kHz |
| 权重常驻 | 显存 39.522 GiB，锁页内存 86 GiB |
| 峰值 | PyTorch 显存 42.81 GiB，进程组内存 89.5 GiB，系统最低可用内存 6.13 GiB |
| 冷启动到出片 | 1,243.376 秒，含机械盘装载与校验 771.616 秒，一步预热等 30.158 秒 |
| 预热后 | 采样 407.205 秒，解码 3.366 秒，封装 0.677 秒，共 411.248 秒 |

上表来自原始单片脚本。该次采样到封装期间未观察到分片回读，进程仍有 2,170,880 字节物理读取。4bit 使用另一种缓存策略，不能直接从总用时推算加速比。未验证 24 GiB 版、其他显卡、多卡、其他分辨率或其他操作系统。

## 安装和 CPU 核对

在 Linux x86-64、Python 3.12、Git、venv 下，从本项目根目录执行。权重、索引、同名 .sha256、配置和音频统计文件放在同一个目录。完整模型仓库可直接在根目录运行。若只拿到代码，请将[配套模型快照](https://modelscope.cn/models/servasyy/MAGI-2-Q2/files)放到 `model/`。安装了魔搭命令行的用户可先在代码根目录执行 `modelscope download --model servasyy/MAGI-2-Q2 --local_dir model`。Hugging Face 的权重传齐后，也可用 `hf download huangserva/MAGI-2-Q2 --local-dir model`。所有命令使用 Bash。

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

如果你要用 SageAttention，请先按下方的编译说明安装，再执行这条命令。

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

## 2bit 推理引擎选项

默认使用 `fast`。同一批次共用一个档位，三档都用原来的 2bit 权重，都不跳步。

| 开关 | 专家与注意力 | 说明 |
| --- | --- | --- |
| `--engine legacy` | 原专家与原注意力 | 复现旧计算路径，无需 SageAttention |
| `--engine fast` | QTIP 行解码后按行重标定为 INT8，搭配 SageAttention 2++ | HmAI 两趟计算、稠密层与残差融合。可能改变画面和声音 |
| `--engine bf16` | QTIP 解码到 BF16 专家，搭配 SageAttention 2++ | 备用档。仍使用加速稠密层，存在数值差异 |

两个加速档的稠密投影只对视频使用 INT8，文字和音频保留 16 位。`bf16` 只切换专家精度，仍会尝试使用 SageAttention。

如果显卡架构不是 sm_89、扩展加载失败或自检没通过，程序也会提示一次，换回标准注意力。正式采样时遇到可恢复的 SageAttention 错误，会丢弃这一步的中间结果，用标准注意力从这一步的开头重算，后面也沿用标准注意力。

日志里出现 `SageAttention sm_89 active` 且后面没有回退提示，才说明用上了 SageAttention。

```bash
# 用旧引擎出一条
bash render.sh --model "$MODEL" --engine legacy
```

### 可选安装 SageAttention 2++（Linux，RTX 4090，sm_89）

本包不含 SageAttention 源码或二进制。先安装上述 GPU 环境并激活虚拟环境。需要与 PyTorch 匹配的 CUDA 13.x Toolkit、C++ 编译器和 binutils。将 CUDA 13 的 bin 目录放到 PATH 最前面。从[官方源码](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)取得以下固定提交，放入 `SageAttention-src/`。可以在联网机器下载源码再传到编译机。

```bash
git clone --no-checkout https://github.com/thu-ml/SageAttention.git SageAttention-src
git -C SageAttention-src checkout --detach eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
```

以下命令只用 CPU 编译并检查扩展链接的 CUDA 主版本。Toolkit 只有带版本号的运行库时，在临时目录补充链接名，不改系统文件。

```bash
(
  set -eu
  export CUDA_VISIBLE_DEVICES=""
  nvcc_path="$(command -v nvcc || true)"
  test -n "$nvcc_path" || { echo "未找到 nvcc，请把 CUDA 13 的 bin 目录放到 PATH 最前面。" >&2; exit 1; }
  export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$nvcc_path")")")"
  version=$("$CUDA_HOME/bin/nvcc" --version)
  printf '%s\n' "$version"
  major=$(printf '%s\n' "$version" | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p')
  test "$major" = 13 || { echo "需要 CUDA 13.x 的 nvcc，当前主版本为 ${major:-未知}。请先切换 Toolkit，尚未开始编译。" >&2; exit 1; }
  test -f "$CUDA_HOME/include/cuda_runtime.h"
  python -I -c 'import torch; assert torch.version.cuda and torch.version.cuda.split(".")[0]=="13", "请先安装 CUDA 13 版 PyTorch"'
  if test ! -e "$CUDA_HOME/lib64/libcudart.so" && test ! -e "$CUDA_HOME/lib/libcudart.so"; then
    test -f "$CUDA_HOME/lib/libcudart.so.13" || { echo "缺少 CUDA 13 运行库" >&2; exit 1; }
    linkdir=$(mktemp -d)
    trap 'rm -f "$linkdir/libcudart.so"; rmdir "$linkdir"' EXIT
    ln -s "$CUDA_HOME/lib/libcudart.so.13" "$linkdir/libcudart.so"
    export LDFLAGS="-L$linkdir ${LDFLAGS:-}"
  fi
  python -I -m pip install setuptools wheel packaging ninja
  export TORCH_CUDA_ARCH_LIST=8.9 EXT_PARALLEL=1 MAX_JOBS=2 NVCC_APPEND_FLAGS="--threads 1"
  python -I -m pip install --no-cache-dir --no-build-isolation --no-deps --force-reinstall ./SageAttention-src
  python -I -c 'import torch, sageattention.core as s; assert s.SM89_ENABLED and not torch.cuda.is_initialized(); print("sm_89 OK")'
  lib=$(python -I -c 'import torch, sageattention; from pathlib import Path; print(Path(sageattention.__file__).parent)')
  for so in "$lib"/_qattn_sm89*.so "$lib"/_qattn_sm80*.so "$lib"/_fused*.so; do
    deps=$(readelf -d "$so" | grep -F "Shared library: [libcudart.so.")
    printf '%s\n' "$deps"
    test "$(printf '%s\n' "$deps" | grep -Fc '[libcudart.so.13]')" = 1
    test "$(printf '%s\n' "$deps" | wc -l)" = 1
  done
)
```

以上检查只覆盖编译、导入和动态链接，不使用显卡。首次运行仍会用小张量检查输出和 softmax 归一化。切换 PyTorch 或 CUDA 版本后需要重新编译。参考 [SageAttention 源码](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)、[PyTorch 扩展构建](https://docs.pytorch.org/docs/stable/cpp_extension.html) 和 [NVCC 环境变量](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#nvcc-environment-variables)。

## 从 BF16 重做（可选）

使用现成模型可跳过。需另备并校验完整的 [MAGI-2 BF16](https://huggingface.co/sand-ai/MAGI-2) 与 [INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) 快照，分别放在 `bf16/` 和 `int4/`。需要额外输出空间约 135 GB，以及 nvcc 与 g++-12。仅在独占 GPU 环境执行。

```bash
nvcc -ccbin g++-12 -O3 -arch=sm_89 --shared -Xcompiler -fPIC -o quant/vit.so quant/viterbi.cu
python -I quant/pack.py --bf16 bf16 --int4 int4 --output rebuilt
```

输出目录须不存在。仅重做 2bit，无校准。发布脚本改用标准 safetensors 写入，文件头、张量顺序和摘要可能不同。已检查编译，尚未用整理后的压制入口重做全套。重做结果用于本地实验，分发还须补齐[许可和说明](CHANGES.md)。

## English

This unofficial modification based on MAGI-2 quantizes only the routed experts in 36 layers. Other tensors come from mesmertech INT4-ConvRot. The 41 shards total 134.78 GB. Left to right the comparison shows 4-bit, 2-bit and failed 1-bit frames. The noodles balloon during the toss and the framing changes. No 1-bit weights are provided yet. Work on 1-bit and mixed builds is tracked in [1bit/](1bit/README.md). The complete 2-bit weights are on both ModelScope and Hugging Face.

**A 5.2-second clip took about 178 seconds with the default `fast` engine, down from about 414 seconds with `legacy`.** That is about 2.3× the speed from the start of sampling to the finished MP4, excluding loading and warm-up.

On one 48 GB RTX 4090, we ran three prompts (noodles, Mandarin dialogue and bilingual signs) at 848×480, 65 frames, 16 steps each, seed 42. With INT8 experts and SageAttention 2++, the 48 steps averaged 10.9 seconds and the slowest took 11.0 seconds. The original engine averaged about 25.5 seconds per step on the noodle clip. Loading and verifying the weights from a mechanical drive took about 745 seconds. Peak PyTorch GPU memory was 43.2 GiB. You need at least 97 GiB of available system RAM before starting.

HmAI INT8 kernels and SageAttention use approximate arithmetic for video, audio and text. Even with the same seed, frames will not match pixel for pixel. The street scene had one cyclist instead of two. Dialogue and lip sync can also change.

**Already have the 135 GB model?** Run the update block under “已经下过模型，怎么更新？” from your old code directory. It checks out the code in a new directory and reuses your existing weights, virtual environment, upstream source and components. Keep the old directory. Set `MODEL` to an absolute path if your weights are stored elsewhere.

For the measured 10.9 seconds per step, build SageAttention using the CUDA 13.x instructions below the engine table. If it is missing, the GPU is not sm_89 or its self-check fails, the engine warns once and uses stock attention. INT8 experts with stock attention run more slowly and have only been tested on a single layer, not a full clip. A recoverable SageAttention failure restarts the entire current step with stock attention. Choose `--engine legacy` for the original engine tested on full clips, or `--engine bf16` for BF16 experts with accelerated dense layers and optional SageAttention.

The original engine ran on Linux with one 48 GiB RTX 4090 and 123.46 GiB system RAM. Peak PyTorch allocation was 42.81 GiB with 86 GiB pinned for weights. The 65-frame 848 × 480 run took 1,243.376 seconds from startup, including 771.616 seconds to load and verify. Sampling through muxing took 411.248 seconds. These timings describe the original single-clip run. Other hardware remains untested.

We tested the original engine on six 5.20-second clips across five prompts. The Mandarin close-up, two-person fight and bilingual signs also had matched 4-bit runs. Both versions spoke the line correctly, blurred fast kicks and rendered the two large signs but lost small lettering. The 2-bit street scene added a second cyclist. In the four-person shot, three men looked alike. Noodles rose in one clump with both seeds. A separate three-segment, 14.72-second fight used an experimental first-frame continuation workflow that is unavailable in this package.

The original engine took 38 min 15 s from startup to finish for a batch of three clips. Peak host memory for the process group was 93.5 GiB.

For a fresh install, start with the CPU setup block under “安装和 CPU 核对”. Set `MODEL` to the snapshot directory. Then install the GPU dependencies and download the external components under “单片与批量”. Use the single-clip command or append `--jobs batch.json` for up to three jobs. The last block is optional repacking. See [changes and attribution](CHANGES.md), [license](LICENSE) and [notice](NOTICE).

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
