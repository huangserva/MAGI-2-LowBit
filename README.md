# MAGI-2 低比特版 / Low-bit builds based on MAGI-2

**这次我把 MAGI-2 的 2bit 权重重新压了一遍。你看锅里的面条，之前一颠锅就鼓成了一个球，这次能看清师傅拿着筷子在锅里翻面了。**

原来 965 GB 的主模型，压完约 135 GB。我用的是一张 48 GB 显存的 RTX 4090，电脑内存 128 GB。

**下面这条 5.2 秒的炒面视频，从开始生成到写完文件，8 步用了 94.81 秒。**

I requantized MAGI-2 to 2 bits, bringing the main weights down to 135 GB. In this test, the noodles no longer balloon into a ball when the chef tosses them. On one RTX 4090 with 48 GB of VRAM and 128 GB of system RAM, the 5.2-second clip took 94.81 seconds from sampling to MP4 at eight steps with the external DMD2 adapter.

[![夜市炒面，新权重 8 步，点开看有声版](assets/nightmarket-q2.gif)](assets/nightmarket-q2-s8.mp4)

[夜市炒面，有声版](assets/nightmarket-q2-s8.mp4) · 新 2bit 权重，8 步，外置 DMD2 v3 g0042 补丁，848×480，12.5 fps，AI 生成，非官方实验。

![同一帧的炒面对比，上一排是旧权重，下一排是新权重，两版均为 8 步](assets/nightmarket-q2-s8-compare.jpg)

上面是旧权重，下面是新权重。两条都用[同一段提示词](nightmarket.txt)、种子 42 和 8 步。中间一列是 2.56 秒，锅里的区别最明显。

## 用新权重，做一条 5.2 秒的视频要多久？

我用上面这台机器跑了同一道炒面题。下面只算开始生成到写完 MP4 的时间。第一次从机械硬盘读取并校验模型，另外用了约 688 秒。要是一次出好几条，模型只用装一次。

| 步数 / Steps | 从开始采样到写完 MP4 / Sampling to MP4 | 需另下补丁 / External adapter required |
| --- | ---: | --- |
| 6 步 | 71.77 s | 要 / Yes |
| 8 步 | 94.81 s | 要 / Yes |
| 16 步（默认 / Default） | 182.77 s | 不用 / No |

**如果你想先看效果，可以用 6 步。如果画面里动作多，可以先试试 8 步。**

这两档用的是 Alissonerdx 的外置补丁，模型包里没有。请到[原作者仓库](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/DISTILL_LORAS.md)单独下载。下文有[用法和校验值](#可选的少步数长片与首帧续接)。

这组用的是 `fast` 档，锁定了 86 GiB 内存。普通 24 GB 显存的 4090 没测过。

还有一个不用补丁的 12 步选项，我还没用这套新权重实测过 12 步。

**77+ 常驻版提速**　单张 48 GB RTX 4090、128 GB 系统内存，夜市炒面、种子 42、848×480、65 帧、12.5 fps、8 步。全量注意力下，上次测试的原调度约 **12.39 秒/步**（校正分项计时开销的估算）。这次同窗重测上一版默认 **11.44 秒/步**，合并门控后约 **11.20 秒/步**（采样总时间除以 8）。本窗两条的音视频潜变量、封装前 RGB 和 PCM 逐位一致。速度与同机早先的 2bit 记录（11.30 秒/步）相当。2bit 未做同样优化，本轮未重测。以往样片里，77+ 整体画质略逊于 2bit。

77+ 短片常驻版默认用 4096/8 专家调度，并将门控计算和还原合为一次调用。加 `--no-fused-gate` 只关闭合并，保留上一版的 4096/8。加 `--expert-legacy` 同时关闭合并并退回 16384/1。低显存档和 Q1.5 不变。

[只看一半和原生 25 fps 用法](1bit/README.md#只看一半)。短片的 `--video-keep 50` 默认关闭，仅支持 77+ 常驻版的 8 步纯文生视频。筛选会改变细节和声音。此前的 65 帧样片里，招牌小字写坏了，还少了一个调料瓶。

同机 25 fps、130 帧、8 步的测试均未合并门控。只看一半从采样到 MP4 复测一次为 **188.72 秒**，上次为 206.16 秒，主要差在采样后的处理偶尔变慢（24.07 秒，本次 6.92 秒）。合并门控后的 130 帧全量和半量均未实拍。

**77G 一次生成 30 秒有声视频，25 fps，共 750 帧。** 单张 48 GiB RTX 4090、128 GB 系统内存，风暴灯塔从采样到写完 MP4 约 40 分钟。仅支持单条纯文生视频，848×480、8 步，启动前至少需要 **90 GiB 可用系统内存**。 [命令和实测详情](1bit/README.md#一次拍-30-秒)。使用 `--fps 25 --seconds 30`，默认只看一半，画面细节和声音可能变化。加 `--video-keep 100` 关闭筛选。实测期间进程读盘 135.48 MiB。

[下载风暴灯塔原片（12.6 MB）](https://huggingface.co/huangserva/MAGI-2-LowBit-77GB/resolve/main/lighthouse-30s.mp4)。提示词改编自 @johnAGI168。原片在几处换镜头时有几帧叠影，对外发布的展示片另做了转场修复。

## 版本 / Versions

| 版本 | 主模型大小 | 进展 | 下载 |
| --- | --- | --- | --- |
| **2bit** | 134.78 GB | 重新压制 / Requantized | [魔搭](https://modelscope.cn/models/servasyy/MAGI-2-Q2/files) · [Hugging Face](https://huggingface.co/huangserva/MAGI-2-Q2) |
| 1.5bit | 约 92 GB | 实验版 / Experimental | [魔搭](https://modelscope.cn/models/servasyy/MAGI-2-Q1.5/files) |
| [77+ 混合版](1bit/README.md) | 约 77 GB | 以 1bit 专家为主 / Mixed experts | [魔搭](https://modelscope.cn/models/servasyy/MAGI-2-LowBit-77GB) · [Hugging Face](https://huggingface.co/huangserva/MAGI-2-LowBit-77GB) |

77+ 和旧 1.5bit 的读端、内存计划、CPU 核对及 8 步用法见[混合版说明](1bit/README.md)。下文的安装方法、命令和用时都针对 2bit 版。除了主模型，你还要准备[文本编码器和音视频解码器](#安装和-cpu-核对)。

[77+ 低显存实验功能](LOW77.md)默认关闭。在 48 GB RTX 4090 上限到 12 GB，主权重常驻内存需要 **85 GiB 可用系统内存**，两条各约 105 秒，该档分片访问检查未通过。按步读盘需给 `low77_run.py` 加 `--disk`，装载前至少需要 **55 GiB 可用系统内存**。只把轮换的 20 片放在 NVMe 固态盘，夜市和人脸从采样到成片分别用了 **124.81 秒和 125.33 秒**，封装前画面和声音与不限额基线逐位一致。

读盘档持续读取约 2.2 GiB/s，渲染进程组含缓存峰值 53.002 GiB，整卡观测峰值 8.422 GiB。轮换分片须放在本地固态盘，机械盘（含 USB 机械盘）会被拒绝。不支持 USB 盘和 32 GB 系统内存。原生 12 GB 卡、64 GiB 内存整机及 24 GB 读盘档未测。

**仅限非商用，免费再分发。Non-commercial use only.** 下载或使用协议所涉材料即受 [MAGI Model Community License v1.0](LICENSE) 全文约束，包括第 III、IV、V.2、VI、VII 条及附件 1 的可接受使用政策、免责和责任限制。未经专项书面授权不得用模型或输出训练其他模型，非商用 MAGI 权重衍生例外见第 V.2 条。营利机构内部使用、引流变现和免费对外托管推理也须单独取得书面授权。下游接收者须遵守同等限制。详见[改动、来源与分发条件](CHANGES.md)及 [NOTICE](NOTICE)。

> **Terms for all recipients.** The [full license](LICENSE), including Sections III–VII, Annex 1, disclaimers and limitations of liability, binds recipients. No commercial use of the model or outputs, including for-profit evaluation or free hosted inference, without a separate written license. No training or improving other AI models with the model or outputs without specific prior written authorization. The Section V.2 exception covers non-commercial MAGI-2 weight-based derivatives. Keep the same restrictions and notices when redistributing.

## 旧权重实测

下面这张是以前做的对比，中间一列用的是[旧的 2bit 权重](assets/nightmarket-q2.mp4)。最右边是早期 1bit 试验，当时整条都是彩色斑纹。

![同帧对照。左列 4bit，中列 2bit，右列 1bit。各行依次为第 0、14、20、30、46、62 帧](assets/nightmarket-4-2-1.jpg)

从左到右依次是 4bit、旧 2bit 和早期 1bit。三条都用同一段炒面提示词和种子 42。

### 同样用旧权重，换引擎能快多少？

我用一张 48 GB 显存的 RTX 4090 跑了夜市炒面、人脸近景说中文和中英文招牌。三条都是 848×480、65 帧（5.2 秒），每条跑满 16 步，种子都用 42。

| 2bit 引擎 | 每步用时 | 从开始采样到写完 MP4 |
| --- | --- | --- |
| 旧版 `legacy` | 夜市炒面约 25.5 秒 | 每条约 414 秒 |
| 默认档 `fast`，INT8 专家 + SageAttention 2++ | 三题共 48 步，平均 10.9 秒，最慢 11.0 秒 | 每条约 178 秒 |

旧权重下，`fast` 的出片速度约为 `legacy` 的 2.3 倍，不含装载和预热。用机械硬盘装载、校验模型还要约 745 秒。你要是想连出几条，用下面的批量命令，模型只用装一次。

这次 PyTorch 峰值显存占了 43.2 GiB，启动前系统可用内存至少要有 97 GiB。

`fast` 用了 HmAI 的 INT8 专家计算和 SageAttention 的近似算法，画面也会有变化。比如同样的提示词和种子，用 `legacy` 有两个人骑车从招牌前经过，换成 `fast` 只有一个。视频、声音和文字都会经过近似计算，台词和口型也可能变。

**65 帧不装 SageAttention 也能跑，但会慢一些。** 程序会提示一次，自动换回标准注意力，专家仍用 INT8。这个组合只测过单层，还没测过整片。

想跑到每步 10.9 秒左右，请按下面的说明编译安装 SageAttention。想用跑过整片的旧版，加上 `--engine legacy` 就可以。

## 已经下过模型，怎么更新？

这次重新压了 36 层路由专家的 2bit 权重，还重新拟合了 304 组非专家 INT4 投影。网络结构没变，具体改动和来源见 [CHANGES.md](CHANGES.md)。用同一段提示词和种子，画面和声音也可能跟以前不一样。

**请把新版模型快照和配套代码放在新目录，保留原目录。** 仅更新推理代码不会改变原有权重。新版第 2 至 41 片均已更新，不能靠文件名和大小区分版本。不要混用旧分片、校验文件或旧版 `reference.json`。

下载时固定同一模型站的一个提交版本。分多次下载或断点续传时沿用这个版本，避免更新期间取到不同版本的分片。使用完整模型快照时，在快照根目录执行 `sha256sum -c SHA256SUMS`，然后按[安装和 CPU 核对](#安装和-cpu-核对)运行新版自检。若使用独立代码仓库，模型目录的 `SHA256SUMS` 校验模型快照，代码目录的同名文件仅校验代码包。复用本地辅助组件前，请核对路径与来源。编译所得的 `runtime/` 需由这版代码重新生成。

## 旧引擎的六条 2bit 短片实测

共五个题目、六条有声短片。每条设为 5 秒，实际为 65 帧、5.20 秒。前三题另用同一提示词、种子 42 和相同采样参数做了 4bit 对照。

| 题目 | 看见和听见的结果 |
| --- | --- |
| [人脸近景 · 中文对白](assets/face-zh-q2.mp4) | 两版都说对了“大家好，今天我们包饺子”。2bit 的开口、停顿、收嘴与声音大致同步，未逐音素打分。 |
| 双人打斗 | 踢腿、格挡和闪躲都能看清。快速踢腿时脚和前臂交叠发糊，4bit 也有拖影。 |
| [中英文招牌](assets/shop-signs-q2.mp4) | 两版的大字“和平饭店”和“BLUE CAFE”都对，门上小字看不清。提示词只要求一名骑车人，2bit 多出一人，4bit 为一人。 |
| 四人同框 | 人数和站位正确，三名男子长得很像，挥手时手指发糊。 |
| 夜市炒面 · 种子 42 和 43 | 两次颠锅时面条都整团拱起，很少散开。原始对照见上面的三档对比图。 |

这些结果只描述本次样片，不能据此估计成功率或把差异全部归因于量化。另一次实验用三个片段首帧衔接，拼成 14.72 秒打戏。该实验用了单独修改的推理程序。本版的续接用法见下方「可选的少步数、长片与首帧续接」。

### 旧引擎批量命令的实际用时

旧版一次装载连出三条，从启动到写完一共用了 38 分 15 秒。进程组内存峰值 93.5 GiB，接近 94 GiB 上限。

## 旧引擎夜市炒面单片基线

这次基线的 2bit 只指 36 层路由专家。每层 16 头，每头 256 个专家。其余部分沿用 [mesmertech 的 INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot)，含更高精度张量。主模型 41 片共 **134,778,731,872 字节**，约 134.78 GB / 125.52 GiB。另需文本编码器与音视频解码器。自定义格式，需下方补丁引擎。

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

在 Linux x86-64、Python 3.12、Git、venv 下，从本项目根目录执行。权重、索引、同名 .sha256、配置和音频统计文件放在同一个目录。完整模型仓库可直接在根目录运行。若只拿到代码，请将[配套模型快照](https://modelscope.cn/models/servasyy/MAGI-2-Q2/files)放到 `model/`。安装了魔搭命令行的用户可先在代码根目录执行 `modelscope download --model servasyy/MAGI-2-Q2 --local_dir model`。也可以用 `hf download huangserva/MAGI-2-Q2 --local-dir model`。所有命令使用 Bash。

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

也可用[同提交的源码归档](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/archive/4ce06d8a6962b66ae15bd92aca74572e2e00354a.tar.gz)解压为 `upstream/`，替代两条 Git 命令。`prepare.py` 核对上游后端逐文件 SHA-256，应用 `engine.patch`，加入 `engine/` 的模块，生成 `runtime/backend/`。只运行一次，保留上游许可。CPU 测试只需 NumPy，核对 41 片文件名与总长，再解码第 4 片的第 2 层全部 4,096 个专家，对照此次重新压制后解码的 BF16 字节摘要。成功显示 `PASS`。验证完整下载可另运行 `(cd "$MODEL" && sha256sum -c SHA256SUMS)`，会读取整套模型。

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
| 首帧或续接时另备 | [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth) | Wan2.2_VAE.pth |

## 可选的少步数、长片与首帧续接

原命令保持 16 步、65 帧、种子 42。下列参数使用 `fast` 引擎。[77+ 和旧 Q1.5 混合版](1bit/README.md)也可用 65 帧、12.5 fps 的 8 步命令。77+ 新增 25 fps 的 130 帧纯文生视频。下表的长片档仅支持 2bit。整批共用 `--frames` 和 `--fps`，默认 12.5 fps，画面 848×480，声音 44.1 kHz 双声道。

| 步数 / Steps | 算法 / Sampler | 首帧和续接 / First frame and continuation |
| --- | --- | --- |
| `--steps 16` | 原 Euler，无需 LoRA | 支持 |
| `--steps 12` | 阻尼 AB2，无需训练或 LoRA | 仅纯文生视频 |
| `--steps 8` | Euler，视频偏移 7、音频偏移 3，需外置 DMD2 v3 | 支持 |
| `--steps 6` | Euler，视频偏移 7、音频偏移 3，需外置 DMD2 v3 | 支持 |

我实测的一组打斗画面里 8 步在贴身快打处更清楚，其他地方差别小，先用自己的画面试。求快用 6 步。2bit 的 6 步和 8 步均可选 12.5 或 25 fps、首帧与续接。**8 步实测过 12.5 fps 的 65 帧和 25 fps 的 150 帧。65 帧的 8 步已实测手动和自动换种续接。189 帧和 186 帧的 8 步仍待真机验证。**

**6 步和 8 步用的 LoRA 是 Alissonerdx 的半成品（WIP），仅限非商用。** 请先阅读[作者说明](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/DISTILL_LORAS.md)和 [MAGI Model Community License Agreement v1.0](LICENSE)，自行从作者处[下载新版 g0042](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/3afa2286ca8a317aace2a14b88fdacdad0d9930d/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors)，存放在仓库外。程序不下载、不分发、不合并到主权重，拒绝同名旧版。文件为 113,280,072 字节，SHA-256 为 `585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091`。

| 2bit 帧数 / 帧率 | 时长 | 启动前系统可用内存 | 权重及缓冲布局 |
| --- | --- | --- | --- |
| 65 / 12.5（默认） | 5.20 秒 | 至少 97 GiB | 约 39.52 GiB 显存、86 GiB 锁页内存 |
| 189 / 12.5 | 15.12 秒 | 至少 93 GiB | 约 29.52 GiB 显存、82 GiB 锁页内存（含两个预取槽），每步从固态盘读取约 16 GiB |
| 150 / 25 | 6.00 秒 | 至少 93 GiB | 同 189 帧 |
| 186 / 25 | 7.44 秒 | 至少 93 GiB | 同 189 帧 |

`--fps 25` 默认为 150 帧，可加 `--frames 186`。模型在 25 fps 时间轴上采样，音频每声道分别截取 264600、328104 个样本。沿用 [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 上游解码流程，149 或 185 帧后复制末帧一次，不插帧、不加速。续接剪辑注意这张重复帧。LoRA 作者没有说明训练帧率。

189 帧和两个 25 fps 档均要求将模型放在支持 Linux `O_DIRECT` 的本地固态盘，并按下节安装 sm_89 的 SageAttention 2++。首次装载校验全部分片，之后按步预取 16 个专家下行投影并重新核对 SHA-256。日志 `SSD_STEP` 记录实际读取字节、读取含校验时间和等待时间。新增入口会在装载前为工作区和至少 1.5 GiB 显存余量做预算，运行期间系统可用内存低于 5.2 GiB 会退出。

**旧权重的长片用时。** 下表用旧权重和试验版引擎跑了 6 步，只用过一台 48 GB 显存的 RTX 4090。每条从开始采样计到 MP4 写完，不含装载校验、首帧和文本编码、预热。整卡约每 50 毫秒采样，可能漏掉瞬时峰值。

| 帧数 / 帧率 | 条数 | 每条平均用时 | 每步用时 | 整卡实测最高值 |
| --- | ---: | ---: | ---: | ---: |
| 189 / 12.5 | 8 | 261 秒 | 各片均值 40.8 至 42.6 秒 | 40.8 GiB |
| 150 / 25 | 4 | 189.55 秒 | 平均 30.27 秒 | 38.88 GiB |
| 186 / 25 | 2 | 249.82 秒 | 平均 39.94 秒 | 40.42 GiB |

189 帧两轮装载校验约 120 至 183 秒，预热约 48 至 51 秒。25 fps 两次有效装载约 122 和 227 秒。**25 fps 的 12 步尚未验证。** 快动作会糊，续接可能出现色调变重、纹理丢失。一次 25 fps 试验中，掀翻的桌子在片尾自行复原。建议检查尾部再决定续接位置。

**旧权重的 6 步和 8 步对比。** 另一组动作片段使用同一台机器和试验版引擎，848×480、25 fps，种子 42。同段固定首帧、提示词、2bit 权重和 v3 g0042 强度 1.0。六条各跑一次，两档从采样到落盘分别合计 925.41 秒和 1213.01 秒，8 步多用约 31%。表内其余帧数只用于实验，2bit 命令在 25 fps 下只接受 150 或 186 帧。

| 片段 | 帧数 | 时长（秒） | 6 步用时（秒） | 8 步用时（秒） |
| --- | ---: | ---: | ---: | ---: |
| 1 | 150 | 6.00 | 188.58 | 249.91 |
| 2 | 126 | 5.04 | 155.10 | 199.57 |
| 3 | 134 | 5.36 | 163.10 | 213.22 |
| 4 | 118 | 4.72 | 140.72 | 185.04 |
| 5 | 138 | 5.52 | 168.90 | 222.54 |
| 6 | 94 | 3.76 | 109.01 | 142.73 |


### 先检查，再运行

12 步单片可直接运行 `bash render.sh --model "$MODEL" --steps 12`。带首帧或续接要另备上表中的 `components/Wan2.2_VAE.pth`。首帧用 848×480 或 1664×936 单帧 PNG，程序在 CPU 上居中裁切、缩放并编码。以下例子把两段写进 `story.json`，首图路径相对清单目录。启动清单及首帧 PNG 须为普通文件，均不接受符号链接。

```json
[
  {"prompt":"茶楼里两人拉开架势。","seed":42,"first_frame":"open.png"},
  {"prompt":"两人交手后收势，镜头拉远。","previous":true}
]
```

```bash
LORA="$HOME/models/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
opts=(--model "$MODEL" --steps 6 --dmd2 "$LORA" --frames 189 --jobs story.json)
CUDA_VISIBLE_DEVICES="" python -I run.py "${opts[@]}" --plan
bash render.sh "${opts[@]}" --inbox inbox --idle-seconds 120
```

要一次生成 6 秒原生 25 fps，把上例的 `--frames 189` 换成 `--fps 25 --frames 150`。

`--plan` 在 CPU 核对清单、首图、LoRA、实际分词长度、分片布局和长片直接读取能力，打印内存预算。正式启动时另查实际内存、显存和长片注意力扩展。每条文本编码最多 4096 个位置，音视频和文本合计最多 80500 个位置。只传 `--jobs` 时沿用原入口，清单仅接受 `prompt` 和 `seed`。要用 `steps`、`first_frame` 或 `previous`，请加 `--steps 16` 启用多段入口，单条的 `steps` 会覆盖命令行默认值。例如清单含 `{"steps":8}` 时可传 `--steps 16 --dmd2 "$LORA"`。若要在本批次或运行时追加的任务中使用 6 或 8 步，须在启动时传入 `--dmd2`，并让首批任务至少包含一条 6 或 8 步任务。两档可以混排，12 和 16 步不挂补丁。

也可以用 `--first-frame open.png` 指定第一条的首图，用 `--chain` 让后续所有片段续接。不要与同一条的首图字段重复指定。新增入口在每条 MP4 旁保留封装前的 RGB 末帧 `.last.png` 和审计记录 `.json`。续接时把这张无损 PNG 编码为下一段的首帧条件，每步固定该潜变量。各段分别输出，声音独立生成。

### 接着上一段拍，为什么要换种子？

**要接着上一段拍，你在清单里写上 `"previous": true`，种子留空就行，程序会自动换一个。**

我试过让师傅炒完面，再把面盛到碗里。前后两段都用 42，碗都端起来了，最后 8 帧又跳回去挑面，颜色也一下子变得很重。上一段的最后一帧拿来做下一段的开头，再用同一个种子，两段里相同位置的随机噪声可能把动作带回去。

换成 42 接 43，这次师傅就把碗递过来了。用新权重跑 65 帧、8 步，我试了同一批接着拍，也试了另开一次读取上一段的 `.last.png`，程序两次都从 42 换到了 43。换种子也会改变动作和声音，剪之前还是要看一下接缝和片尾。

如果你自己填的种子和同一条续接链里用过的重复了，程序会提醒你并换掉。想照原样重跑，可以在上面的命令里加 `--force-same-seed`。实际用了哪个种子，看片名和 `seed-audit.jsonl` 就知道了。独立文生视频不受影响。

<details>
<summary>怎么判断要不要换种子？</summary>

- 同批使用 `previous`、`--chain` 或与本批已完成片段末帧 RGB 字节相同的 PNG，省略种子时，从最近来源的实际种子加一开始，跳过整条续接链用过的种子。上例第二段通常会用 43。手填祖先用过的种子也会提醒并改号。
- 所有首图在正式采样前都做同样的 CPU 检查，包括新进程从磁盘读回的 `.last.png`。计算首图潜变量与每一格初始噪声的皮尔逊相关系数。最大绝对值达到 0.025 时会提醒，按无符号 64 位逐一递增，跳过链中已用种子，至多检查 16 个替代种子。仍找不到低相关值时终止。手填和省略种子都执行这条规则。未匹配到同批来源的外图默认从 42 或手填值开始。
- 每格有 76320 个数。独立高斯噪声下相关系数标准差约 0.00362。用一张真实尾图对照 200 个其他种子，每个扫 48 格，最大绝对值为 0.014。同种子、同长度的两张尾图分别达到 0.186 和 0.111。0.025 约为 6.9 倍标准差，用于识别相关噪声，不能据此预测成片是否一定会回跳。
- 需要照用清单种子时，在多段入口加 `--force-same-seed`，仍会提醒，未填值照用 42。此开关不能单独传。`--plan` 只列请求值。正式运行在 `seed-audit.jsonl` 记录请求和实际种子、同批来源与祖先种子、换种规则、换种前后相关系数峰值及格号。输出文件名用实际种子。独立文生任务不换种。

这两次自动换种试验用了 82 GiB 锁页内存，按步从固态盘读入部分权重。详见[回归记录](REGRESSION.md)。

</details>

### 运行中追加

`--inbox` 请使用私有目录，不要使用共享位置。程序新建目录时使用 0700 权限。已有目录须为空、归当前用户所有，组和其他用户不可写。清单和 PNG 须为普通文件，不接受符号链接。等程序建好目录后，在同一工作目录另开终端，先写临时文件，再原子改名。示例会接着上一段生成，复用已装载的主模型。

```bash
printf '%s\n' '[{"prompt":"两人抱拳道别。","previous":true}]' > inbox/001.part
mv inbox/001.part inbox/001.json
```

启动清单处理完后，按三位数字文件名顺序接收后续清单。追加首图须先放入收件目录，清单只写文件名。每个清单先整批校验，处理期间标为 `.running`，写完改为 `.done`，输入错误改为 `.rejected` 并打印原因。总计最多 10 条。队列耗尽默认等 30 秒，可设 1 至 3600 秒。创建 `inbox/stop` 可在当前清单结束后停止接收。

如果进程中断，`.running` 表示该清单可能只完成了一部分。`.tmp` 和 `.last.part` 是未提交的 MP4、尾帧临时文件。程序会在普通写出异常时清理临时文件，强制退出或目录不可写时可能留下它们。确认进程已退出后，先核对已写完的 MP4 和尾帧，再把未完成的条目放入新清单，使用新的输出目录和收件目录。程序不会自动续跑。跨进程续接请将上一段的 `.last.png` 填入新清单的 `first_frame`。同批祖先记录不会跨进程继承，相关性检查仍生效。

## 2bit 推理引擎选项

默认使用 `fast`。同一批次共用一个档位，三档都读取同一份 2bit 权重。不传新参数时均为 16 步，新增采样档仅限 fast。

| 开关 | 专家与注意力 | 说明 |
| --- | --- | --- |
| `--engine legacy` | 原专家与原注意力 | 复现旧计算路径，无需 SageAttention |
| `--engine fast` | QTIP 行解码后按行重标定为 INT8，搭配 SageAttention 2++ | HmAI 两趟计算、稠密层与残差融合。可能改变画面和声音 |
| `--engine bf16` | QTIP 解码到 BF16 专家，搭配 SageAttention 2++ | 备用档。仍使用加速稠密层，存在数值差异 |

两个加速档的稠密投影只对视频使用 INT8，文字和音频保留 16 位。`bf16` 只切换专家精度，仍会尝试使用 SageAttention。

以下回退仅适用于 65 帧全量注意力。189 帧、25 fps 和启用视频筛选时遇到扩展不可用或出错会终止。如果显卡架构不是 sm_89、扩展加载失败或自检没通过，程序也会提示一次，换回标准注意力。正式采样时遇到可恢复的 SageAttention 错误，会丢弃这一步的中间结果，用标准注意力从这一步的开头重算，后面也沿用标准注意力。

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

## 从 BF16 重做旧版基线（可选）

本节脚本仅重做旧版无校准基线，不包含新版专家反馈和非专家重拟合流程，不能重建新版分片或匹配新版摘要。使用现成模型可跳过。需另备并校验完整的 [MAGI-2 BF16](https://huggingface.co/sand-ai/MAGI-2) 与 [INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) 快照，分别放在 `bf16/` 和 `int4/`。需要额外输出空间约 135 GB，以及 nvcc 与 g++-12。仅在独占 GPU 环境执行。

```bash
nvcc -ccbin g++-12 -O3 -arch=sm_89 --shared -Xcompiler -fPIC -o quant/vit.so quant/viterbi.cu
python -I quant/pack.py --bf16 bf16 --int4 int4 --output rebuilt
```

输出目录须不存在。仅重做 2bit，无校准。发布脚本改用标准 safetensors 写入，文件头、张量顺序和摘要可能不同。已检查编译，尚未用整理后的压制入口重做全套。重做结果用于本地实验，分发还须补齐[许可和说明](CHANGES.md)。

## English

This unofficial MAGI-2 update requantizes both routed expert projections across 36 layers at two bits and refits 304 non-expert INT4 projection groups based on mesmertech INT4-ConvRot. The new 5.2-second noodle sample used eight steps and the external DMD2 v3 g0042 adapter. It took 94.81 seconds from sampling to MP4 on a 48 GB RTX 4090 with 128 GB system RAM. The first comparison shows the old weights above the new ones. Long-clip timings use earlier weights and experimental engines. The 41 shards total 134.78 GB. Left to right the older three-column comparison shows 4-bit, 2-bit and failed 1-bit frames. The noodles balloon during the toss and the framing changes. The [mixed reader](1bit/README.md) supports 77+ and Q1.5 snapshots. This repository contains no 77+ weights. The [92 GB experimental 1.5-bit model](https://modelscope.cn/models/servasyy/MAGI-2-Q1.5/files) is available on ModelScope. The complete 2-bit weights are on both ModelScope and Hugging Face. Pin a single repository revision for all downloads and retries, use a new directory and verify the entire snapshot against its SHA256SUMS.

**[Resident 77+](1bit/README.md#只看一半), non-commercial use only.** Short resident 77+ clips use 4096/8 expert scheduling with fused gates. Use `--no-fused-gate` to keep 4096/8 with separate kernels or `--expert-legacy` for the original 16384/1 schedule with separate kernels. Low-memory mode and Q1.5 are unchanged.

On one 48 GB RTX 4090 with 128 GB RAM, the 848×480 night market clip used 65 frames at 12.5 fps, seed 42 and eight steps. An earlier run put the original schedule at 12.39 s/step after adjusting for profiling overhead. In a new session, sampling time divided by eight was 11.44 s/step for the previous default and about 11.20 s/step with fusion. Both used full attention. Video and audio latents, raw RGB and PCM matched bit for bit. Speed was comparable to an earlier 2-bit result of 11.30 s/step on the same machine. The 2-bit engine did not receive these changes or a new benchmark. Earlier samples showed slightly lower overall quality with 77+.

For short clips, `--video-keep 50` is off by default and limited to eight-step text-to-video. In an earlier 65-frame sample, small text was garbled, a bottle disappeared and the audio changed. The 130-frame tests at 25 fps and eight steps used separate gate kernels. A single repeat with video selection took **188.72 s** from sampling to MP4. The previous run took 206.16 s, mostly because post-sampling work took 24.07 s then and 6.92 s on the repeat. Neither 130-frame mode has been filmed with fused gates.

**One 30-second clip at 25 fps (750 frames).** The 77 GB model rendered [this unedited lighthouse clip](https://huggingface.co/huangserva/MAGI-2-LowBit-77GB/resolve/main/lighthouse-30s.mp4) in 39 min 52 s from sampling to MP4, excluding loading. The prompt was adapted from @johnAGI168. A few frames overlap at scene changes. The separately published showcase had those transitions corrected.

Only one 848×480 text-only job at eight steps is supported on a single 48 GiB RTX 4090. Start with at least 90 GiB of available RAM. This run on a 128 GB host peaked at 39.762 GiB of sampled board usage. Available RAM fell to 16.840 GiB. The process read 135.48 MiB from storage. Use `--fps 25 --seconds 30` with the external DMD2 v3 g0042 adapter and sm_89 SageAttention 2++. The default 50% video selection can alter detail and sound. Add `--video-keep 100` for full attention. See the [30-second guide](1bit/README.md#一次拍-30-秒).

**[Experimental 77+ low-memory mode](LOW77.md).** On a 48 GB RTX 4090 capped at 12 GB, the RAM profile required 85 GiB available before loading and took about 105 s per clip. It failed the shard access check. Disk mode is off by default. Adding `--disk` to `low77_run.py` lowers the requirement to 55 GiB. With only the 20 rotating shards on NVMe, the night market and face clips took 124.81 s and 125.33 s from sampling to MP4. Raw RGB and PCM matched the uncapped reference bit for bit. Sustained reads averaged about 2.2 GiB/s. The render cgroup peaked at 53.002 GiB including file cache. Peak sampled board usage was 8.422 GiB. Rotational drives, including USB hard disks, are rejected for streaming. USB drives and 32 GB RAM systems are unsupported. Native 12 GB cards, a 64 GiB host and the 24 GB disk profile remain untested.

**With the earlier weights, a 5.2-second clip took about 178 seconds with the default `fast` engine, down from about 414 seconds with `legacy`.** That is about 2.3× the speed from the start of sampling to the finished MP4, excluding loading and warm-up.

On one 48 GB RTX 4090, we ran three prompts (noodles, Mandarin dialogue and bilingual signs) at 848×480, 65 frames, 16 steps each, seed 42. With INT8 experts and SageAttention 2++, the 48 steps averaged 10.9 seconds and the slowest took 11.0 seconds. The original engine averaged about 25.5 seconds per step on the noodle clip. Loading and verifying the weights from a mechanical drive took about 745 seconds. Peak PyTorch GPU memory was 43.2 GiB. You need at least 97 GiB of available system RAM before starting.

**Optional Q2 fast modes.** The default is 16 steps at 12.5 fps. Use `--steps 12` for text-only sampling without an adapter. In one fight test, `--steps 8 --dmd2 PATH` made close-range strikes clearer, with little difference elsewhere. Try your own footage. For faster previews use `--steps 6 --dmd2 PATH`. Eight steps have been tested at 65 frames (12.5 fps) and 150 frames (25 fps) among the supported lengths. Manual and automatic seed changes were tested on 65-frame eight-step continuations. Eight steps at 189 or 186 frames and 12 steps at 25 fps remain untested. For six or eight steps, obtain [Alissonerdx’s external DMD2 v3 g0042](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/3afa2286ca8a317aace2a14b88fdacdad0d9930d/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) separately. This work in progress is for non-commercial use under the [MAGI Model Community License Agreement v1.0](LICENSE). We do not redistribute it. Check for 113,280,072 bytes and SHA-256 `585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091`. The [author](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/DISTILL_LORAS.md) does not specify the training frame rate.

`--frames 189` at 12.5 fps and `--fps 25` with 150 or 186 frames require at least 93 GiB of available system RAM, a local SSD supporting Linux `O_DIRECT` (about 16 GiB read per step) and SageAttention 2++ on sm_89. At 25 fps the decoder repeats the final frame once. On a single 48 GB RTX 4090, six-step prototypes averaged 261, 190 and 250 seconds respectively from sampling to MP4, with sampled board peaks of 40.8, 38.9 and 40.4 GiB. Fast motion may blur and scene continuity may fail. The requantized 65-frame noodle test with 86 GiB pinned took 71.77, 94.81 and 182.77 seconds at 6, 8 and 16 steps respectively. This layout still needs a 12-step hardware test.

**Continuation seeds.** In a batch, `previous`, `--chain` and exact RGB copies of completed tails skip seeds used by their ancestors. Omitting a seed starts the search at the most recent source seed plus one. All first images, including a `.last.png` from a different run, are checked against every noise grid. A peak absolute Pearson correlation of 0.025 or more triggers a warning and a search for a lower-correlation seed, even for an explicit seed. The search tries up to 16 alternatives. Use `--force-same-seed` with the extended options to keep the requested value (default 42) despite warnings. The output file name uses the effective seed. `seed-audit.jsonl` records both seeds, the rule and peak correlations. Independent text-only jobs are unchanged. On a 48 GB RTX 4090, both an in-batch continuation and a tail PNG from an earlier run switched from 42 to 43 automatically. Neither 65-frame test showed a jump back or oversaturation in the final eight frames.

HmAI INT8 kernels and SageAttention use approximate arithmetic for video, audio and text. Even with the same seed, frames will not match pixel for pixel. The street scene had one cyclist instead of two. Dialogue and lip sync can also change.

**Already have the 135 GB model?** Download a fresh matching snapshot in a new directory. Shards 2 through 41 changed without changing size. Verify the new manifest and run the matching CPU self-test. Updating the code alone leaves the old weights in place. The optional packing scripts reproduce only the older baseline.


For 65 frames at the measured 10.9 seconds per step, build SageAttention using the CUDA 13.x instructions below the engine table. If it is missing, the GPU is not sm_89 or its self-check fails, the engine warns once and uses stock attention. INT8 experts with stock attention run more slowly and have only been tested on a single layer, not a full clip. A recoverable SageAttention failure restarts the entire current step with stock attention. Choose `--engine legacy` for the original engine tested on full clips, or `--engine bf16` for BF16 experts with accelerated dense layers and optional SageAttention.

The original engine ran on Linux with one 48 GiB RTX 4090 and 123.46 GiB system RAM. Peak PyTorch allocation was 42.81 GiB with 86 GiB pinned for weights. The 65-frame 848 × 480 run took 1,243.376 seconds from startup, including 771.616 seconds to load and verify. Sampling through muxing took 411.248 seconds. These timings describe the original single-clip run. Other hardware remains untested.

We tested the original engine on six 5.20-second clips across five prompts. The Mandarin close-up, two-person fight and bilingual signs also had matched 4-bit runs. Both versions spoke the line correctly, blurred fast kicks and rendered the two large signs but lost small lettering. The 2-bit street scene added a second cyclist. In the four-person shot, three men looked alike. Noodles rose in one clump with both seeds. A separate three-segment, 14.72-second fight used an experimental first-frame continuation workflow. The optional fast path now accepts a PNG or the lossless last frame of the preceding clip.

The original engine took 38 min 15 s from startup to finish for a batch of three clips. Peak host memory for the process group was 93.5 GiB.

For a fresh install, start with the CPU setup block under “安装和 CPU 核对”. Set `MODEL` to the snapshot directory. Then install the GPU dependencies and download the external components under “单片与批量”. Use the single-clip command or append `--jobs batch.json` for up to three jobs. The last block is optional repacking. See [changes and attribution](CHANGES.md), [license](LICENSE) and [notice](NOTICE).

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
