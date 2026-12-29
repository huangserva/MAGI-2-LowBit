# 1bit 版 / 1-bit build

**还没发布，这里先留好位置。** / Not released yet. This folder is reserved for the 1-bit build.

| 版本 | 主模型大小 | 现在的情况 |
| --- | --- | --- |
| 混合版 | 118.67 GB | 36 层里 26 层用 2bit，10 层用 1bit。2026-12-29 出过一条 5.20 秒的夜市炒面，画面正常，没有花屏。只试了这一个题。 |
| 约 100 GB 混合版 | 约 100 GB | 正在改 1bit 的压法，还没有成片。 |
| 纯 1bit | 约 77 GB | 旧压法整条花屏，[对照图](../assets/nightmarket-4-2-1.jpg)最右边一列就是。新压法还在试，不保证能成。 |

能稳定出片以后，这里会放：

- 权重下载地址和校验清单
- 1bit 的压制程序和解码程序
- 运行命令、显存和内存占用
- 和 2bit 同题的对照片

现在能用的是 [2bit 版](../README.md)。许可和 2bit 版一样，仅限非商用，详见 [LICENSE](../LICENSE)。

**English.** A mixed build (26 layers at 2-bit, 10 at 1-bit, 118.67 GB) has rendered one clean 5.20-second clip. The earlier pure 1-bit build produced only noise. A new 1-bit codec is being tested. No 1-bit or mixed weights are available. Use the [2-bit release](../README.md) for now. The same non-commercial [license](../LICENSE) applies.
