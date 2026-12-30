"""Alissonerdx MAGI-2 DMD2 v3 g0042。仅供非商用，权重单独取得，见 CHANGES.md。"""
import hashlib
import json
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors.torch import load

from .magi2 import swiglu7

SIZE = 113_280_072
SHA256 = "585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091"
LAYERS = range(2, 38)
# 输入宽度、输出宽度，QKV 和 gate/up 沿用原排布。
TARGETS = {
    "attention.linear_qkv": (6144, 10240),
    "attention.linear_proj": (8192, 6144),
    "mlp.shared_gate_up_proj": (6144, 4096),
    "mlp.shared_down_proj": (2048, 6144),
}
CHUNK = 1024


class Delta(NamedTuple):
    a: torch.Tensor
    b: torch.Tensor

    def add(self, x, out):
        # alpha / rank = 1，强度 1。原坐标系，不能传已旋转或量化的输入。
        out.addmm_(F.linear(x, self.a), self.b.T)

    def gated(self, att, perm, gates):
        # att 是序列顺序，gate 是模态顺序。只保存低秩中间量，随后释放 att。
        low = att.new_empty(len(perm), self.a.shape[0])
        for rows, idx, g in zip(low.split(CHUNK), perm.split(CHUNK), gates.split(CHUNK)):
            x = att[idx].float().mul_(g[..., None]).flatten(1).bfloat16()
            torch.mm(x, self.a.T, out=rows)
        return low


class Adapter(NamedTuple):
    qkv: Delta
    proj: Delta
    gate: Delta
    down: Delta

    def validate(self, layer):
        for name, (width, height) in TARGETS.items():
            p = layer.get_submodule(name)
            if (p.num_modality != 1 or p.matrix.shape != (height, width)
                    or p.matrix.fmt != "convrot_w4a4" or not p.matrix.rotated):
                raise ValueError(f"DMD2 投影不匹配 {name}")

    def shared(self, x, pair, weight):
        # x 是原坐标的归一化行，可原地被最终输出覆盖。weight 已逆旋转。
        for rows, gu in zip(x.split(CHUNK), pair.split(CHUNK)):
            self.gate.add(rows, gu)
            h = swiglu7(gu)
            rows.copy_(F.linear(h.half(), weight))
            self.down.add(h.bfloat16(), rows)


def load_cpu(path):
    # 对同一份字节校验和反序列化，拒绝旧版同名文件，不保留 mmap。
    if not path.is_file():
        raise ValueError(f"找不到 Alissonerdx g0042 LoRA：{path}")
    if path.stat().st_size != SIZE:
        raise ValueError("需要去掉首尾四层的 g0042 新版，长度不符")
    with path.open("rb") as f:
        data = f.read(SIZE + 1)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("g0042 SHA-256 不符")
    length = int.from_bytes(data[:8], "little")
    meta = json.loads(data[8:8 + length])["__metadata__"]
    if (meta["version"], meta["gen_step"], meta["lora_rank"], meta["lora_alpha"],
            meta["dampen_variant"]) != ("v3", "42", "32", "32.0", "strip_all_L0_1_38_39"):
        raise ValueError("g0042 元数据不符")
    tensors = load(data)
    layers = {}
    for i in LAYERS:
        parts = []
        for name, (width, height) in TARGETS.items():
            key = f"block.layers.{i}.{name}.lora_"
            a, b = tensors.pop(key + "A"), tensors.pop(key + "B")
            if (a.shape != (32, width) or b.shape != (height, 32)
                    or any(t.dtype != torch.bfloat16 or not torch.isfinite(t).all() for t in (a, b))):
                raise ValueError(f"g0042 张量错误 {key}")
            parts.append(Delta(a, b))
        layers[i] = Adapter(*parts)
    if tensors:
        raise ValueError("意外的 g0042 键")
    return layers


def transfer(layers, device):
    return {i: Adapter(*(Delta(d.a.to(device), d.b.to(device)) for d in layer))
            for i, layer in layers.items()}
