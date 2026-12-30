"""MAGI-2 6、8 步外置适配器和按 hibalos 公式实现的 12 步阻尼 AB2。见 CHANGES.md。"""
from contextlib import contextmanager

import torch

@contextmanager
def bind(pipe, adapters):
    """仅在当前片的采样阶段挂载，注意力重试沿用，异常也要卸载。"""
    if hasattr(pipe, "dmd2"):
        raise RuntimeError("已有 DMD2 采样任务")
    pipe.dmd2 = adapters
    try:
        yield
    finally:
        del pipe.dmd2


class Integrator:
    """每条片单独持有速度历史。只在整步前向成功后更新。"""
    def __init__(self, steps):
        if steps != 12:
            raise ValueError("阻尼 AB2 只用于 12 步")
        self.steps = steps
        u = torch.linspace(1, 0, steps + 1, dtype=torch.float64, device="cpu")
        self.video = 7 * u / (1 + 6 * u)
        self.audio = 3 * u / (1 + 2 * u)
        self.history = {}

    def _advance(self, i, times, state, velocity, key):
        dt = float(times[i] - times[i + 1])
        last = i == self.steps - 1
        if i and not last:
            ratio = min(dt / float(times[i - 1] - times[i]), 1.2)
            effective = velocity + (velocity - self.history[key]) * (0.5 * ratio)
        else:
            effective = velocity
        state.sub_(effective * dt)
        if i < self.steps - 2:
            # 音画可能共用底层存储，单独复制需要的部分。
            self.history[key] = velocity.clone()
        else:
            self.history.pop(key, None)

    def update(self, i, video, audio, v, u):
        self._advance(i, self.video, video, v, "video")
        self._advance(i, self.audio, audio, u, "audio")
