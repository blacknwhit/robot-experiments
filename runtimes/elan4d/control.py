"""Robot-only control attention. Motion gradients end at the controller input."""

import math
import torch
from torch import nn


WIDTH = 256
DEPTH = 18
ACTIONS = 50
EXPORTED = 813 + 6 * DEPTH
HORIZONS = (5, 10, 15, 20, 25, 30, 40, 50)


class ControlLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(1024, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH, bias=False)
        self.inject = nn.Linear(WIDTH, 1024, bias=False)
        nn.init.zeros_(self.inject.weight)

    def forward(self, expert_input, previous):
        # The original expert is accessible only through a detached source.
        h = self.down(expert_input.detach().float())
        z = h if previous is None else (previous + h) * math.sqrt(0.5)
        b, n, _ = z.shape
        q, k, v = self.qkv(self.norm(z.float())).view(b, n, 3, 4, 64).permute(2, 0, 3, 1, 4).unbind()
        att = (q @ k.transpose(-1, -2)).float().mul(0.125).softmax(-1).to(v.dtype)
        f = (att @ v).transpose(1, 2).reshape(b, n, WIDTH)
        c = z + self.mix(f)
        return c, self.inject(c)


def attach(policy, deploy=False):
    layers = policy.paligemma_with_expert.gemma_expert.model.layers
    assert len(layers) == DEPTH and not hasattr(policy, "motion_control")
    with torch.device("cpu"):
        policy.motion_control = nn.ModuleList(ControlLayer() for _ in layers).float()
    if deploy:
        # One resident batch-1 policy. A fresh state at every denoising call.
        from threading import local

        state = local()

        def hooks(i):
            def begin(module, args, result):
                if i == 0:
                    state.c = None
                state.c, state.add = policy.motion_control[i](result[0], state.c)

            def end(module, args, value):
                update = state.add.to(value.dtype)
                state.add = None
                if i == DEPTH - 1:
                    state.c = None
                return value + update

            return begin, end

        for i, layer in enumerate(layers):
            a, b = hooks(i)
            layer.input_layernorm.register_forward_hook(a)
            layer.self_attn.o_proj.register_forward_hook(b)


class TrackDecoder(nn.Module):
    """Point-conditioned decoder with a residual fusion MLP, removed on export."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.point = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64))
        self.ctrl = nn.Sequential(nn.Linear(WIDTH, 128), nn.SiLU(), nn.Linear(128, 128))
        self.fusion = nn.Sequential(nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 192))
        self.head = nn.Linear(192, 3)
        if base:
            self.chassis = nn.Sequential(nn.Linear(WIDTH, 128), nn.SiLU(), nn.Linear(128, 4))

    def forward(self, c, q0):
        if self.base:
            c = c[:, [i - 1 for i in HORIZONS]]
        b, n, _ = c.shape
        points = self.point(q0.float())[:, None].expand(-1, n, -1, -1)
        ctrl = self.ctrl(c.float())[:, :, None, :].expand(-1, -1, 4, -1)
        z = torch.cat((points, ctrl), -1)
        arm = self.head(z + self.fusion(z)).reshape(b, n, 12)
        if not self.base:
            return arm.float()
        return torch.cat((arm, self.chassis(c.float())), -1).float()
