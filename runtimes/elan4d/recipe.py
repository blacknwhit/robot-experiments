"""Per-image domain randomization and matched parameter groups for Human300."""

import math
import torch
from torch.nn import functional as F

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
GROUPS = ("vision", "vlm", "expert", "trajectory")


def group(name):
    k = name.removeprefix("policy_model.")
    if k.startswith("paligemma_with_expert.paligemma."):
        if "vision_tower." in k or "multi_modal_projector." in k:
            return "vision"
        if "language_model." in k or "lm_head." in k:
            return "vlm"
    if k.startswith(
        (
            "paligemma_with_expert.gemma_expert.",
            "action_in_proj.",
            "action_out_proj.",
            "time_mlp_in.",
            "time_mlp_out.",
        )
    ):
        return "expert"
    if k.startswith(("motion_control.", "motion_decoder.")):
        return "trajectory"
    raise ValueError(name)


def optimizer(m, c):
    groups = {k: [] for k in GROUPS}
    for k, p in m.named_parameters():
        if p.requires_grad:
            if p.dtype != torch.float32:
                raise ValueError("Adam master must be FP32")
            groups[group(k)].append(p)
    params = [
        dict(name=n, params=groups[n], lr=lr) for n, lr in zip(GROUPS, c["learning_rates"], strict=True)
    ]
    if not all(g["params"] for g in params):
        raise ValueError("Empty optimizer group")
    return torch.optim.AdamW(
        params, fused=True, betas=tuple(c["betas"]), eps=c["eps"], weight_decay=c["weight_decay"]
    )


def coefficient(step, c):
    if step <= c["trajectory_ramp"]:
        return c["trajectory_weight"] * step / c["trajectory_ramp"]
    begin = c["decay_start"]
    f = max(0.0, (step - begin) / (c["steps"] - begin))
    return c["end_weight"] + (c["trajectory_weight"] - c["end_weight"]) * (
        0.5 + 0.5 * math.cos(math.pi * f)
    )


def frequency(x, g):
    # Independent across the three views and across samples. Identity here retains prior color/crop transforms.
    rnd = lambda: torch.rand((len(x), 1, 1, 1), device=x.device, generator=g)
    selected = rnd() >= 0.25
    a = 1.6 * rnd() - 0.7
    sigma = 0.012 * rnd()
    im = F.pad(x, (1, 1, 1, 1), mode="reflect")
    # Two overlapping 2x2 averages give the separable [1,2,1]^2/16 filter.
    blur = F.avg_pool2d(F.avg_pool2d(im, 2, 1), 2, 1)
    noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=g)
    return torch.where(selected, x + a * (x - blur) + sigma * noise, x)


def augment(images, seed):
    z = images[CAMERAS[0]]
    n = z.shape[0]
    device = z.device
    rng = torch.Generator(device=device).manual_seed(int(seed) + 15485863)

    def rand():
        return torch.rand((n, 1, 1, 1), device=device, generator=rng)

    result = []
    for cam in CAMERAS:
        x = images[cam].float() * 0.5 + 0.5
        if "wrist" not in cam:
            _, _, h, w = x.shape
            ch, cw = int(0.95 * h), int(0.95 * w)
            y = (
                torch.randint(0, h - ch + 1, (n, 1, 1), device=device, generator=rng)
                + torch.arange(ch, device=device)[None, :, None]
            )
            u = (
                torch.randint(0, w - cw + 1, (n, 1, 1), device=device, generator=rng)
                + torch.arange(cw, device=device)[None, None, :]
            )
            idx = (y * w + u).flatten(1)[:, None, :].expand(-1, x.shape[1], -1)
            x = x.flatten(2).gather(2, idx).reshape(n, -1, ch, cw)
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
            angle = rand().view(n, 1, 1) * 10 - 5
            theta = angle * (math.pi / 180.0)
            c, s = theta.cos(), theta.sin()
            gy, gx = torch.meshgrid(
                torch.linspace(-1, 1, h, device=device),
                torch.linspace(-1, 1, w, device=device),
                indexing="ij",
            )
            grid = torch.stack((gx * c - gy * s, gx * s + gy * c), dim=-1)
            y = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            x = torch.where((angle.abs() > 0.1)[:, None, :, :], y, x)
        x = x * (0.7 + 0.6 * rand())
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * (0.6 + 0.8 * rand()) + mean
        gray = x.mean(1, keepdim=True)
        x = gray + (x - gray) * (0.5 + rand())
        x = frequency(x, rng)
        result.append(x.clamp_(0, 1).mul_(2.0).sub_(1.0))
    return result
