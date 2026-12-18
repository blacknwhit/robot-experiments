"""Denoising and point-conditioned control supervision."""

import torch
from torch import nn
from torch.nn import functional as F

from robonly_suffix.training import prefix_features
from .recipe import augment
from robonly_suffix.vision_batch import configure_training_vision
from .packed_attention import hidden_states
from .control import TrackDecoder, attach, EXPORTED


def make_framework(cfg, ours, seed):
    import pyarrow  # Load before the native OpenPI dependency chain.
    from starVLA.model.framework.openpi.pi05 import OpenPIPi05

    framework = OpenPIPi05(cfg)
    if framework._use_quantile_norm or (
        framework.action_horizon,
        framework.environment_action_dim,
        framework.environment_state_dim,
    ) != (50, 12, 16):
        raise ValueError("Expected native pi05_pretrain_human300")
    policy = framework.policy_model
    if policy.paligemma_with_expert.paligemma.language_model.config.hidden_size != 2048:
        raise ValueError("Unexpected native language width")
    # Separate initialization must never change the base/action RNG path.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        attach(policy)
        policy.motion_decoder = TrackDecoder(ours).float()
    return framework


def is_auxiliary(key):
    return key.startswith("policy_model.motion_decoder.")


def prepare_parameters(framework):
    # Capture native dtypes before promotion; exclude training-only variables on export.
    dtypes = {k: t.dtype for k, t in framework.state_dict().items() if not is_auxiliary(k)}
    if len(dtypes) != EXPORTED:
        raise ValueError(f"Expected {EXPORTED} deployed state keys, received {len(dtypes)}")
    backbone = framework.policy_model.paligemma_with_expert
    configure_training_vision(backbone.paligemma.vision_tower.vision_model)
    inactive = {id(p) for p in backbone.gemma_expert.lm_head.parameters()}
    vlm = backbone.paligemma.language_model
    for mod in (
        vlm.layers[-1].self_attn.o_proj,
        vlm.layers[-1].post_attention_layernorm,
        vlm.layers[-1].mlp,
        vlm.norm,
    ):
        inactive.update(id(p) for p in mod.parameters())
    for p in framework.parameters():
        p.requires_grad_(id(p) not in inactive)
        if p.requires_grad:
            p.data = p.data.float()
    return dtypes


def action_draws(device, batch_size, action_dim, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((batch_size, 50, action_dim), device=device, generator=rng)
    time = 0.001 + 0.999 * torch.rand(batch_size, device=device, generator=rng).pow(2.0 / 3.0)
    return noise, time


def motion_errors(pred, labels, ours):
    if ours:
        return F.smooth_l1_loss(pred, labels, beta=0.1, reduction="none")
    # Sum |xyz| per point, then divide by the total number of valid points.
    return 3.0 * (pred - labels).abs()


class Objective(nn.Module):
    def __init__(self, framework, ours):
        super().__init__()
        self.ours = ours
        self.framework = framework

    def predict(self, batch, seed, bypass=False):
        p = self.framework.policy_model
        inputs = batch["inputs"]
        obs = self.framework._model_module.Observation.from_dict(
            {**inputs, "image": dict(inputs["image"])}
        )
        actions = inputs["actions"].float()
        noise, time = action_draws(actions.device, len(actions), actions.shape[-1], seed)
        noisy = torch.lerp(actions, noise, time[:, None, None])
        images = augment(obs.images, seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = prefix_features(p, images, obs)
            suffix, _, _, clock = p.embed_suffix(obs.state, noisy, time)
            h, c = hidden_states(
                p, prefix, suffix, clock, batch["packing"], recompute=self.training, bypass=bypass
            )
            velocity = p.action_out_proj(h.float()).float()
            pred = None if bypass else p.motion_decoder(c, batch["q0"])
        return velocity, noise - actions, pred

    def forward(self, batch, seed):
        v, target, pred = self.predict(batch, seed)
        err = motion_errors(pred, batch["traj"], self.ours)
        return (v - target).square().mean(), torch.where(batch["valid"], err, 0.0).sum()
