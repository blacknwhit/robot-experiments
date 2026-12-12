"""Native pi0.5 actions with an isolated, deterministic VLM auxiliary."""
import torch
from torch import nn
from torch.nn import functional as F

from robonly_suffix.training import prefix_features
from robonly_suffix.train_inputs import augment
from robonly_suffix.vision_batch import configure_training_vision
from .packed_attention import TRAJ_TOKENS, eager_layout, hidden_states


def make_framework(cfg, use_trajectory, seed):
    import pyarrow  # Load before the native OpenPI dependency chain.
    from starVLA.model.framework.openpi.pi05 import OpenPIPi05

    framework = OpenPIPi05(cfg)
    if framework._use_quantile_norm or (framework.action_horizon, framework.environment_action_dim,
                                       framework.environment_state_dim) != (50, 12, 16):
        raise ValueError('Expected native pi05_pretrain_human300')
    policy = framework.policy_model
    if use_trajectory:
        if policy.paligemma_with_expert.paligemma.language_model.config.hidden_size != 2048:
            raise ValueError('Unexpected native language width')
        # Separate initialization must never change the base/action RNG path.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            policy.traj_queries = nn.Parameter(torch.randn(1, TRAJ_TOKENS, 2048, dtype=torch.float32)*.02)
            policy.traj_head = nn.Linear(2048, 16, dtype=torch.float32)
    return framework


def is_auxiliary(key):
    return key == 'policy_model.traj_queries' or key.startswith('policy_model.traj_head.')


def prepare_parameters(framework, use_trajectory):
    # Capture native dtypes before promotion; exclude training-only variables on export.
    dtypes = {k:t.dtype for k,t in framework.state_dict().items() if not is_auxiliary(k)}
    if len(dtypes) != 813:
        raise ValueError(f'Expected 813 native state keys, received {len(dtypes)}')
    backbone = framework.policy_model.paligemma_with_expert
    configure_training_vision(backbone.paligemma.vision_tower.vision_model)
    inactive = {id(p) for p in backbone.gemma_expert.lm_head.parameters()}
    if not use_trajectory:
        vlm = backbone.paligemma.language_model
        for mod in (vlm.layers[-1].self_attn.o_proj, vlm.layers[-1].post_attention_layernorm, vlm.layers[-1].mlp, vlm.norm):
            inactive.update(id(p) for p in mod.parameters())
    for p in framework.parameters():
        p.requires_grad_(id(p) not in inactive)
        if p.requires_grad:
            p.data = p.data.float()
    return dtypes


def action_draws(device, batch_size, action_dim, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((batch_size, 50, action_dim), device=device, generator=rng)
    time = .001 + .999 * torch.rand(batch_size, device=device, generator=rng).pow(2./3.)
    return noise, time


class Objective(nn.Module):
    def __init__(self, framework, use_trajectory):
        super().__init__()
        self.framework = framework
        self.use_trajectory = use_trajectory

    def predict(self, batch, seed, eager=False):
        p = self.framework.policy_model
        inputs = batch['inputs']
        obs = self.framework._model_module.Observation.from_dict({**inputs, 'image':dict(inputs['image'])})
        actions = inputs['actions'].float()
        noise, time = action_draws(actions.device, len(actions), actions.shape[-1], seed)
        noisy = torch.lerp(actions, noise, time[:, None, None])
        images = augment(obs.images, seed)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prefix = prefix_features(p, images, obs)
            suffix, _, _, clock = p.embed_suffix(obs.state, noisy, time)
            query = p.traj_queries.expand(len(actions), -1, -1) if self.use_trajectory else None
            if eager:
                mask, pos = eager_layout(batch['prefix_pad'], self.use_trajectory)
                vlm = torch.cat((prefix, query.to(prefix.dtype)), dim=1) if query is not None else prefix
                (vlm, action), _ = p.paligemma_with_expert.forward(
                    inputs_embeds=[vlm.to(torch.bfloat16),suffix.to(torch.bfloat16)], position_ids=pos,
                    attention_mask=p._prepare_attention_masks_4d(mask), past_key_values=None, use_cache=False,
                    adarms_cond=[None,clock])
                traj = vlm[:, -TRAJ_TOKENS:] if query is not None else None
            else:
                action, traj = hidden_states(p, prefix, suffix, query, clock, batch['packing'], recompute=self.training)
            velocity = p.action_out_proj(action.float()).float()
            traj = p.traj_head(traj.float()).float() if traj is not None else None
        return velocity, traj, noise-actions

    def forward(self, batch, seed, eager=False):
        velocity, trajectory, target = self.predict(batch, seed, eager)
        action = (velocity-target).square().mean()
        numerator = None
        if trajectory is not None:
            loss = F.smooth_l1_loss(trajectory, batch['traj'], beta=.1, reduction='none')
            numerator = torch.where(batch['valid'], loss, 0.).sum()
        return action, numerator
