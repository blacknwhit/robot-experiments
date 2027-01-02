"""Shared dual-query G2. Keep action readout and student processors architecture-specific."""
from contextlib import contextmanager
import torch
from torch import nn
from transformers import CONFIG_MAPPING
from openpi.models_pytorch.foresight import (FutureDecoder, change_images, future_loss_terms,
                                             distributed_future_loss)
from openpi.models_pytorch.foresight_targets import FrozenInitialTeacher
from human300 import paired


def make_teacher(path="teacher"):
    cfg = CONFIG_MAPPING["paligemma"]().vision_config
    cfg.intermediate_size, cfg.projection_dim, cfg.vision_use_head = 4304, 2048, False
    cfg._attn_implementation = "sdpa"
    # Mirror OpenPI's SigLIP patch locally. Keep the patch and position embeddings
    # in FP32 and cast their sum before the first BF16 encoder block.
    teacher = FrozenInitialTeacher(cfg, path, dtype="bfloat16")
    teacher.model.vision_model.embeddings.register_forward_hook(
        lambda module, args, output: output.to(torch.bfloat16))
    return teacher


def insert(x, at, block):
    return torch.cat((x[:, :at], block, x[:, at:]), dim=1)


class G2(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.future_queries = nn.Parameter(torch.empty(1,64,width))
        nn.init.normal_(self.future_queries, std=.02)
        self.future_decoder = FutureDecoder(width, 1152)
        with torch.random.fork_rng(devices=[]):
            self.change_queries = nn.Parameter(.02 * torch.randn_like(self.future_queries))
            self.change_decoder = FutureDecoder(width,1152,k=1)

    def join(self, x, padding, pos, at, n_action):
        b, length, _ = x.shape
        if at + n_action > length or padding.shape != (b, length):
            raise ValueError("Invalid native action positions or padding")
        q = torch.cat((self.future_queries, self.change_queries), 1).to(x.dtype)
        x = insert(x, at, q.expand(b,-1,-1))
        valid = insert(padding.bool(), at, padding.new_ones(b,128,dtype=torch.bool))
        app, diff = slice(at,at+64), slice(at+64,at+128)
        # Native causal attention is unchanged inside the prompt and action suffix.
        mask = torch.ones(length+128, length+128, dtype=torch.bool, device=x.device).tril_()
        mask[app,app] = mask[diff,diff] = True
        mask[diff,app] = False
        mask = mask[None,None] & valid[:,None,None,:]
        bias = x.new_zeros(mask.shape).masked_fill_(~mask, torch.finfo(x.dtype).min)
        # G2 ordering on the RoPE axis is appearance, native actions, change.
        # For a separate DiT the action sequence has its own position domain.
        if pos is None:
            pos = torch.arange(length, device=x.device).expand(b,-1)
        origin = pos[...,at:at+1] if at < length else pos[...,-1:]+1
        qa = origin + torch.arange(64, device=x.device)
        qd = qa + 64 + n_action
        pos = torch.cat((pos[...,:at], qa, qd, pos[...,at:at+n_action]+64,
                         pos[...,at+n_action:]+128), -1)
        return x, bias, pos

    @contextmanager
    def inject(self, language_model, at=None, n_action=0):
        """One eager call at the embedding boundary, after native vision token insertion."""
        called = []
        def hook(module, args, kwargs):
            if called or args or kwargs.get("past_key_values") is not None:
                raise ValueError("Expected one full prefix forward without past K/V")
            x = kwargs["inputs_embeds"]
            cut = x.shape[1] if at is None else at
            x, mask, pos = self.join(x, kwargs["attention_mask"], kwargs.get("position_ids"),
                                     cut, n_action)
            kwargs.update(inputs_embeds=x, attention_mask=mask, position_ids=pos, use_cache=False)
            if kwargs.get("cache_position") is not None:
                kwargs["cache_position"] = torch.arange(x.shape[1],device=x.device)
            visual = kwargs.get("visual_pos_masks")
            if visual is not None:
                kwargs["visual_pos_masks"] = insert(visual,cut,visual.new_zeros(x.size(0),128))
            called.append(cut)
            return args, kwargs
        handle = language_model.register_forward_pre_hook(hook,with_kwargs=True)
        try:
            yield
            if len(called) != 1:
                raise RuntimeError("Missing language model injection")
        finally:
            handle.remove()

    def supervise(self, hidden, future, valid, teacher, counts=None, accumulation=1):
        delta, paired_valid = change_images(future,valid)
        app_target = teacher.encode(future,valid)
        change_target = teacher.encode(delta,paired_valid)
        a, ac, _ = future_loss_terms(self.future_decoder(hidden[:,:64]),app_target,valid)
        d, dc, _ = future_loss_terms(self.change_decoder(hidden[:,64:]),change_target,paired_valid)
        denom = torch.stack((ac,dc))
        dist = torch.distributed
        world = dist.get_world_size() if dist.is_initialized() else 1
        if counts is None:
            if accumulation != 1:
                raise ValueError("Supply the global valid counts over every accumulation microbatch")
            counts = denom.clone()
            if world > 1:
                dist.all_reduce(counts)
        def average(num, idx):
            return distributed_future_loss(num, counts[idx], world_size=world, accumulation_steps=accumulation)
        return average(a,0), average(d,1), denom


class Policy(nn.Module):
    """forward(batch, ...) is training. predict accepts only current inputs."""
    def forward(self, batch, teacher, completed_steps, *, counts=None, accumulation=1):
        current, future = paired(batch["frames"],batch["state"],self.training)
        h, action = self.native(current,batch["language"],batch["state"],
                                batch["actions"],batch["action_valid"])
        app, change, count = self.g2.supervise(h,future,batch["valid"],teacher,counts,accumulation)
        scale = max(0,min(1,completed_steps/1000))
        return dict(loss=action+scale*(.10*app+.05*change),action=action,
                    appearance=app,change=change,count=count)

    @torch.no_grad()
    def predict(self, current, language, state):
        if self.training:
            raise ValueError("Call .eval() before predict")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.native(current, language, state)[1]
