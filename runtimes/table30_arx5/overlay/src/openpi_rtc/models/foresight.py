"""G8 / G2 training-only targets and observation-side query groups for RTC."""

from typing import NamedTuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp


class Frames(NamedTuple):
    rgb: jax.Array  # [B, 2, 3, H, W, 3] uint8
    valid: jax.Array  # [B, 2, 3]


class Branch(nnx.Module):
    def __init__(self, width, features, times, *, rngs):
        self.queries = nnx.Param(jax.random.normal(rngs.params(), (1, 64, width)) * 0.02)
        self.norm = nnx.LayerNorm(width, epsilon=1e-5, rngs=rngs)
        self.shared = nnx.Linear(width, width, rngs=rngs)
        self.heads = {f"view_{i}": nnx.Linear(width, features, rngs=rngs) for i in range(times * 3)}

    def decode(self, hidden):
        x = jax.nn.gelu(self.shared(self.norm(hidden.astype(jnp.float32))), approximate=False)
        y = jnp.stack([head(x) for head in self.heads.values()], axis=1)
        b, heads, _, width = y.shape
        y = y.reshape(b, heads, 8, 8, width)
        return jax.image.resize(y, (b, heads, 16, 16, width), "linear").reshape(b, heads, 256, width)


def insert(branches, prefix, valid, mask, positions):
    """Insert groups before all RTC action copies, retaining the native X-X, A-X, A-A blocks."""
    b, p, width = prefix.shape
    a = mask.shape[-1] - p
    query = jnp.concatenate([branch.queries.value for branch in branches.values()], axis=1)
    n = query.shape[1]
    xq = jnp.concatenate([prefix, jnp.broadcast_to(query.astype(prefix.dtype), (b, n, width))], axis=1)
    qvalid = jnp.ones((b, n), dtype=bool)
    # Queries can see X and their own group. X cannot see queries. A can see both groups.
    ids = jnp.arange(n) // 64
    group = ids[:, None] == ids[None, :]
    top = jnp.concatenate([mask[:, :p, :p], jnp.zeros((b, p, n + a), bool)], -1)
    middle = jnp.concatenate(
        [jnp.broadcast_to(valid[:, None], (b, n, p)), jnp.broadcast_to(group, (b, n, n)), jnp.zeros((b, n, a), bool)],
        -1,
    )
    bottom = jnp.concatenate(
        [
            mask[:, p:, :p],
            jnp.broadcast_to(jnp.diagonal(mask[:, p:, p:], axis1=1, axis2=2)[..., None], (b, a, n)),
            mask[:, p:, p:],
        ],
        -1,
    )
    # X | appearance [0:64] | action [64:114] | change [114:178] in logical RoPE order.
    offsets = jnp.concatenate([jnp.arange(64) + (114 if name == "change" else 0) for name in branches])
    qpos = valid.sum(-1, keepdims=True) + offsets
    pos = jnp.concatenate([positions[:, :p], qpos, positions[:, p:] + 64], axis=1)
    return xq, jnp.concatenate([valid, qvalid], axis=1), jnp.concatenate([top, middle, bottom], axis=1), pos


def targets(images, valid, name):
    if name == "change":
        # Subtract AFTER common augmentation, BEFORE the frozen SigLIP.
        images = 0.5 * (images[:, 1:2] - images[:, :1])
        valid = valid[:, 1:2] & valid[:, :1]
    return images.reshape(len(valid), -1, *images.shape[-3:]), valid.reshape(len(valid), -1)


def encode(teacher, images):
    def features(batch):
        # Final encoder states before the 1152 -> 2048 multimodal projector.
        return teacher(batch, train=False)[1]["encoded"]

    # Bound teacher activation memory; branches do not share a forward pass.
    # Scan over views/time, keeping the sharded batch axis intact.
    hidden = jax.lax.map(features, images.swapaxes(0, 1)).swapaxes(0, 1)
    return jax.lax.stop_gradient(hidden)


def cosine(pred, target, valid):
    def unit(x):
        x = x.astype(jnp.float32)
        return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x * x, axis=-1, keepdims=True), 1e-12))

    per_image = (1 - (unit(pred) * unit(target)).sum(-1)).mean(-1)
    return jnp.where(valid, per_image, 0.0).sum() / jnp.maximum(valid.sum(), 1)


def objective(branches, query_hidden, images, valid, teacher, step):
    info = {}
    warmup = jnp.clip(jnp.asarray(step, jnp.float32) / 1000.0, 0.0, 1.0)
    total = 0.0
    for index, (name, branch) in enumerate(branches.items()):
        selected, ok = targets(images, valid, name)
        pred = branch.decode(query_hidden[:, index * 64 : (index + 1) * 64])
        features = encode(teacher, selected)
        if features.shape != pred.shape:
            raise ValueError(f"Teacher/decoder mismatch: {features.shape} != {pred.shape}")
        loss = cosine(pred, features, ok)
        weight = warmup * (0.05 if name == "change" else 0.10)
        info.update({name + "_loss": loss, name + "_valid": ok.sum(), name + "_weight": weight})
        total += weight * loss
    return total, info
