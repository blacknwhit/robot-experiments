"""Training-only controls on the identical two-group G2 action prefix."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .foresight import future_loss_terms
from .foresight_preprocessing import apply_params

JEPA_REV = "204698b45b3712590f06245fbfba32d3be539812"
JEPA_SHA = "1bc186201f9033949b5eb2eb37de0893904aead4cfb09fc095be3e022d9cfd9a"


def target_shape(mode):
    # Video tokens are ordered by temporal tubelet, then y and x.
    return {"pixel": (2, 3, 3, 224, 224), "sparse": (1, 3, 196, 768),
            "dense": (1, 3, 25 * 196, 768)}[mode]


class ControlDecoder(nn.Module):
    """Both 8x8 query groups participate in a single training target."""
    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        self.shape = target_shape(mode)
        self.fuse = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 1024), nn.GELU())
        if mode == "pixel":
            self.proj = nn.Linear(1024, 6 * 3 * 28 * 28)
        else:
            # Each of 49 cells emits a 2x2 patch block for each camera.
            self.proj = nn.Linear(1024, 3 * 2 * 2 * 768)
            self.times = nn.Parameter(torch.empty(1, self.shape[2] // 196, 1, 1024))
            nn.init.normal_(self.times, std=0.02)
            self.temporal = nn.Sequential(nn.Linear(1024, 1024), nn.GELU())

    def forward(self, hidden):
        if hidden.ndim != 3 or hidden.shape[1] != 128:
            raise ValueError("128 G2 query hidden states required")
        b = len(hidden)
        joined = torch.cat(hidden.chunk(2, dim=1), dim=-1)
        x = self.fuse(joined.to(self.fuse[1].weight.dtype))
        if self.mode == "pixel":
            tiles = self.proj(x).reshape(b, 8, 8, 2, 3, 3, 28, 28)
            return tiles.permute(0, 3, 4, 5, 1, 6, 2, 7).reshape(b, *self.shape)
        grid = x.transpose(1, 2).reshape(b, 1024, 8, 8)
        lattice = F.avg_pool2d(grid, 2, stride=1).flatten(2).transpose(1, 2)[:, None]
        tokens = self.temporal(lattice + self.times)
        tiles = self.proj(tokens).reshape(b, -1, 7, 7, 3, 2, 2, 768)
        return tiles.permute(0, 4, 1, 2, 5, 3, 6, 7).reshape(b, *self.shape)


def load_ema(path):
    """Read only the official EMA encoder. Tensor identity is independent of archive format."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["ema_encoder"]
        state = {name.removeprefix("module.backbone."): tensor for name, tensor in raw.items()}
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode() + b"\0")
        h.update(memoryview(tensor.detach().contiguous().numpy()).cast("B"))
    if h.hexdigest() != JEPA_SHA:
        raise ValueError("Expected Meta V-JEPA 2.1 ViT-B/16 EMA encoder weights")
    return state


class FrozenVideoTeacher:
    """Training-only V-JEPA 2.1 backbone. No predictor, optimizer or inference dependency."""
    def __init__(self, path, device, microbatch):
        # Import only during training. The official checkout must be on PYTHONPATH.
        from app.vjepa_2_1.models.vision_transformer import vit_base
        with torch.random.fork_rng(devices=[]):
            encoder = vit_base(
                patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
                use_sdpa=True, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
                n_output_distillation=1,
            )
        encoder.load_state_dict(load_ema(path), strict=True, assign=True)
        self.model = encoder.requires_grad_(False).eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
        self.microbatch = microbatch
        self.identity = dict(teacher_sha256=JEPA_SHA, encoder="facebookresearch/vjepa2:2.1-vitb16-ema",
                             revision=JEPA_REV, preprocessing="G2_sync_224_imagenet", tubelet=2)

    @torch.no_grad()
    def encode(self, images, valid, params):
        b, t, views = valid.shape
        if t not in (2, 50) or views != 3 or images.shape != (b, t, 3, 3, 224, 224):
            raise ValueError("Expected [B,2 or 50,3,3,224,224] future RGB")
        # One forward per complete clip, never split time or mix cameras.
        cuda = images.is_cuda
        out = torch.zeros(b, 1, 3, t//2 * 196, 768, device=images.device,
                          dtype=torch.bfloat16 if cuda else torch.float32)
        selected = valid.all(dim=1).T.nonzero().tolist()
        for v in range(3):
            ids = [i for camera, i in selected if camera == v]
            for start in range(0, len(ids), self.microbatch):
                ix = ids[start:start+self.microbatch]
                with torch.autocast(images.device.type, enabled=False):
                    frames = images[ix, :, v].flatten(0, 1)
                    if frames.dtype == torch.uint8:
                        frames = frames.float() / 127.5 - 1.
                    if params is not None:
                        frames = apply_params(frames.float(), params[v])
                    frames = ((frames.float() + 1.) * 0.5 - self.mean) / self.std
                    clip = frames.reshape(len(ix), t, 3, 224, 224).transpose(1, 2)
                with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=cuda):
                    z = self.model(clip)
                if z.shape != (len(ix), t//2*196, 768):
                    raise ValueError(f"Unexpected V-JEPA video lattice {tuple(z.shape)}")
                out[ix, 0, v] = z.to(out.dtype)
        return out


def control_terms(mode, prediction, images, valid, *, teacher=None, params=None):
    """Return unnormalized terms for G2's global DP/accumulation reduction."""
    if mode == "pixel":
        if (teacher is not None or prediction.shape != images.shape
                or images.shape[1:] != target_shape(mode) or valid.shape != images.shape[:3]):
            raise ValueError("Pixel supervision uses two times, three views and no teacher")
        error = (prediction.float() - images.detach().float()).square().mean((-3, -2, -1))
        masked = torch.where(valid, error, 0.)
        total, count = masked.sum(), valid.sum().float()
        heads = masked.detach()
    else:
        if teacher is None or prediction.shape[1:] != target_shape(mode):
            raise ValueError("Invalid video supervision contract")
        targets = teacher.encode(images, valid, params)
        valid = valid.all(dim=1, keepdim=True)
        total, count, error = future_loss_terms(prediction, targets, valid)
        heads = error * valid
    return dict(future_sum=total, future_count=count, future_head_sum=heads.sum(0),
                future_head_count=valid.sum(0))
