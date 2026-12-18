"""FP32 EMA sharded over the active ranks. No forward or gradient path."""

from pathlib import Path
import torch


def partitions(model, world):
    weights = [{} for _ in range(world)]
    loads = [0] * world
    active = [(key, x) for key, x in model.named_parameters() if x.requires_grad]
    for key, x in sorted(active, key=lambda u: -u[1].numel()):
        rank = loads.index(min(loads))
        if x.dtype != torch.float32:
            raise ValueError("expected fp32 master")
        weights[rank][key] = x
        loads[rank] += x.numel()
    return weights


def values(path, rank, keys):
    state = torch.load(Path(path) / f"ema-{rank}.pt", map_location="cpu", weights_only=True, mmap=True)
    if state.keys() != keys.keys():
        raise ValueError("wrong EMA tensor set")
    for name, x in keys.items():
        if state[name].shape != x.shape or state[name].dtype != torch.float32:
            raise ValueError(name)
    return state


class Average:
    @torch.no_grad()
    def __init__(self, model, rank, world, path=None):
        shard = partitions(model, world)[rank]
        source = shard if path is None else values(path, rank, shard)
        self.names = list(shard)
        self.live = list(shard.values())
        self.shadow = [source[k].detach().to(device=shard[k].device, copy=True) for k in self.names]

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self.shadow, self.live, 0.001)

    def save(self, file):
        torch.save(dict(zip(self.names, self.shadow)), file)


@torch.no_grad()
def apply_average(model, path, world):
    for rank, shard in enumerate(partitions(model, world)):
        source = values(path, rank, shard)
        for k, x in shard.items():
            x.copy_(source[k])
        del source
