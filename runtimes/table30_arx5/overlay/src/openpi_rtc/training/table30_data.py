"""Frame-indexed Table30 V2 ARX5 batches. Both labels and actions stop at the episode boundary."""

import dataclasses
import functools
import json
import pathlib

import jax
import numpy as np
import torch

from openpi_rtc import transforms
from openpi_rtc.models import model
from openpi_rtc.models.foresight import Frames
from openpi_rtc.shared import normalize

VIEWS = ["cam_global", "cam_arm", "cam_side"]


@functools.lru_cache(16)
def arrays(path):
    return np.load(path / "joints.npy", mmap_mode="r"), np.load(path / "rgb.npy", mmap_mode="r")


def window(q, images, t, prompt, future):
    if not 0 <= t < len(q) - 1:
        raise IndexError(t)
    indices = t + 1 + np.arange(50)
    raw = {
        "observation.images.front_image": images[t, 0],
        "observation.images.left_image": images[t, 1],
        "observation.images.right_image": images[t, 2],
        "observation.state": q[t : t + 1],
        "action": q[indices.clip(max=len(q) - 1)],
        "action_is_pad": indices >= len(q),
        "prompt": prompt,
    }
    if not future:
        return raw, None
    valid = np.zeros((2, 3), bool)
    labels = np.zeros((2, 3, 224, 224, 3), np.uint8)
    for i, k in enumerate((25, 50)):
        if t + k < len(q):
            labels[i] = images[t + k]
            valid[i] = True
    return raw, Frames(labels, valid)


class Table30:
    def __init__(self, cfg, cache):
        self.cache = pathlib.Path(cache)
        manifest = json.loads((self.cache / "index.json").read_bytes())
        if (manifest["views"], manifest["fps"], manifest["action"]) != (VIEWS, 30, "future_measured_q_1_to_50"):
            raise ValueError("Unexpected ARX5 data layout")
        self.episodes = [e for e in manifest["episodes"] if e["train"]]
        self.ends = np.cumsum([e["frames"] - 1 for e in self.episodes])
        self.future = cfg.model.appearance or cfg.model.change
        self.seed = cfg.seed
        self.batch_size = cfg.batch_size
        dc = cfg.data.create(self.cache, cfg.model)
        # Inject explicitly on all platforms (including Windows paths with drive letters).
        stats = normalize.load(self.cache / dc.asset_id)
        self.dc = dataclasses.replace(dc, norm_stats=stats)
        self.transform = transforms.compose(
            [
                *dc.repack_transforms.inputs,
                *dc.data_transforms.inputs,
                transforms.Normalize(stats, use_quantiles=dc.use_quantile_norm),
                *dc.model_transforms.inputs,
            ]
        )

    def data_config(self):
        return self.dc

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, key):
        index, slot = key
        e = int(self.ends.searchsorted(index, side="right"))
        t = int(index - (self.ends[e - 1] if e else 0))
        entry = self.episodes[e]
        q, images = arrays(self.cache / entry["key"])
        raw, labels = window(q, images, t, entry["prompt"], self.future)
        # RandomOffsetStateActions consumes the legacy NumPy RNG. Restore it even in single-worker mode.
        old = np.random.get_state()
        try:
            np.random.seed(np.random.SeedSequence([self.seed, slot]).generate_state(1)[0])
            item = self.transform(raw)
        finally:
            np.random.set_state(old)
        item.pop("metadata", None)
        for name in ("state", "actions"):
            item[name] = item[name].astype(np.float32)
        return item, labels

    def order(self, start, stop):
        n = len(self)
        epoch, offset = divmod(start * self.batch_size, n)
        slot = start * self.batch_size
        while slot < stop * self.batch_size:
            perm = np.random.default_rng([self.seed, epoch]).permutation(n)
            for i in perm[offset:]:
                if slot >= stop * self.batch_size:
                    return
                yield int(i), slot
                slot += 1
            epoch += 1
            offset = 0

    def batches(self, start, stop, workers):
        options = dict(multiprocessing_context="spawn", prefetch_factor=2) if workers else {}
        loader = torch.utils.data.DataLoader(
            self,
            batch_size=self.batch_size,
            sampler=self.order(start, stop),
            num_workers=workers,
            collate_fn=collate,
            **options,
        )
        for batch, labels in loader:
            actions = batch.pop("actions")
            yield model.Observation.from_dict(batch), actions, labels


def collate(items):
    return jax.tree.map(lambda *xs: np.stack(xs), *items)
