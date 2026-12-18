"""EXP-010 Human300 slot order and RGB transforms, EXP-011 labels."""

import json
from pathlib import Path

import numpy as np

from . import HERE
from windows import WindowDataset as LegacyDataset, focal_component, native_sample_step, worker_threads
from elan4d.kinematics import NODES
from elan4d.targets import targets


class Dataset(LegacyDataset):
    def __init__(self, c):
        self.c = c
        self.root = Path(c["resources"]["data_root"])
        self.seed, self.epoch, self.mode, self.owner = c["seed"], 0, "train", None
        stats = json.loads(Path(c["stats"]).read_bytes())
        if stats["nodes"] != NODES.tolist():
            raise ValueError("Time points differ from normalization")
        self.scale = np.asarray(stats["scale"], dtype=np.float32)
        # The legacy mmap opener also reads its normalization fields.
        self.stats = dict(lower=np.zeros_like(self.scale), upper=self.scale)

    def __len__(self):
        return self.c["steps"] * self.c["global_batch"]

    def __getitems__(self, indices):
        self._open()
        items, requests = [], []
        for index in indices:
            idx = int(index)
            if not 0 <= idx < len(self):
                raise IndexError(idx)
            ds, e, t = native_sample_step()(self, idx)
            e, t, name = int(e), int(t), ds.name
            row = self.meta[name, e]
            n = min(int(NODES[-1]) + 1, row["length"] - t)
            sl = self.tables[name].slice(int(row["start"]) + t, n)
            raw = (
                sl["observation.state"].combine_chunks().flatten().to_numpy().reshape(n, 16).astype("f4")
            )
            actions = sl["action"].combine_chunks().flatten().to_numpy().reshape(n, 12)
            ids = np.arange(50)
            cmd = actions[np.minimum(ids, n - 1)][:, np.r_[5:12, 0:5]].astype("f4")
            if n < 50:
                cmd[np.ix_(ids >= n, ~self.pads[name])] = 0
            lang = int(np.asarray(sl[self.langcol[name]][0].as_py()).item())
            item = dict(
                index=idx,
                example=dict(
                    state=raw[0, np.r_[7:14, 0:7, 14:16]],
                    action=cmd,
                    lang=self.languages[name][lang],
                    robot_tag="robocasa",
                ),
            )
            item["traj"], item["valid"], item["q0"] = targets(
                raw, self.scale, self.c["arm"] == "ours_ELAN4D"
            )
            items.append(item)
            for j, cam in enumerate(self.cameras):
                chunk, part = int(row["video_chunk"][j]), int(row["video_file"][j])
                key = name, j, chunk, part
                if key not in self.video_paths:
                    self.video_paths[key] = str(
                        self.root
                        / name
                        / f"videos/observation.images.{cam}/chunk-{chunk:03d}/file-{part:03d}.mp4"
                    )
                requests.append((self.video_paths[key], int(row["video_start"][j]) + t))
        images = self.video.read_many(requests)
        for i, item in enumerate(items):
            item["example"]["image"] = images[3 * i : 3 * i + 3]
        return items


class Collate:
    def __init__(self, c):
        self.resources = dict(
            tokenizer=c["resources"]["tokenizer"],
            norm_assets=str(Path(c["resources"]["norm_stats"]).parent),
        )
        self.transform = None

    def __call__(self, rows):
        import torch
        from robonly_suffix.train_inputs import CAMERAS as IMAGE_SLOTS
        from vlm_traj_v1.packed_attention import packing_indices

        adapter = focal_component("adapter")
        if self.transform is None:
            worker_threads(0)
            self.transform = adapter.Preprocessor(self.resources)
        data = adapter.stack_tree([self.transform(r["example"]) for r in rows])
        mask = np.stack([data["image_mask"][key] for key in IMAGE_SLOTS], axis=1)
        pad = np.concatenate((np.repeat(mask, 256, axis=1), data["tokenized_prompt_mask"]), axis=1)
        result = dict(
            inputs=adapter.tree_map(torch.from_numpy, data),
            prefix_pad=torch.from_numpy(pad),
            packing=packing_indices(pad, False),
            index=torch.tensor([r["index"] for r in rows], dtype=torch.int64),
        )
        result.update(
            q0=torch.from_numpy(np.stack([r["q0"] for r in rows])),
            traj=torch.from_numpy(np.stack([r["traj"] for r in rows])),
            valid=torch.from_numpy(np.stack([r["valid"] for r in rows])),
        )
        return result


def loader(config, start, stop, rank):
    from importlib.util import module_from_spec, spec_from_file_location
    import torch

    source = spec_from_file_location("c3_counter", HERE.parent / "c3_action/data.py")
    sampler = module_from_spec(source)
    source.loader.exec_module(sampler)
    workers = config["data_workers"]
    options = dict(
        batch_size=config["micro_batch"],
        sampler=sampler.RankIndices(start, stop, rank, config["world"]),
        collate_fn=Collate(config),
        pin_memory=True,
        num_workers=workers,
        worker_init_fn=worker_threads,
        generator=torch.Generator().manual_seed(config["seed"] + rank),
        drop_last=True,
    )
    if workers:
        options.update(
            prefetch_factor=config["prefetch_factor"],
            persistent_workers=True,
            multiprocessing_context="spawn",
        )
    return torch.utils.data.DataLoader(Dataset(config), **options)
