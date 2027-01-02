"""Real window adapter. Canonical input axes: time, left/wrist/right, RGB, H, W."""
import json
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from foresight_data import read_video_targets, resolve_targets
from openpi_client.image_tools import resize_with_pad
from torch.utils.data import Dataset

from openpi.models_pytorch.foresight_preprocessing import CAMERAS, SLOTS, preprocess_pair


@dataclass
class Observation:
    state: torch.Tensor
    images: dict


def paired(frames, state, train):
    """Same per-view augmentation across time. Output current images for native processors."""
    rgb = frames.float().div(127.5).sub(1)
    obs = Observation(state, {key: rgb[:, 0, i] for i, key in enumerate(SLOTS)})
    obs, future, _ = preprocess_pair(obs, rgb[:, 1:], camera_order=CAMERAS, train=train)
    return as_images(torch.stack(list(obs.images.values()), dim=1)), future


def as_images(current):
    return ((current + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 1, 3, 4, 2).contiguous().cpu().numpy()


def read_camera(path, timestamps, current):
    ids, _, _, valid = resolve_targets(timestamps,current,(25,50),20)
    chosen = np.r_[current,ids[valid]]
    rgb, visible = read_video_targets(path,timestamps[chosen],20)
    if not visible[0]:
        raise ValueError(f"Missing current image in {path}")
    frames = np.zeros((3,224,224,3),np.uint8)
    frames[np.r_[True,valid]] = resize_with_pad(rgb,224,224)
    valid[valid] = visible[1:]
    return frames,valid


class HumanWindows(Dataset):
    """Panel window ID is global. episode_index inside a shard can be dataset-local."""
    def __init__(self, directory="original", panel="panel.json"):
        self.root = Path(directory)
        index = json.loads(Path(panel).read_bytes())
        self.tasks, self.windows = index["tasks"], index["windows"]
        cv2.setNumThreads(1)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        e, t = self.windows[index]
        tab = pq.read_table(self.root / f"{e}_numeric.parquet")
        n = len(tab)
        if not 0 <= t < n:
            raise IndexError((e,t,n))
        ts = tab["timestamp"].to_numpy()
        actions = np.array(tab["action"].slice(t, 16).to_pylist(), np.float32)[:, np.r_[5:12,0:5]]
        n_act = len(actions)
        actions = np.pad(actions, ((0,16-n_act),(0,0)), mode="edge")
        state = np.array(tab["observation.state"][t].as_py(), np.float32)
        if state.shape != (16,) or actions.shape != (16,12):
            raise ValueError("Unexpected PandaOmron layout")
        rgb,valid = zip(*(read_camera(self.root / f"{e}_{c.split('.')[-1]}.mp4",ts,t)
                          for c in CAMERAS))
        frames = np.stack(rgb,axis=1).transpose(0,1,4,2,3)
        return dict(frames=torch.from_numpy(frames), state=torch.from_numpy(state),
                    language=self.tasks[str(e)], actions=torch.from_numpy(actions),
                    action_valid=torch.arange(16) < n_act,
                    valid=torch.from_numpy(np.stack(valid,axis=1)),
                    window=torch.tensor([e,t]))
