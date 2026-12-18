"""Numeric source is exactly the observed 16D proprioceptive state."""

import numpy as np
from .kinematics import episode_geometry, NODES


def targets(raw, scale, ours):
    k = NODES[1:] if ours else np.arange(1, 51)
    width = 16 if ours else 12
    arm, axes, points = episode_geometry(raw)
    valid = k < len(raw)
    t = k[valid]
    y = np.zeros((len(k), width), np.float32)
    y[valid, :12] = (arm[t] - arm[0]).reshape(-1, 12)
    if ours:
        y[valid, 12:] = ((points[t] - points[0]) @ axes[0])[..., :2].reshape(-1, 4)
        y /= scale[1:]
    mask = np.broadcast_to(valid[:, None], y.shape).copy()
    return y, mask, arm[0].astype("f4")
