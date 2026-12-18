"""Metric robot-only labels in instantaneous arm and start-frame base axes."""

import numpy as np

from robonly_suffix.kinematics import HAND_TO_PALM, PAD_LATERAL, PAD_Z, quaternion_matrix


NODES = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50], dtype=np.int64)


def episode_geometry(states):
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 16 or not len(states) or not np.isfinite(states).all():
        raise ValueError("Expected nonempty finite raw [T,16] states")
    for sl in (slice(3, 7), slice(10, 14)):
        if np.any(np.linalg.norm(states[:, sl], axis=-1) < 1e-8):
            raise ValueError("Degenerate observed quaternion")
    return _geometry(states)


def _geometry(states):
    base = quaternion_matrix(states[:, 3:7])
    palm = quaternion_matrix(states[:, 10:14]) @ HAND_TO_PALM
    points = np.zeros((len(states), 4, 3))
    points[:, 0, 0] = -states[:, 14] - PAD_LATERAL
    points[:, 1, 0] = -states[:, 15] + PAD_LATERAL
    points[:, :2, 2] = PAD_Z
    points[:, 2, 0] = 0.04
    points[:, 3, 1] = 0.04
    arm = points @ palm.swapaxes(-2, -1) + states[:, None, 7:10]
    center = states[:, :3]
    heading = center + 0.5 * base[:, :, 0]
    return arm, base, np.stack((center, heading), axis=1)
