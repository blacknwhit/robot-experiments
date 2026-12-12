"""Metric robot-only labels in instantaneous arm and start-frame base axes."""
import numpy as np

from robonly_suffix.kinematics import HAND_TO_PALM, NODES, PAD_LATERAL, PAD_Z, quaternion_matrix


def episode_geometry(states):
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 16 or not len(states) or not np.isfinite(states).all():
        raise ValueError("Expected nonempty finite raw [T,16] states")
    for sl in (slice(3, 7), slice(10, 14)):
        if np.any(np.linalg.norm(states[:, sl], axis=-1) < 1e-8):
            raise ValueError("Degenerate observed quaternion")
    base = quaternion_matrix(states[:, 3:7])
    palm = quaternion_matrix(states[:, 10:14]) @ HAND_TO_PALM
    points = np.zeros((len(states), 4, 3))
    points[:, 0, 0] = -states[:, 14] - PAD_LATERAL
    points[:, 1, 0] = -states[:, 15] + PAD_LATERAL
    points[:, :2, 2] = PAD_Z
    points[:, 2, 0] = .04
    points[:, 3, 1] = .04
    arm = points @ palm.swapaxes(-2, -1) + states[:, None, 7:10]
    center = states[:, :3]
    heading = center + .5 * base[:, :, 0]
    return arm, base, np.stack((center, heading), axis=1)


def metric_node(geometry, starts, horizon):
    arm, base, chassis = geometry
    if horizon == 0:
        origin = arm[starts, :2].mean(axis=1)
        local = arm[starts] - origin[:, None]
        body = np.zeros((len(starts), 4))
    else:
        future = starts + horizon
        local = arm[future] - arm[starts]
        body = ((chassis[future] - chassis[starts]) @ base[starts])[:, :, :2].reshape(-1, 4)
    return np.concatenate((local.reshape(-1, 12), body), axis=-1).astype(np.float32)


def window_targets(states, starts=None):
    geometry = episode_geometry(states)
    starts = np.arange(len(states)) if starts is None else np.asarray(starts, dtype=np.int64).reshape(-1)
    if np.any((starts < 0) | (starts >= len(states))):
        raise ValueError("Start outside the episode")
    target = np.zeros((len(starts), len(NODES), 16), np.float32)
    valid = np.broadcast_to((starts[:, None] + NODES < len(states))[:, :, None], target.shape).copy()
    valid[:, 0, 12:] = False
    for j, horizon in enumerate(NODES):
        use = starts + horizon < len(states)
        target[use, j, :] = metric_node(geometry, starts[use], horizon)
    return target, valid


def encode_state_window(states, scale):
    x, valid = window_targets(states, [0])
    return np.where(valid[0], x[0] / scale, 0.), valid[0]
