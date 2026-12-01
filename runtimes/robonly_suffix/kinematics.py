"""PandaOmron geometry from the raw LeRobot base, EEF and finger observations (metres)."""
import numpy as np

NODES = np.array([0, 1, 2, 3, 4, 5, 10, 25, 50], dtype=np.int64)
# PandaOmron gripper mounting quaternion [w,x,y,z] = [.707107,0,0,-.707107].
# The observed relative EEF quaternion describes the hand; its position is the grip site.
HAND_TO_PALM = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
PAD_Z = .0524 + .056 - .015 - .097
PAD_LATERAL = .0085 - .005

def quaternion_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q/n, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(q.shape[:-1]+(3,3))

def robot_points_from_raw_state(raw_state_16d):
    """Return the four world-space points. Accepts [16] or [...,16], in raw parquet order."""
    s = np.asarray(raw_state_16d, dtype=np.float64)
    if s.shape[-1] != 16:
        raise ValueError("Expected finite raw 16-dimensional observations")
    base = quaternion_matrix(s[...,3:7])
    palm = base @ quaternion_matrix(s[...,10:14]) @ HAND_TO_PALM
    site = s[...,:3] + (base @ s[...,7:10,None])[...,0]
    points = np.zeros(s.shape[:-1]+(4,3), np.float64)
    points[...,0,0] = -s[...,14] - PAD_LATERAL
    points[...,1,0] = -s[...,15] + PAD_LATERAL
    points[...,:2,2] = PAD_Z
    points[...,2,0] = .04
    points[...,3,1] = .04
    return points @ np.swapaxes(palm,-1,-2) + site[...,None,:]

def window_xyz(states, starts=None):
    """Fixed start axes/origin; out-of-episode nodes have zero values and false masks."""
    states = np.asarray(states)
    if states.ndim != 2 or not len(states):
        raise ValueError("Expected a nonempty episode")
    starts = np.arange(len(states)) if starts is None else np.atleast_1d(starts).astype(np.int64)
    if np.any((starts < 0) | (starts >= len(states))):
        raise ValueError("Window start outside episode")
    return indexed_xyz(robot_points_from_raw_state(states),quaternion_matrix(states[:,3:7]),starts)

def indexed_xyz(points, base, starts):
    target = starts[:,None] + NODES
    valid = target < len(points)
    origin = points[starts,:2].mean(axis=1)
    xyz = (points[np.minimum(target,len(points)-1)] - origin[:,None,None,:]) @ base[starts,None]
    return np.where(valid[:,:,None,None],xyz,0.).astype(np.float32),valid

def encode_state_window(states, low, span):
    """Encode a single on-demand Arrow slice with up to 51 states."""
    valid = NODES < len(states)
    poses = states[np.minimum(NODES, len(states) - 1)]
    points = robot_points_from_raw_state(poses)
    local = (points - points[0, :2].mean(axis=0)) @ quaternion_matrix(states[0, 3:7])
    metric = local.reshape(9, 12).astype(np.float32)
    metric[1:] -= metric[:1]
    return np.where(valid[:, None], 2 * (metric - low) / span - 1, 0.), valid

def encode(xyz, valid, stats):
    delta = xyz.copy()
    delta[:,1:] -= xyz[:,:1]
    low, high = (np.asarray(stats[k],dtype=np.float32) for k in ('lower','upper'))
    if low.shape != (9,12) or high.shape != low.shape or not (high>low).all():
        raise ValueError("Invalid RobotOnly normalization bounds")
    encoded = 2*(delta.reshape(-1,9,12)-low)/(high-low)-1
    return np.where(valid[:,:,None],encoded,0.).astype(np.float32)
