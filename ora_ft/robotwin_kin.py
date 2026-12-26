"""Kinematics of RoboTwin 2.0's aloha-agilex (two ARX5 arms) for Ora's native 20-D contract. NumPy only, so the
simulator's environment can import the file alone.

A pose is the arm's tool centre point (TCP): 0.12 m along link 6's x axis, RoboTwin's `gripper_bias`, the point its
`get_*_tcp_pose` reports. It is written in the arm's own base frame (x forward, y left, z up), the frame a bimanual station
like Ora's YAM uses for each arm. Joint chain from embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf (both arms
share it; only the bases differ).

Ora's 20-D layout per arm (left 0:10, right 10:20): position (3), the first two columns of the rotation matrix (6), gripper
(1 open, 0 closed, as RoboTwin's own gripper values). RoboTwin's 14-D layout: per arm 6 joints and the gripper.
"""

import numpy as np


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = _rpy(*rpy), xyz
    return t


# joint origins (xyz, rpy) and axes, fl_joint1..6 = fr_joint1..6
CHAIN = [((0, 0, 0.058), (0, 0, 0), 2), ((0.025013, 0.00060169, 0.042), (0, 0, 0), 1),
         ((-0.26396, 0.0044548, 0), (-3.1416, 0, -0.015928), 1), ((0.246, -0.00025, -0.06), (0, 0, 0), 1),
         ((0.06775, 0.0015, -0.0855), (0, 0, -0.015928), 2), ((0.03095, 0, 0.0855), (-3.1416, 0, 0), 0)]
ORIGINS = np.stack([_tf(x, r) for x, r, _ in CHAIN])
AXES = [a for *_, a in CHAIN]
TCP = 0.12
# base links in the robot's footprint frame
BASES = {"left": _tf((0.2305, 0.297, 0.782), (0, 0, 0.02)), "right": _tf((0.2315, -0.3063, 0.781), (0, 0, 0.01))}
ARMS = ((slice(0, 6), 6, slice(0, 10)), (slice(7, 13), 13, slice(10, 20)))


def _rot(axis: int, q: np.ndarray) -> np.ndarray:
    c, s = np.cos(q), np.sin(q)
    t = np.zeros(q.shape + (4, 4))
    t[..., 3, 3] = t[..., axis, axis] = 1
    i, j = [k for k in range(3) if k != axis]
    sign = -1 if axis == 1 else 1  # rotation about y: [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    t[..., i, i], t[..., j, j], t[..., i, j], t[..., j, i] = c, c, -s * sign, s * sign
    return t


def fk(q6, jacobian: bool = False):
    """Joint angles (..., 6) -> TCP poses (..., 4, 4) in the arm's base frame, and the (..., 6, 6) Jacobian
    [linear; angular] in that frame."""
    q6 = np.asarray(q6, dtype=np.float64)
    t = np.broadcast_to(np.eye(4), q6.shape[:-1] + (4, 4)).copy()
    points, axes = [], []
    for i in range(6):
        t = t @ ORIGINS[i]
        points.append(t[..., :3, 3].copy())
        axes.append(t[..., :3, AXES[i]].copy())
        t = t @ _rot(AXES[i], q6[..., i])
    t[..., :3, 3] += TCP * t[..., :3, 0]
    if not jacobian:
        return t
    j = np.zeros(q6.shape[:-1] + (6, 6))
    for i in range(6):
        j[..., :3, i] = np.cross(axes[i], t[..., :3, 3] - points[i])
        j[..., 3:, i] = axes[i]
    return t, j


def _log(r: np.ndarray) -> np.ndarray:
    """Rotation vectors of rotation matrices (..., 3, 3), for the small rotations of an IK step."""
    angle = np.arccos(np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    v = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    s = np.sin(angle)
    return v * np.where(s > 1e-9, angle / (2 * np.where(s > 1e-9, s, 1)), 0.5)[..., None]


def ik(target: np.ndarray, q0: np.ndarray, iterations: int = 50, damping: float = 1e-6):
    """TCP poses (..., 4, 4) in the base frame -> joint angles (..., 6), by damped least squares from the warm start q0.
    Returns the joints and the remaining position (m) and rotation (rad) errors."""
    q = np.array(q0, dtype=np.float64)
    for _ in range(iterations):
        t, j = fk(q, jacobian=True)
        e = np.concatenate([target[..., :3, 3] - t[..., :3, 3], _log(target[..., :3, :3] @ np.swapaxes(t[..., :3, :3], -1, -2))], -1)
        if np.abs(e[..., :3]).max() < 1e-6 and np.abs(e[..., 3:]).max() < 1e-5:
            break
        jt = np.swapaxes(j, -1, -2)
        step = (jt @ np.linalg.solve(j @ jt + damping * np.eye(6), e[..., None]))[..., 0]
        q = q + np.clip(step, -0.2, 0.2)
    t = fk(q)
    e = np.concatenate([target[..., :3, 3] - t[..., :3, 3], _log(target[..., :3, :3] @ np.swapaxes(t[..., :3, :3], -1, -2))], -1)
    return q, np.linalg.norm(e[..., :3], axis=-1), np.linalg.norm(e[..., 3:], axis=-1)


def rot6d(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def rot6d_to_matrix(six: np.ndarray) -> np.ndarray:
    first = six[..., :3] / np.linalg.norm(six[..., :3], axis=-1, keepdims=True)
    third = np.cross(first, six[..., 3:])
    third /= np.linalg.norm(third, axis=-1, keepdims=True)
    return np.stack([first, np.cross(third, first), third], axis=-1)


def native20(joint14, block: int = 500_000) -> np.ndarray:
    """RoboTwin joints and grippers (..., 14) -> Ora's 20-D poses (..., 20), in blocks to bound memory."""
    j = np.asarray(joint14, dtype=np.float64)
    flat = j.reshape(-1, 14)
    out = np.zeros((len(flat), 20), dtype=np.float32)
    for s in range(0, len(flat), block):
        part = flat[s : s + block]
        for joints, grip, cols in ARMS:
            t = fk(part[:, joints])
            out[s : s + block, cols] = np.concatenate([t[:, :3, 3], rot6d(t[:, :3, :3]), part[:, grip : grip + 1]], -1)
    return out.reshape(*j.shape[:-1], 20)


def pose_matrix(arm20: np.ndarray) -> np.ndarray:
    """One arm's 10 values (..., 10) -> poses (..., 4, 4)."""
    t = np.zeros(arm20.shape[:-1] + (4, 4))
    t[..., :3, :3], t[..., :3, 3], t[..., 3, 3] = rot6d_to_matrix(arm20[..., 3:9].astype(np.float64)), arm20[..., :3], 1
    return t


def joint14(target20: np.ndarray, current14: np.ndarray):
    """Absolute 20-D targets (..., 20) -> 14-D joint targets by IK from the current joints (..., 14); grippers clipped to
    [0, 1]. Returns the targets and the largest remaining position (m) and rotation (rad) errors."""
    target20 = np.asarray(target20, dtype=np.float64)
    current = np.broadcast_to(np.asarray(current14, dtype=np.float64), target20.shape[:-1] + (14,))
    out = np.array(current, dtype=np.float64)
    worst = [0.0, 0.0]
    for joints, grip, cols in ARMS:
        q, ep, er = ik(pose_matrix(target20[..., cols]), current[..., joints])
        out[..., joints], out[..., grip] = q, np.clip(target20[..., cols][..., 9], 0, 1)
        worst = [max(worst[0], float(np.max(ep))), max(worst[1], float(np.max(er)))]
    return out.astype(np.float32), worst


def footprint(arm: str, pose: np.ndarray) -> np.ndarray:
    """A pose in an arm's base frame -> the robot's footprint frame."""
    return BASES[arm] @ pose
