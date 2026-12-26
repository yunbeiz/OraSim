"""Action spaces: how a single-arm benchmark's states and actions are written for Ora.

`delta7`    LIBERO's own 7-D action (OSC end-effector delta, gripper) with a newly trained action codec, and the 8-D state.
`native20`  Ora's released contract: per arm [x, y, z, 6-D rotation, gripper], poses relative to the state of the step,
            with the released codec. The Franka takes the left arm's slot and the right arm stays still.
`joint14`   RoboTwin 2.0's own 14-D joint targets (per arm 6 joints and a gripper, 1 open) with a newly trained codec. The
            joints are written relative to the state at the start of the chunk, the grippers as they are.

LIBERO's controller (robosuite OSC_POSE) adds 0.05 m x action to the current position and left-multiplies the current
rotation by a 0.5 rad x action axis-angle rotation, so a target pose is recovered exactly from a frame's state and action,
and turned back into an action from the current state. Left-multiplied rotations make this independent of the fixed
offset between robosuite's end-effector body (which the state reports) and the controller's site.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

POS_SCALE, ROT_SCALE, FINGER_OPEN = 0.05, 0.5, 0.04
LEFT, RIGHT = slice(0, 10), slice(10, 20)
IDENTITY6 = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)


JOINTS14 = np.array([True] * 6 + [False] + [True] * 6 + [False])


def joint_relative(target14: np.ndarray, anchor14: np.ndarray) -> np.ndarray:
    """Joint targets (..., 14) relative to the state at the start of their chunk; grippers unchanged."""
    return np.where(JOINTS14, target14 - anchor14, target14).astype(np.float32)


def joint_absolute(relative14: np.ndarray, anchor14: np.ndarray) -> np.ndarray:
    return np.where(JOINTS14, relative14 + anchor14, np.clip(relative14, 0, 1)).astype(np.float32)


def rot6d(matrix: np.ndarray) -> np.ndarray:
    """First two columns of rotation matrices (..., 3, 3), as Ora writes rotations."""
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def rot6d_to_matrix(six: np.ndarray) -> np.ndarray:
    first = six[..., :3] / np.linalg.norm(six[..., :3], axis=-1, keepdims=True)
    third = np.cross(first, six[..., 3:])
    third /= np.linalg.norm(third, axis=-1, keepdims=True)
    return np.stack([first, np.cross(third, first), third], axis=-1)


def _bimanual(pos: np.ndarray, matrix: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    out = np.zeros((*pos.shape[:-1], 20), dtype=np.float32)
    out[..., 0:3], out[..., 3:9], out[..., 9] = pos, rot6d(matrix), gripper
    out[..., 13:19], out[..., 19] = IDENTITY6, 1.0  # the idle arm: a fixed pose, gripper open
    return out


def native_state(state8: np.ndarray) -> np.ndarray:
    """LIBERO state [pos, axis-angle, finger qpos x2] -> Ora's 20-D state (gripper: 1 open, 0 closed)."""
    if state8.shape[-1] == 20:  # already Ora's layout (RoboTwin: robotwin_kin.native20)
        return np.asarray(state8, dtype=np.float32)
    matrix = R.from_rotvec(state8[..., 3:6].reshape(-1, 3)).as_matrix().reshape(*state8.shape[:-1], 3, 3)
    return _bimanual(state8[..., :3], matrix, np.clip(state8[..., 6] / FINGER_OPEN, 0, 1))


def native_target(state8: np.ndarray, action7: np.ndarray) -> np.ndarray:
    """The absolute pose each LIBERO action commands from its frame's state, in Ora's 20-D layout."""
    flat = state8.reshape(-1, 8).astype(np.float64)
    act = action7.reshape(-1, 7).astype(np.float64)
    matrix = (R.from_rotvec(ROT_SCALE * act[:, 3:6]) * R.from_rotvec(flat[:, 3:6])).as_matrix()
    out = _bimanual(flat[:, :3] + POS_SCALE * act[:, :3], matrix, (1 - act[:, 6]) / 2)
    return out.reshape(*state8.shape[:-1], 20)


def target_to_action(target20: np.ndarray, state8: np.ndarray) -> np.ndarray:
    """The LIBERO action that commands an absolute target pose from the current state (one frame)."""
    pos = (target20[:3] - state8[:3]) / POS_SCALE
    delta = R.from_matrix(rot6d_to_matrix(target20[3:9])) * R.from_rotvec(state8[3:6]).inv()
    gripper = -1.0 if target20[9] > 0.5 else 1.0
    return np.concatenate([np.clip(np.concatenate([pos, delta.as_rotvec() / ROT_SCALE]), -1, 1), [gripper]]).astype(np.float32)


def relative_chunk(target20: np.ndarray, anchor20: np.ndarray) -> np.ndarray:
    """Poses (T, 20) relative to the 20-D state of their step, as the released codec encodes them."""
    out = target20.copy()
    for arm in (0, 10):
        out[..., arm : arm + 3] = target20[..., arm : arm + 3] - anchor20[..., arm : arm + 3]
        rel = rot6d_to_matrix(target20[..., arm + 3 : arm + 9]) @ np.swapaxes(rot6d_to_matrix(anchor20[..., arm + 3 : arm + 9]), -1, -2)
        out[..., arm + 3 : arm + 9] = rot6d(rel)
    return out


def absolute_chunk(relative20: np.ndarray, anchor20: np.ndarray) -> np.ndarray:
    """The inverse of `relative_chunk`."""
    out = relative20.copy()
    for arm in (0, 10):
        out[..., arm : arm + 3] = anchor20[..., arm : arm + 3] + relative20[..., arm : arm + 3]
        out[..., arm + 3 : arm + 9] = rot6d(rot6d_to_matrix(relative20[..., arm + 3 : arm + 9]) @ rot6d_to_matrix(anchor20[..., arm + 3 : arm + 9]))
    return out
