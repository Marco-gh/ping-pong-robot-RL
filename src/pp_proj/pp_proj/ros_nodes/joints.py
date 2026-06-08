"""Joint-space helpers shared by the ROS/Gazebo adapter and diagnostics."""

from __future__ import annotations

import numpy as np

from pp_proj.launch.config import JOINT_LIMITS, JOINT_NAMES


MUJOCO_HOME_QPOS = np.array(
    [0.0, 0.5, -1.8, 0.0, 0.0, 0.0],
    dtype=np.float64,
)

MUJOCO_JOINT_LOW = np.array(
    [-3.14, -3.14, -3.14, -1.6, -1.6, -1.6],
    dtype=np.float64,
)
MUJOCO_JOINT_HIGH = np.array(
    [3.14, 3.14, 3.14, 1.6, 1.6, 1.6],
    dtype=np.float64,
)
GAZEBO_HOME_QPOS = np.array(
    [0.0, -0.5, 1.8, 0.0, 0.0, -np.pi],
    dtype=np.float64,
)

GAZEBO_JOINT_LOW = np.array(
    [JOINT_LIMITS[name][0] for name in JOINT_NAMES],
    dtype=np.float64,
)
GAZEBO_JOINT_HIGH = np.array(
    [JOINT_LIMITS[name][1] for name in JOINT_NAMES],
    dtype=np.float64,
)


def wrap_pi(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return (q + np.pi) % (2.0 * np.pi) - np.pi


def mujoco_to_gazebo_joints(q_mujoco: np.ndarray) -> np.ndarray:
    """Convert policy/MuJoCo joint order and signs to the SDF convention."""
    q = np.asarray(q_mujoco, dtype=np.float64).reshape(len(JOINT_NAMES))
    q_gazebo = np.array(
        [q[0], -q[1], -q[2], -q[3], -q[4], q[5] - np.pi],
        dtype=np.float64,
    )
    q_gazebo[:5] = wrap_pi(q_gazebo[:5])
    return q_gazebo


def gazebo_to_mujoco_joints(q_gazebo: np.ndarray) -> np.ndarray:
    """Convert SDF/Gazebo joint values back to the policy convention."""
    q = np.asarray(q_gazebo, dtype=np.float64).reshape(len(JOINT_NAMES))
    q_mujoco = np.array(
        [q[0], -q[1], -q[2], -q[3], -q[4], q[5] + np.pi],
        dtype=np.float64,
    )
    q_mujoco[:5] = wrap_pi(q_mujoco[:5])
    return q_mujoco


def clip_mujoco_joints(q: np.ndarray) -> np.ndarray:
    return np.clip(q, MUJOCO_JOINT_LOW, MUJOCO_JOINT_HIGH)


def clip_gazebo_joints(q: np.ndarray) -> np.ndarray:
    return np.clip(q, GAZEBO_JOINT_LOW, GAZEBO_JOINT_HIGH)


def closest_equivalent_gazebo_joints(q: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Choose the 2*pi-equivalent joint value nearest to reference when allowed."""
    q = np.asarray(q, dtype=np.float64).copy()
    reference = np.asarray(reference, dtype=np.float64).copy()

    for i in range(len(JOINT_NAMES)):
        if GAZEBO_JOINT_HIGH[i] - GAZEBO_JOINT_LOW[i] < (2.0 * np.pi - 0.05):
            continue

        candidate = reference[i] + wrap_pi(q[i] - reference[i])
        if GAZEBO_JOINT_LOW[i] - 1e-6 <= candidate <= GAZEBO_JOINT_HIGH[i] + 1e-6:
            q[i] = candidate

    return q
