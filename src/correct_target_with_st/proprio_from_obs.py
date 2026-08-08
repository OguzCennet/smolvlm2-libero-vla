from __future__ import annotations

from typing import Any

import numpy as np


STATE_DIM = 8


def quat_xyzw_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion to 3-D axis-angle coordinates."""
    quat = np.asarray(quat, dtype=np.float64).reshape(-1).copy()

    if quat.shape != (4,):
        raise ValueError(
            f"Expected quaternion shape (4,), got {quat.shape}"
        )

    if not np.all(np.isfinite(quat)):
        raise ValueError("Quaternion contains non-finite values.")

    norm = np.linalg.norm(quat)

    if norm < 1e-8:
        raise ValueError("Quaternion has near-zero norm.")

    quat /= norm

    w = float(np.clip(quat[3], -1.0, 1.0))

    den = np.sqrt(max(0.0, 1.0 - w * w))

    if np.isclose(den, 0.0, atol=1e-12):
        return np.zeros(3, dtype=np.float64)

    angle = 2.0 * np.arccos(w)
    axis = quat[:3] / den

    return axis * angle


def proprio_from_libero_obs(
    obs: dict[str, Any],
) -> np.ndarray:
    """
    Construct the exact 8-D training state:

        eef_pos(3)
        + eef_axis_angle(3)
        + gripper_qpos(2)
    """

    required = (
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    )

    missing = [key for key in required if key not in obs]

    if missing:
        raise KeyError(
            f"Missing LIBERO fields: {missing}. "
            f"Available keys: {sorted(obs.keys())}"
        )

    eef_pos = np.asarray(
        obs["robot0_eef_pos"],
        dtype=np.float64,
    ).reshape(-1)

    eef_quat = np.asarray(
        obs["robot0_eef_quat"],
        dtype=np.float64,
    ).reshape(-1)

    gripper_qpos = np.asarray(
        obs["robot0_gripper_qpos"],
        dtype=np.float64,
    ).reshape(-1)

    if eef_pos.shape != (3,):
        raise ValueError(
            f"Expected eef_pos shape (3,), got {eef_pos.shape}"
        )

    if eef_quat.shape != (4,):
        raise ValueError(
            f"Expected eef_quat shape (4,), got {eef_quat.shape}"
        )

    if gripper_qpos.shape != (2,):
        raise ValueError(
            f"Expected gripper_qpos shape (2,), got {gripper_qpos.shape}"
        )

    eef_axis_angle = quat_xyzw_to_axis_angle(eef_quat)

    state = np.concatenate(
        [
            eef_pos,
            eef_axis_angle,
            gripper_qpos,
        ]
    ).astype(np.float32)

    if state.shape != (STATE_DIM,):
        raise RuntimeError(
            f"Expected state shape (8,), got {state.shape}"
        )

    if not np.all(np.isfinite(state)):
        raise ValueError("State contains non-finite values.")

    return state
