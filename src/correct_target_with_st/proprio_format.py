from __future__ import annotations

from typing import Sequence

import numpy as np


STATE_DIM = 8


def format_proprio_state(
    state: Sequence[float] | np.ndarray,
    *,
    decimals: int = 5,
) -> str:
    """
    Convert the verified LIBERO 8-D proprioceptive state into a
    deterministic textual representation.

    Layout:
      0:3 -> absolute end-effector position
      3:6 -> absolute axis-angle rotation vector
      6:8 -> gripper finger positions

    Important:
      - rotation is NOT a quaternion
      - finger positions are NOT the gripper action command
    """

    state = np.asarray(state, dtype=np.float32).reshape(-1)

    if state.shape != (STATE_DIM,):
        raise ValueError(
            f"Expected proprio_state shape (8,), got {state.shape}."
        )

    if not np.all(np.isfinite(state)):
        raise ValueError("proprio_state contains non-finite values.")

    def f(value: float) -> str:
        return f"{float(value):+.{decimals}f}"

    return (
        "Current robot proprioceptive state:\n"
        f"EEF position: [{f(state[0])}, {f(state[1])}, {f(state[2])}]\n"
        f"EEF axis-angle rotation: "
        f"[{f(state[3])}, {f(state[4])}, {f(state[5])}]\n"
        f"Gripper finger positions: "
        f"[{f(state[6])}, {f(state[7])}]"
    )


def instruction_with_proprio(
    instruction: str,
    state: Sequence[float] | np.ndarray,
) -> str:
    instruction = str(instruction).strip()

    return (
        f"{instruction}\n\n"
        f"{format_proprio_state(state)}"
    )
