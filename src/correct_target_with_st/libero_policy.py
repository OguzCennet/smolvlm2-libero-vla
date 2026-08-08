from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

# -------------------------------------------------------------------------
# IMPORTANT:
# Load the VLA / Transformers / Triton stack BEFORE importing robosuite.
#
# On this cluster, importing LIBERO / OSMesa first and then triggering
# Transformers -> torch._dynamo -> Triton causes a native-library segfault.
# -------------------------------------------------------------------------
from inference.compare_inference_full_validation import (
    ModelSpec,
    load_policy,
    resolve_dtype,
)

from correct_target_with_st.proprio_collator import (
    ProprioCorrectTargetInferenceCollator,
)

from correct_target.constrained_generation import (
    generate_seven_action_tokens,
    decode_generated_tokens,
)

# Safe only after the PyTorch / Transformers stack above has been loaded.
import robosuite.utils.transform_utils as T


def _to_pil_rgb(image: Any) -> Image.Image:
    """
    Convert an already orientation-corrected LIBERO observation image
    to an RGB PIL image.

    Important:
        The provided LIBERO evaluator already rotates the simulator
        observations to match the libero_goal_image dataset orientation.
        Therefore this function must NOT rotate or flip the image.
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    array = np.asarray(image)

    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            "Expected an HxWx3 image, "
            f"but received shape {array.shape}"
        )

    if array.dtype != np.uint8:
        array = np.clip(
            array,
            0,
            255,
        ).astype(np.uint8)

    return Image.fromarray(array).convert("RGB")


def _move_batch(
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """
    Move an inference batch to the model device.

    Floating-point tensors use the model inference dtype.
    Integer tensors such as input_ids remain integer-valued.
    """
    output: dict[str, torch.Tensor] = {}

    for key, value in batch.items():
        if value.is_floating_point():
            output[key] = value.to(
                device=device,
                dtype=dtype,
            )
        else:
            output[key] = value.to(
                device=device,
            )

    return output


def _reconstruct_training_proprio(
    obs: dict,
) -> np.ndarray:
    """
    Reconstruct the exact 8-D proprioceptive representation used by the
    training dataset.

    Training representation:

        [
            eef_pos_x,
            eef_pos_y,
            eef_pos_z,
            eef_axis_angle_x,
            eef_axis_angle_y,
            eef_axis_angle_z,
            gripper_qpos_0,
            gripper_qpos_1,
        ]

    LIBERO's `robot0_proprio-state` is a 39-D vector containing additional
    joint positions, joint velocities, trigonometric joint features, etc.
    That 39-D vector must NOT be fed directly to this model.
    """
    required = (
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    )

    missing = [
        key
        for key in required
        if key not in obs
    ]

    if missing:
        raise KeyError(
            "LIBERO observation is missing proprioceptive fields: "
            f"{missing}"
        )

    eef_pos = np.asarray(
        obs["robot0_eef_pos"],
        dtype=np.float32,
    ).reshape(3)

    eef_quat = np.asarray(
        obs["robot0_eef_quat"],
        dtype=np.float32,
    ).reshape(4)

    eef_axis_angle = np.asarray(
        T.quat2axisangle(eef_quat),
        dtype=np.float32,
    ).reshape(3)

    gripper_qpos = np.asarray(
        obs["robot0_gripper_qpos"],
        dtype=np.float32,
    ).reshape(2)

    proprio = np.concatenate(
        [
            eef_pos,
            eef_axis_angle,
            gripper_qpos,
        ],
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    if proprio.shape != (8,):
        raise RuntimeError(
            "Reconstructed proprioceptive state has "
            f"shape {proprio.shape}; expected (8,)."
        )

    if not np.all(np.isfinite(proprio)):
        raise ValueError(
            "Reconstructed proprioceptive state contains NaN or Inf."
        )

    return proprio


def build_policy(
    checkpoint_dir: str,
    device: str = "cuda",
    dtype: str = "bfloat16",
):
    """
    Build the callable required by the provided LIBERO evaluator.

    Required evaluator contract:

        policy(
            obs: dict,
            instruction: str,
        ) -> np.ndarray

    Output:
        shape: (7,)
        range: [-1, 1]
    """
    checkpoint = Path(
        checkpoint_dir
    ).expanduser().resolve()

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpoint}"
        )

    target_device = torch.device(device)

    if (
        target_device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False."
        )

    target_dtype = resolve_dtype(
        dtype,
        target_device,
    )

    spec = ModelSpec(
        name="correct_target_with_st_closed_loop",
        checkpoint=checkpoint,
        input_mode="proprio",
    )

    loaded, metadata = load_policy(
        spec,
        device=target_device,
        dtype=target_dtype,
        local_files_only=False,
    )

    # This is the prompt-only collator corresponding to the
    # correct_target_with_st training formulation.
    collator = ProprioCorrectTargetInferenceCollator(
        processor=loaded.processor,
    )

    print()
    print("=== LIBERO POLICY READY ===")
    print("checkpoint:", checkpoint)
    print("base model:", metadata["base_model"])
    print(
        "action IDs:",
        metadata["action_token_id_min"],
        "..",
        metadata["action_token_id_max"],
    )
    print(
        "action token count:",
        metadata["action_token_count"],
    )
    print("device:", loaded.device)
    print("dtype:", loaded.dtype)

    def policy(
        obs: dict,
        instruction: str,
    ) -> np.ndarray:
        """
        Predict one closed-loop LIBERO action from the current observation.

        This function is called again after every environment transition,
        so the images and proprioceptive state always correspond to the
        current simulator timestep.
        """
        image_keys = (
            "agentview_image",
            "robot0_eye_in_hand_image",
        )

        missing_images = [
            key
            for key in image_keys
            if key not in obs
        ]

        if missing_images:
            raise KeyError(
                "LIBERO observation is missing image fields: "
                f"{missing_images}"
            )

        # -------------------------------------------------------------
        # Reconstruct exactly the same 8-D state representation used
        # during training:
        #
        #   eef position      : 3
        #   eef axis-angle    : 3
        #   gripper qpos      : 2
        #                      ---
        #                       8
        #
        # Do NOT use robot0_proprio-state directly: it is 39-D.
        # -------------------------------------------------------------
        proprio = _reconstruct_training_proprio(
            obs
        )

        # IMPORTANT:
        # evaluate_libero.py has already corrected the orientation of
        # both simulator camera images. No additional rotation is applied.
        sample = {
            "external_image": _to_pil_rgb(
                obs["agentview_image"]
            ),
            "wrist_image": _to_pil_rgb(
                obs["robot0_eye_in_hand_image"]
            ),
            "proprio_state": proprio,
            "instruction": str(instruction),
        }

        batch = collator(
            [sample]
        )

        batch = _move_batch(
            batch,
            device=loaded.device,
            dtype=loaded.dtype,
        )

        # Exactly seven autoregressive action-token predictions.
        #
        # At each generation step, logits are restricted to the
        # registered 256 action-token IDs.
        generated = generate_seven_action_tokens(
            loaded.model,
            batch,
            action_token_ids=loaded.action_token_ids,
        )

        tokens = decode_generated_tokens(
            generated.token_ids,
            tokenizer=loaded.processor.tokenizer,
        )[0]

        if len(tokens) != 7:
            raise RuntimeError(
                "Constrained decoder returned "
                f"{len(tokens)} tokens instead of 7: {tokens}"
            )

        # Decode the discrete OpenVLA-style action tokens using the
        # checkpoint-local action-tokenizer statistics loaded by
        # load_policy().
        action = np.asarray(
            loaded.action_tokenizer.decode(
                tokens
            ),
            dtype=np.float64,
        ).reshape(7)

        # LIBERO evaluator contract requires actions in [-1, 1].
        action = np.clip(
            action,
            -1.0,
            1.0,
        )

        # Keep gripper decoding consistent with the current offline
        # inference/evaluation implementation.
        action[6] = (
            1.0
            if action[6] >= 0.0
            else -1.0
        )

        if action.shape != (7,):
            raise RuntimeError(
                "Policy produced invalid action shape: "
                f"{action.shape}"
            )

        if not np.all(np.isfinite(action)):
            raise RuntimeError(
                "Policy produced a non-finite action: "
                f"{action}"
            )

        return action

    return policy