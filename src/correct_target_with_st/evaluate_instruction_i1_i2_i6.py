from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from correct_target_with_st.verify_instruction_sensitivity_pipeline import (
    PROJECT_ROOT,
    CHECKPOINT,
    DATASET_ROOT,
    VALIDATION_MANIFEST,
    load_interventions,
    run_condition,
    decode_bins,
)

from correct_target_with_st.proprio_collator import (
    ProprioCorrectTargetInferenceCollator,
)

from inference.compare_inference_full_validation import (
    ModelSpec,
    load_policy,
    resolve_dtype,
)

from utils.libero_openvla_style_data import (
    LiberoGoalDataset,
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/task2"
    / "instruction_sensitivity_epoch_04"
)

CONDITIONS = (
    "instruction_1",
    "instruction_2",
    "instruction_6",
)

CONDITION_NAMES = {
    "instruction_1": "correct",
    "instruction_2": "wrong_action",
    "instruction_6": "null_instruction",
}

ACTION_NAMES = (
    "dx",
    "dy",
    "dz",
    "drx",
    "dry",
    "drz",
    "gripper",
)

BATCH_SIZE = 4


def harden_gripper(action: np.ndarray) -> np.ndarray:
    action = np.asarray(
        action,
        dtype=np.float64,
    ).copy()

    action[..., 6] = np.where(
        action[..., 6] >= 0.0,
        1.0,
        -1.0,
    )

    return action


def decode_all(
    action_tokenizer,
    bins: np.ndarray,
) -> np.ndarray:
    actions = np.stack(
        [
            decode_bins(
                action_tokenizer,
                row,
            )
            for row in bins
        ],
        axis=0,
    )

    return harden_gripper(
        actions
    )


def collect_targets(
    dataset,
    action_tokenizer,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    actions = []
    bins = []
    task_indices = []
    episode_indices = []
    frame_indices = []

    for index in range(len(dataset)):
        sample = dataset[index]

        action = np.asarray(
            sample["action"],
            dtype=np.float64,
        ).reshape(7)

        actions.append(action)

        bins.append(
            np.asarray(
                action_tokenizer.quantize(
                    action
                ),
                dtype=np.int64,
            ).reshape(7)
        )

        task_indices.append(
            int(sample["task_index"])
        )

        episode_indices.append(
            int(sample["episode_index"])
        )

        frame_indices.append(
            int(sample["frame_index"])
        )

    return (
        np.stack(actions, axis=0),
        np.stack(bins, axis=0),
        np.asarray(
            task_indices,
            dtype=np.int64,
        ),
        np.asarray(
            episode_indices,
            dtype=np.int64,
        ),
        np.asarray(
            frame_indices,
            dtype=np.int64,
        ),
    )


def performance_metrics(
    *,
    predicted_actions: np.ndarray,
    predicted_bins: np.ndarray,
    target_actions: np.ndarray,
    target_bins: np.ndarray,
) -> dict[str, Any]:

    abs_error = np.abs(
        predicted_actions
        - target_actions
    )

    token_correct = (
        predicted_bins
        == target_bins
    )

    predicted_gripper = np.where(
        predicted_actions[:, 6] >= 0,
        1,
        -1,
    )

    target_gripper = np.where(
        target_actions[:, 6] >= 0,
        1,
        -1,
    )

    result = {
        "samples": int(
            len(target_actions)
        ),

        "token_accuracy": float(
            token_correct.mean()
        ),

        "exact_7_token_accuracy": float(
            token_correct.all(
                axis=1
            ).mean()
        ),

        "continuous_mae_6d": float(
            abs_error[:, :6].mean()
        ),

        "continuous_rmse_6d": float(
            np.sqrt(
                np.mean(
                    (
                        predicted_actions[:, :6]
                        - target_actions[:, :6]
                    ) ** 2
                )
            )
        ),

        "translation_mae": float(
            abs_error[:, :3].mean()
        ),

        "translation_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        predicted_actions[:, :3]
                        - target_actions[:, :3]
                    ) ** 2
                )
            )
        ),

        "rotation_mae": float(
            abs_error[:, 3:6].mean()
        ),

        "rotation_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        predicted_actions[:, 3:6]
                        - target_actions[:, 3:6]
                    ) ** 2
                )
            )
        ),

        "gripper_accuracy": float(
            (
                predicted_gripper
                == target_gripper
            ).mean()
        ),

        "per_dimension_mae": {
            ACTION_NAMES[d]: float(
                abs_error[:, d].mean()
            )
            for d in range(7)
        },

        "per_dimension_token_accuracy": {
            ACTION_NAMES[d]: float(
                token_correct[:, d].mean()
            )
            for d in range(7)
        },
    }

    return result


def sensitivity_metrics(
    *,
    reference_actions: np.ndarray,
    reference_bins: np.ndarray,
    intervention_actions: np.ndarray,
    intervention_bins: np.ndarray,
) -> dict[str, Any]:

    token_changed = (
        reference_bins
        != intervention_bins
    )

    action_shift = np.abs(
        intervention_actions
        - reference_actions
    )

    result = {
        "any_token_change_rate": float(
            token_changed.any(
                axis=1
            ).mean()
        ),

        "token_change_rate": float(
            token_changed.mean()
        ),

        "mean_continuous_action_shift_6d": float(
            action_shift[:, :6].mean()
        ),

        "mean_translation_shift": float(
            action_shift[:, :3].mean()
        ),

        "mean_rotation_shift": float(
            action_shift[:, 3:6].mean()
        ),

        "gripper_change_rate": float(
            (
                intervention_actions[:, 6]
                != reference_actions[:, 6]
            ).mean()
        ),

        "per_dimension_token_change_rate": {
            ACTION_NAMES[d]: float(
                token_changed[:, d].mean()
            )
            for d in range(7)
        },

        "per_dimension_action_shift": {
            ACTION_NAMES[d]: float(
                action_shift[:, d].mean()
            )
            for d in range(7)
        },
    }

    return result


def subset_performance(
    *,
    mask: np.ndarray,
    predicted_actions: np.ndarray,
    predicted_bins: np.ndarray,
    target_actions: np.ndarray,
    target_bins: np.ndarray,
) -> dict[str, Any]:

    return performance_metrics(
        predicted_actions=(
            predicted_actions[mask]
        ),
        predicted_bins=(
            predicted_bins[mask]
        ),
        target_actions=(
            target_actions[mask]
        ),
        target_bins=(
            target_bins[mask]
        ),
    )


def subset_sensitivity(
    *,
    mask: np.ndarray,
    reference_actions: np.ndarray,
    reference_bins: np.ndarray,
    intervention_actions: np.ndarray,
    intervention_bins: np.ndarray,
) -> dict[str, Any]:

    return sensitivity_metrics(
        reference_actions=(
            reference_actions[mask]
        ),
        reference_bins=(
            reference_bins[mask]
        ),
        intervention_actions=(
            intervention_actions[mask]
        ),
        intervention_bins=(
            intervention_bins[mask]
        ),
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Stable reconstruction.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    torch.set_float32_matmul_precision(
        "high"
    )

    dataset = LiberoGoalDataset(
        dataset_root=str(
            DATASET_ROOT
        ),
        split_manifest=str(
            VALIDATION_MANIFEST
        ),
    )

    if len(dataset) != 3867:
        raise RuntimeError(
            f"Expected 3867 validation frames, "
            f"found {len(dataset)}."
        )

    interventions = (
        load_interventions()
    )

    # Verify I1 is the true dataset instruction
    # for EVERY validation frame.
    for index in range(len(dataset)):
        sample = dataset[index]

        task_index = int(
            sample["task_index"]
        )

        true_instruction = str(
            sample["instruction"]
        ).strip()

        intervention_i1 = (
            interventions[
                task_index
            ]["instruction_1"]
        )

        if (
            true_instruction
            != intervention_i1
        ):
            raise RuntimeError(
                "I1 mismatch at validation "
                f"index {index}: "
                f"{true_instruction!r} != "
                f"{intervention_i1!r}"
            )

    print(
        "PASS: I1 matches all dataset "
        "instructions."
    )

    device = torch.device(
        "cuda"
    )

    dtype = resolve_dtype(
        "auto",
        device,
    )

    spec = ModelSpec(
        name="current_state_proprio_epoch4",
        checkpoint=CHECKPOINT,
        input_mode="proprio",
    )

    policy, metadata = load_policy(
        spec,
        device=device,
        dtype=dtype,
        local_files_only=False,
    )

    policy.processor.tokenizer.padding_side = (
        "left"
    )

    image_processor = getattr(
        policy.processor,
        "image_processor",
        None,
    )

    if (
        image_processor is not None
        and hasattr(
            image_processor,
            "do_image_splitting",
        )
    ):
        image_processor.do_image_splitting = (
            False
        )

    collator = (
        ProprioCorrectTargetInferenceCollator(
            processor=policy.processor,
        )
    )

    (
        target_actions,
        target_bins,
        task_indices,
        episode_indices,
        frame_indices,
    ) = collect_targets(
        dataset,
        policy.action_tokenizer,
    )

    validation_indices = list(
        range(
            len(dataset)
        )
    )

    condition_bins = {}
    condition_actions = {}

    # ---------------------------------------------------------
    # Generate all three conditions with THE SAME loaded model.
    # ---------------------------------------------------------

    for condition in CONDITIONS:

        print()
        print("=" * 100)
        print(
            "RUNNING:",
            condition,
            CONDITION_NAMES[
                condition
            ],
        )
        print("=" * 100)

        generated_ids, generated_bins = (
            run_condition(
                condition=condition,
                indices=validation_indices,
                dataset=dataset,
                interventions=interventions,
                collator=collator,
                policy=policy,
                batch_size=BATCH_SIZE,
            )
        )

        predicted_actions = decode_all(
            policy.action_tokenizer,
            generated_bins,
        )

        condition_bins[
            condition
        ] = generated_bins

        condition_actions[
            condition
        ] = predicted_actions

        condition_path = (
            OUTPUT_DIR
            / f"{condition}.npz"
        )

        np.savez_compressed(
            condition_path,
            validation_index=np.arange(
                len(dataset),
                dtype=np.int64,
            ),
            task_index=task_indices,
            episode_index=episode_indices,
            frame_index=frame_indices,
            target_actions=target_actions,
            target_bins=target_bins,
            predicted_token_ids=generated_ids,
            predicted_bins=generated_bins,
            predicted_actions=predicted_actions,
        )

        print(
            "Saved:",
            condition_path,
        )

    # ---------------------------------------------------------
    # Absolute performance.
    # ---------------------------------------------------------

    performance = {}

    for condition in CONDITIONS:
        performance[
            condition
        ] = performance_metrics(
            predicted_actions=(
                condition_actions[
                    condition
                ]
            ),
            predicted_bins=(
                condition_bins[
                    condition
                ]
            ),
            target_actions=target_actions,
            target_bins=target_bins,
        )

    # ---------------------------------------------------------
    # Paired sensitivity to I2 / I6 relative to newly generated I1.
    # ---------------------------------------------------------

    sensitivity = {}

    for condition in (
        "instruction_2",
        "instruction_6",
    ):
        sensitivity[
            condition
        ] = sensitivity_metrics(
            reference_actions=(
                condition_actions[
                    "instruction_1"
                ]
            ),
            reference_bins=(
                condition_bins[
                    "instruction_1"
                ]
            ),
            intervention_actions=(
                condition_actions[
                    condition
                ]
            ),
            intervention_bins=(
                condition_bins[
                    condition
                ]
            ),
        )

    # ---------------------------------------------------------
    # Per-task analysis.
    # ---------------------------------------------------------

    per_task = {}

    for task_index in range(10):
        mask = (
            task_indices
            == task_index
        )

        task_result = {
            "samples": int(
                mask.sum()
            ),
            "performance": {},
            "sensitivity": {},
        }

        for condition in CONDITIONS:
            task_result[
                "performance"
            ][condition] = (
                subset_performance(
                    mask=mask,
                    predicted_actions=(
                        condition_actions[
                            condition
                        ]
                    ),
                    predicted_bins=(
                        condition_bins[
                            condition
                        ]
                    ),
                    target_actions=(
                        target_actions
                    ),
                    target_bins=(
                        target_bins
                    ),
                )
            )

        for condition in (
            "instruction_2",
            "instruction_6",
        ):
            task_result[
                "sensitivity"
            ][condition] = (
                subset_sensitivity(
                    mask=mask,
                    reference_actions=(
                        condition_actions[
                            "instruction_1"
                        ]
                    ),
                    reference_bins=(
                        condition_bins[
                            "instruction_1"
                        ]
                    ),
                    intervention_actions=(
                        condition_actions[
                            condition
                        ]
                    ),
                    intervention_bins=(
                        condition_bins[
                            condition
                        ]
                    ),
                )
            )

        per_task[
            str(task_index)
        ] = task_result

    # ---------------------------------------------------------
    # Relative degradation from I1.
    # ---------------------------------------------------------

    baseline_mae = performance[
        "instruction_1"
    ]["continuous_mae_6d"]

    degradation = {}

    for condition in (
        "instruction_2",
        "instruction_6",
    ):

        condition_mae = (
            performance[
                condition
            ]["continuous_mae_6d"]
        )

        delta = (
            condition_mae
            - baseline_mae
        )

        relative_percent = (
            100.0 * delta
            / baseline_mae
            if baseline_mae > 0
            else float("nan")
        )

        degradation[
            condition
        ] = {
            "delta_continuous_mae_6d": float(
                delta
            ),
            "relative_mae_degradation_percent": float(
                relative_percent
            ),
        }

    result = {
        "checkpoint": str(
            CHECKPOINT
        ),
        "batch_size": BATCH_SIZE,
        "samples": len(dataset),
        "conditions": {
            "instruction_1": (
                "correct instruction"
            ),
            "instruction_2": (
                "incorrect action, "
                "correct direct object, "
                "correct target"
            ),
            "instruction_6": (
                "no task-specific instruction"
            ),
        },
        "performance": performance,
        "degradation_relative_to_i1": (
            degradation
        ),
        "sensitivity_relative_to_i1": (
            sensitivity
        ),
        "per_task": per_task,
    }

    summary_path = (
        OUTPUT_DIR
        / "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            result,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Print concise result table.
    # ---------------------------------------------------------

    print()
    print("=" * 100)
    print("TASK 2: INSTRUCTION SENSITIVITY")
    print("=" * 100)

    print(
        f"{'Condition':<18}"
        f"{'TokAcc':>10}"
        f"{'MAE6D':>12}"
        f"{'TransMAE':>12}"
        f"{'RotMAE':>12}"
        f"{'GripAcc':>12}"
    )

    for condition in CONDITIONS:
        m = performance[
            condition
        ]

        print(
            f"{condition:<18}"
            f"{m['token_accuracy']:>10.4f}"
            f"{m['continuous_mae_6d']:>12.6f}"
            f"{m['translation_mae']:>12.6f}"
            f"{m['rotation_mae']:>12.6f}"
            f"{m['gripper_accuracy']:>12.4f}"
        )

    print()
    print("-" * 100)
    print("DEGRADATION FROM CORRECT INSTRUCTION")
    print("-" * 100)

    for condition in (
        "instruction_2",
        "instruction_6",
    ):
        d = degradation[
            condition
        ]

        print(
            condition,
            "delta_MAE=",
            f"{d['delta_continuous_mae_6d']:.6f}",
            "relative=",
            f"{d['relative_mae_degradation_percent']:.2f}%",
        )

    print()
    print("-" * 100)
    print("DIRECT PREDICTION SENSITIVITY")
    print("-" * 100)

    for condition in (
        "instruction_2",
        "instruction_6",
    ):
        s = sensitivity[
            condition
        ]

        print()
        print(condition)
        print(
            "  any-token-change rate:",
            f"{s['any_token_change_rate']:.6f}",
        )
        print(
            "  token-change rate:",
            f"{s['token_change_rate']:.6f}",
        )
        print(
            "  continuous shift:",
            f"{s['mean_continuous_action_shift_6d']:.6f}",
        )
        print(
            "  translation shift:",
            f"{s['mean_translation_shift']:.6f}",
        )
        print(
            "  rotation shift:",
            f"{s['mean_rotation_shift']:.6f}",
        )
        print(
            "  gripper-change rate:",
            f"{s['gripper_change_rate']:.6f}",
        )
        print(
            "  per-dim token change:",
            s[
                "per_dimension_token_change_rate"
            ],
        )

    print()
    print(
        "Saved summary:",
        summary_path,
    )

    print()
    print(
        "IMPORTANT: these I1/I2/I6 values are "
        "paired results from the same cold-reloaded "
        "epoch-4 policy. Do not replace I1 with the "
        "older in-training AR prediction file."
    )


if __name__ == "__main__":
    main()
