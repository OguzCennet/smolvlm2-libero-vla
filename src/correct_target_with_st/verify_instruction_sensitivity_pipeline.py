from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from correct_target.constrained_generation import (
    generate_seven_action_tokens,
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints/final_vla_epoch04"
)

REFERENCE_NPZ = (
    PROJECT_ROOT
    / "results/task1/epoch_04_predictions.npz"
)

INTERVENTIONS = (
    PROJECT_ROOT
    / "data/libero_language_interventions_final.json"
)

DATASET_ROOT = (
    PROJECT_ROOT
    / "data/libero_goal_image"
)

VALIDATION_MANIFEST = (
    PROJECT_ROOT
    / "data/splits/validation_episodes.json"
)

CONDITIONS = tuple(
    f"instruction_{i}"
    for i in range(1, 7)
)


def load_interventions() -> dict[int, dict[str, str]]:
    with INTERVENTIONS.open(
        "r",
        encoding="utf-8",
    ) as handle:
        payload = json.load(handle)

    tasks: dict[int, dict[str, str]] = {}

    for task in payload["tasks"]:
        task_index = int(
            task["task_index"]
        )

        conditions: dict[str, str] = {}

        for condition in CONDITIONS:
            value = (
                task["conditions"][condition]
                ["original_instruction"]
            )

            # Critical:
            # instruction_6 must be an empty task instruction.
            # Do NOT pass None, because str(None) -> "None".
            if value is None:
                value = ""

            conditions[condition] = (
                str(value).strip()
            )

        tasks[task_index] = conditions

    if set(tasks) != set(range(10)):
        raise RuntimeError(
            "Expected intervention definitions for tasks 0..9."
        )

    return tasks


def load_reference():
    if not REFERENCE_NPZ.is_file():
        raise FileNotFoundError(
            REFERENCE_NPZ
        )

    value = np.load(
        REFERENCE_NPZ,
        allow_pickle=False,
    )

    validation_indices = np.asarray(
        value["validation_index"],
        dtype=np.int64,
    )

    predicted_bins = np.asarray(
        value["predicted_bins"],
        dtype=np.int64,
    )

    predicted_actions = np.asarray(
        value["predicted_actions"],
        dtype=np.float64,
    )

    if predicted_bins.shape != (
        len(validation_indices),
        7,
    ):
        raise RuntimeError(
            f"Unexpected reference bin shape: "
            f"{predicted_bins.shape}"
        )

    lookup = {
        int(validation_index): position
        for position, validation_index
        in enumerate(validation_indices)
    }

    return (
        lookup,
        predicted_bins,
        predicted_actions,
    )


def decode_bins(
    action_tokenizer,
    bins: np.ndarray,
) -> np.ndarray:
    action = np.asarray(
        action_tokenizer.dequantize(
            bins
        ),
        dtype=np.float64,
    ).reshape(7)

    action = np.clip(
        action,
        -1.0,
        1.0,
    )

    action[6] = (
        1.0
        if action[6] >= 0.0
        else -1.0
    )

    return action


def generated_ids_to_bins(
    generated_ids: np.ndarray,
    action_token_ids: list[int],
) -> np.ndarray:
    id_to_bin = {
        int(token_id): bin_index
        for bin_index, token_id
        in enumerate(action_token_ids)
    }

    result = np.empty_like(
        generated_ids,
        dtype=np.int64,
    )

    for row in range(
        generated_ids.shape[0]
    ):
        for dimension in range(7):
            token_id = int(
                generated_ids[
                    row,
                    dimension,
                ]
            )

            if token_id not in id_to_bin:
                raise RuntimeError(
                    f"Generated non-action token "
                    f"{token_id}"
                )

            result[
                row,
                dimension,
            ] = id_to_bin[token_id]

    return result


def intervention_sample(
    original_sample: dict,
    *,
    condition: str,
    interventions: dict[
        int,
        dict[str, str],
    ],
) -> dict:
    sample = dict(
        original_sample
    )

    task_index = int(
        sample["task_index"]
    )

    instruction = (
        interventions[
            task_index
        ][condition]
    )

    sample["instruction"] = instruction

    return sample


def run_condition(
    *,
    condition: str,
    indices: list[int],
    dataset,
    interventions,
    collator,
    policy,
    batch_size: int = 4,
) -> tuple[np.ndarray, np.ndarray]:

    all_ids: list[np.ndarray] = []
    all_bins: list[np.ndarray] = []

    for start in range(
        0,
        len(indices),
        batch_size,
    ):
        batch_indices = indices[
            start:
            start + batch_size
        ]

        samples = [
            intervention_sample(
                dataset[index],
                condition=condition,
                interventions=interventions,
            )
            for index in batch_indices
        ]

        batch = collator(
            samples
        )

        generated = (
            generate_seven_action_tokens(
                policy.model,
                batch,
                action_token_ids=(
                    policy.action_token_ids
                ),
            )
        )

        generated_ids = (
            generated.token_ids
            .detach()
            .cpu()
            .numpy()
            .astype(np.int64)
        )

        generated_bins = (
            generated_ids_to_bins(
                generated_ids,
                policy.action_token_ids,
            )
        )

        all_ids.append(
            generated_ids
        )

        all_bins.append(
            generated_bins
        )

    return (
        np.concatenate(
            all_ids,
            axis=0,
        ),
        np.concatenate(
            all_bins,
            axis=0,
        ),
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required."
        )

    interventions = (
        load_interventions()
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
            "Expected 3867 validation frames, "
            f"found {len(dataset)}."
        )

    (
        reference_lookup,
        reference_bins_all,
        reference_actions_all,
    ) = load_reference()

    # Spread the smoke samples across the complete
    # validation split instead of taking only one task.
    indices = np.linspace(
        0,
        len(dataset) - 1,
        8,
        dtype=np.int64,
    ).tolist()

    print(
        "Smoke validation indices:",
        indices,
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

    # CRITICAL:
    # constrained generation reads logits[:, -1, :].
    # The full trainer used left padding for AR evaluation.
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

    print(
        "Checkpoint:",
        CHECKPOINT,
    )
    print(
        "dtype:",
        dtype,
    )
    print(
        "padding_side:",
        policy.processor.tokenizer.padding_side,
    )
    print(
        "Action IDs:",
        min(policy.action_token_ids),
        "..",
        max(policy.action_token_ids),
    )

    # ---------------------------------------------------------
    # First verify that intervention I1 really equals the
    # dataset instruction for all selected samples.
    # ---------------------------------------------------------

    print()
    print(
        "=" * 100
    )
    print(
        "VERIFYING I1 LANGUAGE"
    )
    print(
        "=" * 100
    )

    for index in indices:
        sample = dataset[index]

        task_index = int(
            sample["task_index"]
        )

        dataset_instruction = str(
            sample["instruction"]
        ).strip()

        intervention_instruction = (
            interventions[
                task_index
            ]["instruction_1"]
        )

        identical = (
            dataset_instruction
            == intervention_instruction
        )

        print(
            f"index={index:4d} "
            f"task={task_index} "
            f"identical={identical}"
        )
        print(
            "  dataset:",
            dataset_instruction,
        )
        print(
            "  I1:     ",
            intervention_instruction,
        )

        if not identical:
            raise RuntimeError(
                "I1 does not exactly match "
                "the dataset instruction."
            )

    # ---------------------------------------------------------
    # Generate I1 and compare with the already saved epoch-4
    # autoregressive reference.
    # ---------------------------------------------------------

    print()
    print(
        "=" * 100
    )
    print(
        "REGENERATING I1"
    )
    print(
        "=" * 100
    )

    _, generated_i1_bins = (
        run_condition(
            condition="instruction_1",
            indices=indices,
            dataset=dataset,
            interventions=interventions,
            collator=collator,
            policy=policy,
            batch_size=4,
        )
    )

    reference_positions = [
        reference_lookup[index]
        for index in indices
    ]

    reference_i1_bins = (
        reference_bins_all[
            reference_positions
        ]
    )

    reference_i1_actions = (
        reference_actions_all[
            reference_positions
        ]
    )

    i1_equal = (
        generated_i1_bins
        == reference_i1_bins
    )

    print(
        "I1 token matches:",
        int(i1_equal.sum()),
        "/",
        int(i1_equal.size),
    )

    print(
        "I1 exact sequences:",
        int(
            i1_equal.all(
                axis=1
            ).sum()
        ),
        "/",
        len(indices),
    )

    for row, index in enumerate(indices):
        print(
            f"index={index:4d} "
            f"task={int(dataset[index]['task_index'])}"
        )
        print(
            "  reference:",
            reference_i1_bins[row].tolist(),
        )
        print(
            "  regenerated:",
            generated_i1_bins[row].tolist(),
        )

    if not np.array_equal(
        generated_i1_bins,
        reference_i1_bins,
    ):
        raise RuntimeError(
            "FAIL: regenerated I1 predictions "
            "do not exactly reproduce the saved "
            "epoch-4 autoregressive predictions."
        )

    print()
    print(
        "PASS: epoch-4 I1 inference is reproduced exactly."
    )

    # ---------------------------------------------------------
    # Smoke-test all counterfactual interventions.
    # ---------------------------------------------------------

    print()
    print(
        "=" * 100
    )
    print(
        "COUNTERFACTUAL SMOKE TEST"
    )
    print(
        "=" * 100
    )

    for condition in CONDITIONS[1:]:
        _, condition_bins = (
            run_condition(
                condition=condition,
                indices=indices,
                dataset=dataset,
                interventions=interventions,
                collator=collator,
                policy=policy,
                batch_size=4,
            )
        )

        changed = (
            condition_bins
            != reference_i1_bins
        )

        any_changed = (
            changed.any(
                axis=1
            )
        )

        condition_actions = np.stack(
            [
                decode_bins(
                    policy.action_tokenizer,
                    bins,
                )
                for bins in condition_bins
            ],
            axis=0,
        )

        absolute_shift = np.abs(
            condition_actions
            - reference_i1_actions
        )

        continuous_shift = float(
            absolute_shift[
                :,
                :6,
            ].mean()
        )

        translation_shift = float(
            absolute_shift[
                :,
                :3,
            ].mean()
        )

        rotation_shift = float(
            absolute_shift[
                :,
                3:6,
            ].mean()
        )

        gripper_change = float(
            (
                condition_actions[:, 6]
                !=
                reference_i1_actions[:, 6]
            ).mean()
        )

        print()
        print(
            condition
        )
        print(
            "  any-token-change rate:",
            f"{any_changed.mean():.4f}",
        )
        print(
            "  token-change rate:",
            f"{changed.mean():.4f}",
        )
        print(
            "  per-dimension token change:",
            np.round(
                changed.mean(axis=0),
                4,
            ).tolist(),
        )
        print(
            "  continuous action shift:",
            f"{continuous_shift:.6f}",
        )
        print(
            "  translation shift:",
            f"{translation_shift:.6f}",
        )
        print(
            "  rotation shift:",
            f"{rotation_shift:.6f}",
        )
        print(
            "  gripper-change rate:",
            f"{gripper_change:.4f}",
        )

    print()
    print(
        "=" * 100
    )
    print(
        "PASS: instruction-sensitivity inference "
        "pipeline is ready for full evaluation."
    )
    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()
