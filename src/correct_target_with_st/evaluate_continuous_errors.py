from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from transformers import AutoProcessor

from utils.action_tokenizer_openvla import (
    ACTION_NAMES,
    OpenVLAActionTokenizer,
)
from utils.libero_openvla_style_data import LiberoGoalDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RUN_DIR = (
    PROJECT_ROOT
    / "outputs/final_vla"
)

DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT
    / "data/libero_goal_image"
)

DEFAULT_VALIDATION_MANIFEST = (
    PROJECT_ROOT
    / "data/splits/validation_episodes.json"
)

DEFAULT_OUTPUT_DIR = (
    DEFAULT_RUN_DIR
    / "continuous_error_analysis"
)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Continuous-space error analysis for autoregressive "
            "Current-State Proprioceptive Conditioning checkpoints."
        )
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )

    parser.add_argument(
        "--validation-manifest",
        type=Path,
        default=DEFAULT_VALIDATION_MANIFEST,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--epochs",
        default=None,
        help=(
            "Comma-separated epochs, e.g. 1,2,3. "
            "Default: automatically analyze all available "
            "ar_predictions_epoch_XX.json files."
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------

PREDICTED_ID_KEYS = (
    "predicted_token_ids",
    "prediction_token_ids",
    "predicted_ids",
    "generated_token_ids",
)

PREDICTED_TOKEN_KEYS = (
    "predicted_tokens",
    "prediction_tokens",
    "generated_tokens",
)

NESTED_PREDICTION_KEYS = (
    "constrained",
    "autoregressive",
    "prediction",
    "predicted",
    "generated",
)


def read_json(path: Path) -> Any:
    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def write_json(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            value,
            handle,
            indent=2,
        )
        handle.write("\n")


def is_sequence_of_length_7(
    value: Any,
) -> bool:
    if not isinstance(
        value,
        (list, tuple),
    ):
        return False

    return len(value) == 7


def prediction_container(
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Find the dictionary containing autoregressive prediction
    IDs/tokens.

    Supports both flat prediction rows and nested structures such as
    record["constrained"].
    """

    containers = [record]

    for key in NESTED_PREDICTION_KEYS:
        value = record.get(key)

        if isinstance(
            value,
            dict,
        ):
            containers.append(value)

    for container in containers:
        for key in PREDICTED_ID_KEYS:
            if is_sequence_of_length_7(
                container.get(key)
            ):
                return container

        for key in PREDICTED_TOKEN_KEYS:
            if is_sequence_of_length_7(
                container.get(key)
            ):
                return container

        # Some evaluators use generic "token_ids" / "tokens"
        # inside a nested "constrained" result.
        if container is not record:
            if is_sequence_of_length_7(
                container.get("token_ids")
            ):
                return container

            if is_sequence_of_length_7(
                container.get("tokens")
            ):
                return container

    return None


def find_prediction_rows(
    value: Any,
) -> list[dict[str, Any]]:
    """
    Recursively locate the list containing one row per validation
    prediction.
    """

    if isinstance(
        value,
        list,
    ):
        dictionaries = [
            item
            for item in value
            if isinstance(item, dict)
        ]

        if dictionaries:
            valid = sum(
                prediction_container(row) is not None
                for row in dictionaries
            )

            if valid >= max(
                1,
                len(dictionaries) // 2,
            ):
                return dictionaries

        for item in value:
            rows = find_prediction_rows(item)

            if rows:
                return rows

    if isinstance(
        value,
        dict,
    ):
        # Most likely field names first.
        for key in (
            "predictions",
            "samples",
            "results",
            "rows",
            "items",
        ):
            if key in value:
                rows = find_prediction_rows(
                    value[key]
                )

                if rows:
                    return rows

        for child in value.values():
            rows = find_prediction_rows(child)

            if rows:
                return rows

    return []


# ---------------------------------------------------------------------
# Prediction extraction
# ---------------------------------------------------------------------

def get_predicted_ids(
    record: dict[str, Any],
) -> list[int] | None:
    container = prediction_container(record)

    if container is None:
        return None

    for key in PREDICTED_ID_KEYS:
        value = container.get(key)

        if is_sequence_of_length_7(value):
            return [
                int(x)
                for x in value
            ]

    if container is not record:
        value = container.get(
            "token_ids"
        )

        if is_sequence_of_length_7(value):
            return [
                int(x)
                for x in value
            ]

    return None


def get_predicted_tokens(
    record: dict[str, Any],
) -> list[str] | None:
    container = prediction_container(record)

    if container is None:
        return None

    for key in PREDICTED_TOKEN_KEYS:
        value = container.get(key)

        if is_sequence_of_length_7(value):
            return [
                str(x)
                for x in value
            ]

    if container is not record:
        value = container.get(
            "tokens"
        )

        if is_sequence_of_length_7(value):
            return [
                str(x)
                for x in value
            ]

    return None


def sample_index_from_record(
    record: dict[str, Any],
    ordinal: int,
) -> int:
    for key in (
        "sample_index",
        "validation_index",
        "dataset_index",
        "index",
    ):
        value = record.get(key)

        if isinstance(
            value,
            (int, np.integer),
        ):
            return int(value)

    # Training evaluation uses validation order, so ordinal is
    # the correct fallback.
    return ordinal


def ids_to_bins(
    token_ids: Sequence[int],
    *,
    processor: Any,
    action_tokenizer: OpenVLAActionTokenizer,
) -> np.ndarray:
    token_strings = (
        processor.tokenizer.convert_ids_to_tokens(
            [
                int(x)
                for x in token_ids
            ]
        )
    )

    token_to_bin = {
        token: index
        for index, token in enumerate(
            action_tokenizer.get_tokens()
        )
    }

    bins: list[int] = []

    for position, token in enumerate(
        token_strings
    ):
        if token not in token_to_bin:
            raise ValueError(
                "Generated ID did not decode to an action token: "
                f"position={position}, "
                f"id={token_ids[position]}, "
                f"token={token!r}"
            )

        bins.append(
            token_to_bin[token]
        )

    return np.asarray(
        bins,
        dtype=np.int64,
    )


def tokens_to_bins(
    tokens: Sequence[str],
    action_tokenizer: OpenVLAActionTokenizer,
) -> np.ndarray:
    token_to_bin = {
        token: index
        for index, token in enumerate(
            action_tokenizer.get_tokens()
        )
    }

    bins: list[int] = []

    for position, token in enumerate(tokens):
        if token not in token_to_bin:
            raise ValueError(
                "Unknown action token: "
                f"position={position}, token={token!r}"
            )

        bins.append(
            token_to_bin[token]
        )

    return np.asarray(
        bins,
        dtype=np.int64,
    )


def decode_bins(
    bins: np.ndarray,
    tokenizer: OpenVLAActionTokenizer,
) -> np.ndarray:
    """
    Decode one 7-token prediction to the action used at policy
    inference.

    Continuous dimensions use tokenizer bin centers.
    Gripper is converted to the binary LIBERO command {-1,+1}.
    """

    action = np.asarray(
        tokenizer.dequantize(bins),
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


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

def load_validation_arrays(
    dataset_root: Path,
    manifest: Path,
) -> dict[str, np.ndarray]:
    dataset = LiberoGoalDataset(
        dataset_root=str(dataset_root),
        split_manifest=str(manifest),
    )

    # Access columns directly so we do not decode the images.
    data = dataset.data

    target_actions = np.asarray(
        data["action"],
        dtype=np.float64,
    )

    if target_actions.shape != (
        len(dataset),
        7,
    ):
        raise RuntimeError(
            "Unexpected validation action shape: "
            f"{target_actions.shape}"
        )

    def integer_column(
        name: str,
    ) -> np.ndarray:
        return np.asarray(
            data[name],
            dtype=np.int64,
        )

    result = {
        "target_actions": target_actions,
        "task_index": integer_column(
            "task_index"
        ),
        "episode_index": integer_column(
            "episode_index"
        ),
        "frame_index": integer_column(
            "frame_index"
        ),
    }

    # Dataset calls the original global index "index".
    try:
        result["global_index"] = (
            integer_column("index")
        )
    except Exception:
        result["global_index"] = np.arange(
            len(dataset),
            dtype=np.int64,
        )

    return result


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def float_list(
    array: np.ndarray,
) -> list[float]:
    return [
        float(x)
        for x in np.asarray(array).tolist()
    ]


def compute_metrics(
    *,
    predicted_actions: np.ndarray,
    target_actions: np.ndarray,
    predicted_bins: np.ndarray,
    target_bins: np.ndarray,
    tokenizer: OpenVLAActionTokenizer,
) -> dict[str, Any]:

    if predicted_actions.shape != target_actions.shape:
        raise ValueError(
            "Predicted/target shapes differ: "
            f"{predicted_actions.shape} vs {target_actions.shape}"
        )

    error = (
        predicted_actions
        - target_actions
    )

    absolute_error = np.abs(error)

    squared_error = np.square(error)

    mae_per_dimension = (
        absolute_error.mean(axis=0)
    )

    rmse_per_dimension = np.sqrt(
        squared_error.mean(axis=0)
    )

    bias_per_dimension = (
        error.mean(axis=0)
    )

    bin_error = np.abs(
        predicted_bins
        - target_bins
    )

    exact_per_dimension = (
        predicted_bins == target_bins
    ).mean(axis=0)

    # -------------------------------------------------------------
    # Quantization reconstruction floor
    # -------------------------------------------------------------

    oracle_actions = np.stack(
        [
            decode_bins(
                row,
                tokenizer,
            )
            for row in target_bins
        ],
        axis=0,
    )

    oracle_absolute_error = np.abs(
        oracle_actions
        - target_actions
    )

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    continuous_slice = slice(
        0,
        6,
    )

    translation_slice = slice(
        0,
        3,
    )

    rotation_slice = slice(
        3,
        6,
    )

    exact_action = (
        predicted_bins
        == target_bins
    ).all(axis=1)

    gripper_target = np.where(
        target_actions[:, 6] >= 0.0,
        1.0,
        -1.0,
    )

    gripper_accuracy = float(
        (
            predicted_actions[:, 6]
            == gripper_target
        ).mean()
    )

    metrics: dict[str, Any] = {
        "num_samples": int(
            len(target_actions)
        ),

        "action_names": list(
            ACTION_NAMES
        ),

        "token_accuracy": float(
            (
                predicted_bins
                == target_bins
            ).mean()
        ),

        "exact_action_accuracy": float(
            exact_action.mean()
        ),

        "per_dimension_exact_bin_accuracy":
            float_list(
                exact_per_dimension
            ),

        "mae_per_dimension":
            float_list(
                mae_per_dimension
            ),

        "rmse_per_dimension":
            float_list(
                rmse_per_dimension
            ),

        "signed_bias_per_dimension":
            float_list(
                bias_per_dimension
            ),

        "mean_absolute_bin_error_per_dimension":
            float_list(
                bin_error.mean(axis=0)
            ),

        "median_absolute_bin_error_per_dimension":
            float_list(
                np.median(
                    bin_error,
                    axis=0,
                )
            ),

        "translation_mae": float(
            absolute_error[
                :,
                translation_slice,
            ].mean()
        ),

        "translation_rmse": float(
            np.sqrt(
                squared_error[
                    :,
                    translation_slice,
                ].mean()
            )
        ),

        "rotation_mae": float(
            absolute_error[
                :,
                rotation_slice,
            ].mean()
        ),

        "rotation_rmse": float(
            np.sqrt(
                squared_error[
                    :,
                    rotation_slice,
                ].mean()
            )
        ),

        "continuous_mae": float(
            absolute_error[
                :,
                continuous_slice,
            ].mean()
        ),

        "continuous_rmse": float(
            np.sqrt(
                squared_error[
                    :,
                    continuous_slice,
                ].mean()
            )
        ),

        "gripper_accuracy":
            gripper_accuracy,

        "continuous_exact_bin_accuracy": float(
            (
                predicted_bins[
                    :,
                    continuous_slice,
                ]
                ==
                target_bins[
                    :,
                    continuous_slice,
                ]
            ).mean()
        ),

        # Near-miss analysis.
        "continuous_within_1_bin": float(
            (
                bin_error[
                    :,
                    continuous_slice,
                ] <= 1
            ).mean()
        ),

        "continuous_within_2_bins": float(
            (
                bin_error[
                    :,
                    continuous_slice,
                ] <= 2
            ).mean()
        ),

        "continuous_within_5_bins": float(
            (
                bin_error[
                    :,
                    continuous_slice,
                ] <= 5
            ).mean()
        ),

        # Irreducible reconstruction error introduced by the
        # percentile clipping + discretization scheme.
        "quantization_floor_mae_per_dimension":
            float_list(
                oracle_absolute_error.mean(
                    axis=0
                )
            ),

        "quantization_floor_continuous_mae":
            float(
                oracle_absolute_error[
                    :,
                    continuous_slice,
                ].mean()
            ),

        "action_lower_bounds":
            float_list(
                tokenizer.lower_bounds
            ),

        "action_upper_bounds":
            float_list(
                tokenizer.upper_bounds
            ),

        "bin_widths":
            float_list(
                tokenizer.bin_widths
            ),
    }

    # MAE normalized by the tokenizer's fitted range. Useful because
    # translation and rotation have different natural scales.
    ranges = np.asarray(
        tokenizer.ranges,
        dtype=np.float64,
    )

    metrics[
        "normalized_mae_per_dimension"
    ] = float_list(
        mae_per_dimension
        / ranges
    )

    metrics[
        "normalized_continuous_mae"
    ] = float(
        np.mean(
            mae_per_dimension[:6]
            / ranges[:6]
        )
    )

    return metrics


# ---------------------------------------------------------------------
# Epoch handling
# ---------------------------------------------------------------------

EPOCH_PATTERN = re.compile(
    r"ar_predictions_epoch_(\d+)\.json$"
)


def discover_epochs(
    run_dir: Path,
) -> list[int]:
    epochs: list[int] = []

    for path in run_dir.glob(
        "ar_predictions_epoch_*.json"
    ):
        match = EPOCH_PATTERN.search(
            path.name
        )

        if match:
            epochs.append(
                int(match.group(1))
            )

    return sorted(
        set(epochs)
    )


def requested_epochs(
    value: str | None,
    run_dir: Path,
) -> list[int]:
    available = discover_epochs(
        run_dir
    )

    if value is None:
        return available

    requested = [
        int(piece.strip())
        for piece in value.split(",")
        if piece.strip()
    ]

    missing = [
        epoch
        for epoch in requested
        if epoch not in available
    ]

    if missing:
        raise FileNotFoundError(
            "Prediction files are not yet available for epochs: "
            f"{missing}. Available epochs: {available}"
        )

    return requested


# ---------------------------------------------------------------------
# Analyze one epoch
# ---------------------------------------------------------------------

def analyze_epoch(
    *,
    epoch: int,
    run_dir: Path,
    validation: dict[str, np.ndarray],
    output_dir: Path,
) -> dict[str, Any]:

    epoch_dir = (
        run_dir
        / f"epoch_{epoch:02d}"
    )

    predictions_path = (
        run_dir
        / f"ar_predictions_epoch_{epoch:02d}.json"
    )

    stats_path = (
        epoch_dir
        / "action_tokenizer_stats.json"
    )

    processor_dir = (
        epoch_dir
        / "processor"
    )

    for path in (
        predictions_path,
        stats_path,
        processor_dir,
    ):
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    action_tokenizer = (
        OpenVLAActionTokenizer.from_stats_file(
            stats_path
        )
    )

    processor = AutoProcessor.from_pretrained(
        processor_dir,
        local_files_only=True,
    )

    payload = read_json(
        predictions_path
    )

    rows = find_prediction_rows(
        payload
    )

    if not rows:
        if isinstance(payload, dict):
            root_description = (
                f"root keys={list(payload.keys())}"
            )
        else:
            root_description = (
                f"root type={type(payload).__name__}"
            )

        raise RuntimeError(
            "Could not identify prediction rows in "
            f"{predictions_path}. "
            f"{root_description}"
        )

    target_actions_all = validation[
        "target_actions"
    ]

    n_validation = len(
        target_actions_all
    )

    predicted_bins_rows: list[
        np.ndarray
    ] = []

    target_bins_rows: list[
        np.ndarray
    ] = []

    predicted_action_rows: list[
        np.ndarray
    ] = []

    target_action_rows: list[
        np.ndarray
    ] = []

    used_indices: list[int] = []

    for ordinal, record in enumerate(rows):
        index = sample_index_from_record(
            record,
            ordinal,
        )

        if not 0 <= index < n_validation:
            raise IndexError(
                f"Prediction row {ordinal} maps to "
                f"invalid validation index {index}; "
                f"dataset has {n_validation} samples."
            )

        predicted_ids = get_predicted_ids(
            record
        )

        predicted_tokens = (
            get_predicted_tokens(record)
        )

        if predicted_ids is not None:
            bins = ids_to_bins(
                predicted_ids,
                processor=processor,
                action_tokenizer=(
                    action_tokenizer
                ),
            )

        elif predicted_tokens is not None:
            bins = tokens_to_bins(
                predicted_tokens,
                action_tokenizer,
            )

        else:
            raise RuntimeError(
                "Prediction row contains neither "
                "7 predicted token IDs nor 7 action tokens. "
                f"row={ordinal}, keys={list(record.keys())}"
            )

        target_action = np.asarray(
            target_actions_all[index],
            dtype=np.float64,
        )

        target_bins = (
            action_tokenizer.quantize(
                target_action
            )
        )

        predicted_action = decode_bins(
            bins,
            action_tokenizer,
        )

        predicted_bins_rows.append(
            bins
        )

        target_bins_rows.append(
            target_bins
        )

        predicted_action_rows.append(
            predicted_action
        )

        target_action_rows.append(
            target_action
        )

        used_indices.append(index)

    predicted_bins_array = np.stack(
        predicted_bins_rows,
        axis=0,
    )

    target_bins_array = np.stack(
        target_bins_rows,
        axis=0,
    )

    predicted_actions_array = np.stack(
        predicted_action_rows,
        axis=0,
    )

    target_actions_array = np.stack(
        target_action_rows,
        axis=0,
    )

    used_indices_array = np.asarray(
        used_indices,
        dtype=np.int64,
    )

    if len(set(used_indices)) != len(
        used_indices
    ):
        raise RuntimeError(
            "Prediction file contains duplicate validation indices."
        )

    if len(rows) != n_validation:
        print(
            "WARNING:",
            f"epoch {epoch} has {len(rows)} predictions "
            f"for {n_validation} validation samples."
        )

    metrics = compute_metrics(
        predicted_actions=(
            predicted_actions_array
        ),
        target_actions=(
            target_actions_array
        ),
        predicted_bins=(
            predicted_bins_array
        ),
        target_bins=(
            target_bins_array
        ),
        tokenizer=action_tokenizer,
    )

    metrics["epoch"] = epoch

    metrics[
        "prediction_file"
    ] = str(
        predictions_path
    )

    # -------------------------------------------------------------
    # Save reusable frame-level arrays.
    # -------------------------------------------------------------

    npz_path = (
        output_dir
        / f"epoch_{epoch:02d}_predictions.npz"
    )

    np.savez_compressed(
        npz_path,
        validation_index=used_indices_array,
        task_index=validation[
            "task_index"
        ][used_indices_array],
        episode_index=validation[
            "episode_index"
        ][used_indices_array],
        frame_index=validation[
            "frame_index"
        ][used_indices_array],
        global_index=validation[
            "global_index"
        ][used_indices_array],
        target_actions=target_actions_array,
        predicted_actions=predicted_actions_array,
        target_bins=target_bins_array,
        predicted_bins=predicted_bins_array,
        absolute_error=np.abs(
            predicted_actions_array
            - target_actions_array
        ),
        signed_error=(
            predicted_actions_array
            - target_actions_array
        ),
        absolute_bin_error=np.abs(
            predicted_bins_array
            - target_bins_array
        ),
    )

    metrics[
        "prediction_arrays"
    ] = str(npz_path)

    return metrics


# ---------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------

def print_epoch_metrics(
    metrics: dict[str, Any],
) -> None:
    epoch = metrics["epoch"]

    names = (
        "dx",
        "dy",
        "dz",
        "drx",
        "dry",
        "drz",
        "grip",
    )

    print()
    print("=" * 100)
    print(
        f"EPOCH {epoch:02d}"
    )
    print("=" * 100)

    print(
        f"samples:                 "
        f"{metrics['num_samples']}"
    )

    print(
        f"AR token accuracy:       "
        f"{metrics['token_accuracy']:.6f}"
    )

    print(
        f"AR exact action:         "
        f"{metrics['exact_action_accuracy']:.6f}"
    )

    print(
        f"continuous exact-bin:    "
        f"{metrics['continuous_exact_bin_accuracy']:.6f}"
    )

    print(
        f"continuous within 1 bin: "
        f"{metrics['continuous_within_1_bin']:.6f}"
    )

    print(
        f"continuous within 2 bins:"
        f" {metrics['continuous_within_2_bins']:.6f}"
    )

    print(
        f"continuous within 5 bins:"
        f" {metrics['continuous_within_5_bins']:.6f}"
    )

    print()
    print(
        f"translation MAE:         "
        f"{metrics['translation_mae']:.6f}"
    )

    print(
        f"rotation MAE:            "
        f"{metrics['rotation_mae']:.6f}"
    )

    print(
        f"continuous MAE:          "
        f"{metrics['continuous_mae']:.6f}"
    )

    print(
        f"continuous RMSE:         "
        f"{metrics['continuous_rmse']:.6f}"
    )

    print(
        f"normalized cont. MAE:    "
        f"{metrics['normalized_continuous_mae']:.6f}"
    )

    print(
        f"quantization floor MAE:  "
        f"{metrics['quantization_floor_continuous_mae']:.6f}"
    )

    print(
        f"gripper accuracy:        "
        f"{metrics['gripper_accuracy']:.6f}"
    )

    print()
    print(
        "Per-dimension:"
    )

    mae = metrics[
        "mae_per_dimension"
    ]

    rmse = metrics[
        "rmse_per_dimension"
    ]

    bias = metrics[
        "signed_bias_per_dimension"
    ]

    bin_error = metrics[
        "mean_absolute_bin_error_per_dimension"
    ]

    for dimension, name in enumerate(names):
        print(
            f"  {name:4s} "
            f"MAE={mae[dimension]:.6f} "
            f"RMSE={rmse[dimension]:.6f} "
            f"bias={bias[dimension]:+.6f} "
            f"bin_err={bin_error[dimension]:.3f}"
        )


def save_csv(
    summaries: list[dict[str, Any]],
    output_path: Path,
) -> None:
    fields = [
        "epoch",
        "num_samples",
        "token_accuracy",
        "exact_action_accuracy",
        "continuous_exact_bin_accuracy",
        "continuous_within_1_bin",
        "continuous_within_2_bins",
        "continuous_within_5_bins",
        "translation_mae",
        "translation_rmse",
        "rotation_mae",
        "rotation_rmse",
        "continuous_mae",
        "continuous_rmse",
        "normalized_continuous_mae",
        "quantization_floor_continuous_mae",
        "gripper_accuracy",
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in summaries:
            writer.writerow(
                {
                    field: row[field]
                    for field in fields
                }
            )


def print_comparison(
    summaries: list[dict[str, Any]],
) -> None:
    print()
    print("=" * 120)
    print(
        "CURRENT-STATE PROPRIOCEPTIVE CONDITIONING: "
        "CONTINUOUS-ACTION ERROR SUMMARY"
    )
    print("=" * 120)

    header = (
        f"{'Epoch':>5} "
        f"{'AR Tok':>8} "
        f"{'Cont MAE':>10} "
        f"{'Trans MAE':>10} "
        f"{'Rot MAE':>10} "
        f"{'RMSE':>10} "
        f"{'Grip':>8} "
        f"{'<=1bin':>8} "
        f"{'<=2bin':>8}"
    )

    print(header)
    print("-" * len(header))

    for metrics in summaries:
        print(
            f"{metrics['epoch']:5d} "
            f"{metrics['token_accuracy']:8.4f} "
            f"{metrics['continuous_mae']:10.6f} "
            f"{metrics['translation_mae']:10.6f} "
            f"{metrics['rotation_mae']:10.6f} "
            f"{metrics['continuous_rmse']:10.6f} "
            f"{metrics['gripper_accuracy']:8.4f} "
            f"{metrics['continuous_within_1_bin']:8.4f} "
            f"{metrics['continuous_within_2_bins']:8.4f}"
        )

    best_mae = min(
        summaries,
        key=lambda row: row[
            "continuous_mae"
        ],
    )

    best_translation = min(
        summaries,
        key=lambda row: row[
            "translation_mae"
        ],
    )

    best_rotation = min(
        summaries,
        key=lambda row: row[
            "rotation_mae"
        ],
    )

    best_token = max(
        summaries,
        key=lambda row: row[
            "token_accuracy"
        ],
    )

    print()
    print(
        "Best continuous MAE :",
        f"epoch {best_mae['epoch']}",
        f"({best_mae['continuous_mae']:.6f})",
    )

    print(
        "Best translation MAE:",
        f"epoch {best_translation['epoch']}",
        f"({best_translation['translation_mae']:.6f})",
    )

    print(
        "Best rotation MAE   :",
        f"epoch {best_rotation['epoch']}",
        f"({best_rotation['rotation_mae']:.6f})",
    )

    print(
        "Best AR token acc.  :",
        f"epoch {best_token['epoch']}",
        f"({best_token['token_accuracy']:.6f})",
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    args.run_dir = (
        args.run_dir
        .expanduser()
        .resolve()
    )

    args.output_dir = (
        args.output_dir
        .expanduser()
        .resolve()
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    epochs = requested_epochs(
        args.epochs,
        args.run_dir,
    )

    if not epochs:
        raise RuntimeError(
            "No ar_predictions_epoch_XX.json files found in "
            f"{args.run_dir}"
        )

    print(
        "Available prediction epochs:",
        epochs,
    )

    print(
        "Loading validation actions "
        "(images are not decoded)..."
    )

    validation = load_validation_arrays(
        args.dataset_root,
        args.validation_manifest,
    )

    print(
        "Validation frames:",
        len(
            validation[
                "target_actions"
            ]
        ),
    )

    summaries: list[
        dict[str, Any]
    ] = []

    for epoch in epochs:
        print()
        print(
            f"Analyzing epoch {epoch}..."
        )

        metrics = analyze_epoch(
            epoch=epoch,
            run_dir=args.run_dir,
            validation=validation,
            output_dir=args.output_dir,
        )

        summaries.append(
            metrics
        )

        print_epoch_metrics(
            metrics
        )

    summaries.sort(
        key=lambda row: row["epoch"]
    )

    output_json = (
        args.output_dir
        / "summary.json"
    )

    write_json(
        output_json,
        {
            "experiment": (
                "current_state_proprioceptive_conditioning"
            ),
            "run_dir": str(
                args.run_dir
            ),
            "validation_manifest": str(
                args.validation_manifest
            ),
            "epochs": epochs,
            "results": summaries,
        },
    )

    save_csv(
        summaries,
        args.output_dir
        / "summary.csv",
    )

    print_comparison(
        summaries
    )

    print()
    print(
        "Saved:",
        output_json,
    )

    print(
        "Saved:",
        args.output_dir
        / "summary.csv",
    )


if __name__ == "__main__":
    main()
