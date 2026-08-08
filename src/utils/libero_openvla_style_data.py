from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset as HFDataset
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset


REQUIRED_COLUMNS = {
    "observation.images.image",
    "observation.images.wrist_image",
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
}


class LiberoGoalDataset(Dataset):
    """
    Frame-level dataset for ``lerobot/libero_goal_image``.

    One item is one current control step:

        external_image[t]
        + wrist_image[t]
        + proprio_state[t]
        + instruction
        -> action[t]

    This class does not construct an observation history. It also does not
    tokenize actions. Action discretization belongs in the action tokenizer
    or batch collator.

    Verified dataset semantics
    --------------------------
    observation.state:
        [eef_position(3), eef_axis_angle(3), gripper_qpos(2)]

    action:
        [translation_delta(3), axis_angle_delta(3), gripper_command(1)]

    Images are returned in the dataset's stored orientation. Do not rotate
    or flip them: the supplied LIBERO evaluator already orientation-matches
    simulator observations to these training images.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        split_manifest: str | Path,
    ) -> None:
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.split_manifest_path = (
            Path(split_manifest).expanduser().resolve()
        )

        if not self.dataset_root.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.dataset_root}"
            )

        if not self.split_manifest_path.is_file():
            raise FileNotFoundError(
                f"Split manifest not found: {self.split_manifest_path}"
            )

        self.manifest = self._read_json(self.split_manifest_path)
        self.split = str(self.manifest.get("split", "")).strip()

        if self.split not in {"train", "validation"}:
            raise ValueError(
                "The split manifest must define split='train' or "
                f"split='validation'; found {self.split!r}"
            )

        episodes = self.manifest.get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise ValueError(
                f"No episodes found in {self.split_manifest_path}"
            )
        self.episodes: list[dict[str, Any]] = episodes

        self.task_lookup = self._load_task_lookup()
        self.global_frame_indices = self._build_global_frame_indices()

        expected_frames = int(self.manifest.get("num_frames", -1))
        if expected_frames < 0:
            raise KeyError(
                "Split manifest does not define a valid num_frames"
            )

        if len(self.global_frame_indices) != expected_frames:
            raise ValueError(
                f"Manifest declares {expected_frames} frames, but its "
                f"episode ranges contain {len(self.global_frame_indices)}"
            )

        self.data = self._load_selected_frames()

        if len(self.data) != expected_frames:
            raise RuntimeError(
                f"Loaded {len(self.data)} rows, expected {expected_frames}"
            )

        self._validate_boundary_rows()

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)

        if not isinstance(value, dict):
            raise TypeError(f"Expected a JSON object in {path}")

        return value

    def _load_task_lookup(self) -> dict[int, str]:
        tasks_path = self.dataset_root / "meta" / "tasks.parquet"

        if not tasks_path.is_file():
            raise FileNotFoundError(
                f"Task metadata not found: {tasks_path}"
            )

        task_rows = load_dataset(
            "parquet",
            data_files=str(tasks_path),
            split="train",
        )

        lookup: dict[int, str] = {}

        for row in task_rows:
            task_index = int(row["task_index"])
            instruction = str(row["task"]).strip()

            if task_index in lookup:
                raise ValueError(
                    f"Duplicate task_index in tasks.parquet: {task_index}"
                )
            if not instruction:
                raise ValueError(
                    f"Task {task_index} has an empty instruction"
                )

            lookup[task_index] = instruction

        if not lookup:
            raise ValueError("No tasks found in tasks.parquet")

        return lookup

    def _build_global_frame_indices(self) -> list[int]:
        selected_indices: list[int] = []
        seen_episodes: set[int] = set()

        for episode in self.episodes:
            episode_index = int(episode["episode_index"])
            task_index = int(episode["task_index"])
            start = int(episode["dataset_from_index"])
            end = int(episode["dataset_to_index"])
            declared_length = int(episode["length"])
            manifest_instruction = str(episode["task"]).strip()

            if episode_index in seen_episodes:
                raise ValueError(
                    f"Duplicate episode_index in split: {episode_index}"
                )
            seen_episodes.add(episode_index)

            if task_index not in self.task_lookup:
                raise KeyError(
                    f"Episode {episode_index} uses unknown task_index "
                    f"{task_index}"
                )

            expected_instruction = self.task_lookup[task_index]
            if manifest_instruction != expected_instruction:
                raise ValueError(
                    f"Instruction mismatch for episode {episode_index}: "
                    f"{manifest_instruction!r} != {expected_instruction!r}"
                )

            if start < 0 or end <= start:
                raise ValueError(
                    f"Invalid global frame range for episode "
                    f"{episode_index}: [{start}, {end})"
                )

            actual_length = end - start
            if actual_length != declared_length:
                raise ValueError(
                    f"Episode {episode_index} declares length "
                    f"{declared_length}, but range [{start}, {end}) "
                    f"contains {actual_length} frames"
                )

            selected_indices.extend(range(start, end))

        if len(selected_indices) != len(set(selected_indices)):
            raise ValueError(
                "Duplicate global frame indices detected in the split"
            )

        return sorted(selected_indices)

    def _load_selected_frames(self) -> HFDataset:
        parquet_dir = self.dataset_root / "data" / "chunk-000"
        parquet_files = sorted(parquet_dir.glob("*.parquet"))

        if not parquet_files:
            raise FileNotFoundError(
                f"No Parquet files found under {parquet_dir}"
            )

        full_data = load_dataset(
            "parquet",
            data_files=[str(path) for path in parquet_files],
            split="train",
            keep_in_memory=False,
        )

        missing = REQUIRED_COLUMNS - set(full_data.column_names)
        if missing:
            raise KeyError(
                f"Dataset is missing required columns: {sorted(missing)}"
            )

        # The split manifest uses the global ``index`` field. Confirm that
        # sorted Parquet shards follow that same global order.
        stored_indices = full_data["index"]
        for row_position, stored_index in enumerate(stored_indices):
            if int(stored_index) != row_position:
                raise ValueError(
                    "Parquet row order does not match the global index "
                    f"at row {row_position}: found {stored_index}"
                )

        return full_data.select(self.global_frame_indices)

    @staticmethod
    def _decode_image(value: Any) -> Image.Image:
        if isinstance(value, Image.Image):
            return value.convert("RGB")

        if isinstance(value, dict):
            image_bytes = value.get("bytes")
            image_path = value.get("path")

            if image_bytes is not None:
                with Image.open(BytesIO(image_bytes)) as image:
                    return image.convert("RGB")

            if image_path:
                with Image.open(image_path) as image:
                    return image.convert("RGB")

            raise ValueError(
                "Image record contains neither encoded bytes nor a path"
            )

        raise TypeError(
            "Unsupported image representation: "
            f"{type(value).__name__}"
        )

    def _validate_row(self, row: dict[str, Any], position: int) -> None:
        state = torch.as_tensor(
            row["observation.state"],
            dtype=torch.float32,
        )
        action = torch.as_tensor(
            row["action"],
            dtype=torch.float32,
        )

        if state.shape != (8,):
            raise ValueError(
                f"Expected 8-D state at dataset position {position}; "
                f"found shape {tuple(state.shape)}"
            )

        if action.shape != (7,):
            raise ValueError(
                f"Expected 7-D action at dataset position {position}; "
                f"found shape {tuple(action.shape)}"
            )

        if not torch.isfinite(state).all():
            raise ValueError(
                f"State contains NaN or infinity at position {position}"
            )

        if not torch.isfinite(action).all():
            raise ValueError(
                f"Action contains NaN or infinity at position {position}"
            )

        # The assignment states that actions are normalized to [-1, 1].
        if bool((action < -1.0001).any() or (action > 1.0001).any()):
            raise ValueError(
                f"Action outside [-1, 1] at position {position}: "
                f"{action.tolist()}"
            )

        task_index = int(row["task_index"])
        if task_index not in self.task_lookup:
            raise KeyError(
                f"Unknown task_index {task_index} at position {position}"
            )

    def _validate_boundary_rows(self) -> None:
        for position in {0, len(self.data) - 1}:
            self._validate_row(self.data[position], position)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, position: int) -> dict[str, Any]:
        row = self.data[position]
        self._validate_row(row, position)

        task_index = int(row["task_index"])

        return {
            # Current observation o_t
            "external_image": self._decode_image(
                row["observation.images.image"]
            ),
            "wrist_image": self._decode_image(
                row["observation.images.wrist_image"]
            ),
            "proprio_state": torch.as_tensor(
                row["observation.state"],
                dtype=torch.float32,
            ),

            # Language condition T
            "instruction": self.task_lookup[task_index],

            # Current demonstrated action a_t
            "action": torch.as_tensor(
                row["action"],
                dtype=torch.float32,
            ),

            # Metadata for checks, logging, and episode-level analysis
            "task_index": task_index,
            "episode_index": int(row["episode_index"]),
            "frame_index": int(row["frame_index"]),
            "global_index": int(row["index"]),
            "timestamp": float(row["timestamp"]),
        }


def _smoke_test() -> None:
    dataset = LiberoGoalDataset(
        dataset_root="data/libero_goal_image",
        split_manifest="data/splits/train_episodes.json",
    )

    sample = dataset[0]

    print("Number of examples:", len(dataset))
    print("Sample keys:", sorted(sample))
    print("External image:", sample["external_image"].size)
    print("Wrist image:", sample["wrist_image"].size)
    print("Proprio state:", tuple(sample["proprio_state"].shape))
    print("Action:", tuple(sample["action"].shape))
    print("Instruction:", sample["instruction"])
    print(
        "Indices:",
        {
            "task": sample["task_index"],
            "episode": sample["episode_index"],
            "frame": sample["frame_index"],
            "global": sample["global_index"],
        },
    )


if __name__ == "__main__":
    _smoke_test()
