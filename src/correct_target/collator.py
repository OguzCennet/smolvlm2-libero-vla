from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from correct_target.contiguous_action_targets import (
    make_contiguous_action_text,
    validate_action_token_registration,
)
from utils.action_tokenizer_openvla import OpenVLAActionTokenizer


IGNORE_INDEX = -100
EXPECTED_ACTION_DIMENSIONS = 7

SYSTEM_PROMPT = (
    "You are a vision-language-action controller for a robot arm. "
    "Predict the immediate next robot action as exactly seven action tokens "
    "in this order: delta x, delta y, delta z, axis-angle delta x, "
    "axis-angle delta y, axis-angle delta z, gripper."
)


@dataclass
class CorrectTargetCollator:
    """
    Build a VLA batch with exactly seven consecutive action-token targets.

    Input:
        - current external-camera image
        - current wrist-camera image
        - task instruction

    Target:
        - exactly seven contiguous OpenVLA-style action tokens

    All non-action positions receive label -100.
    """

    processor: Any
    action_tokenizer: OpenVLAActionTokenizer

    def __post_init__(self) -> None:
        if self.action_tokenizer.action_length != EXPECTED_ACTION_DIMENSIONS:
            raise ValueError(
                "The action tokenizer must produce exactly seven tokens, "
                f"but action_length={self.action_tokenizer.action_length}."
            )

        self.action_token_ids = validate_action_token_registration(
            self.processor,
            self.action_tokenizer,
        )

        self.action_token_id_tensor = torch.tensor(
            self.action_token_ids,
            dtype=torch.long,
        )

    @staticmethod
    def _build_user_text(instruction: str) -> str:
        instruction = str(instruction).strip()

        if not instruction:
            raise ValueError("Instruction must not be empty.")

        return (
            f"Robot instruction: {instruction}\n"
            "Predict the immediate next robot action."
        )

    def _build_messages(
        self,
        *,
        instruction: str,
        action_text: str,
    ) -> list[dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": self._build_user_text(instruction),
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": action_text,
                    }
                ],
            },
        ]

    @staticmethod
    def _validate_sample(sample: dict[str, Any], sample_index: int) -> None:
        required_fields = {
            "instruction",
            "action",
            "external_image",
            "wrist_image",
        }

        missing = required_fields.difference(sample)

        if missing:
            raise KeyError(
                f"Sample {sample_index} is missing fields: {sorted(missing)}"
            )

    @staticmethod
    def _validate_target_positions(
        *,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        expected_count: int,
    ) -> None:
        for sample_index in range(input_ids.shape[0]):
            positions = torch.nonzero(
                labels[sample_index].ne(IGNORE_INDEX),
                as_tuple=False,
            ).flatten()

            if positions.numel() != expected_count:
                raise RuntimeError(
                    f"Sample {sample_index}: expected {expected_count} "
                    f"supervised tokens, found {positions.numel()}. "
                    f"Positions: {positions.tolist()}"
                )

            expected_positions = torch.arange(
                start=positions[0],
                end=positions[0] + expected_count,
                device=positions.device,
            )

            if not torch.equal(positions, expected_positions):
                raise RuntimeError(
                    f"Sample {sample_index}: action-token positions are not "
                    f"consecutive. Positions: {positions.tolist()}"
                )

            if int(positions[0]) == 0:
                raise RuntimeError(
                    f"Sample {sample_index}: first target is at sequence "
                    "position 0, so there is no preceding causal logit."
                )

            if not torch.equal(
                labels[sample_index, positions],
                input_ids[sample_index, positions],
            ):
                raise RuntimeError(
                    f"Sample {sample_index}: supervised labels do not match "
                    "input token IDs at the target positions."
                )

    def __call__(
        self,
        samples: Sequence[dict[str, Any]],
    ) -> dict[str, torch.Tensor]:
        if not samples:
            raise ValueError("Cannot collate an empty batch.")

        prompts: list[str] = []
        image_batches: list[list[Any]] = []

        for sample_index, sample in enumerate(samples):
            self._validate_sample(sample, sample_index)

            action_text = make_contiguous_action_text(
                self.action_tokenizer,
                sample["action"],
                expected_count=EXPECTED_ACTION_DIMENSIONS,
            )

            messages = self._build_messages(
                instruction=sample["instruction"],
                action_text=action_text,
            )

            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                processor_kwargs={
                    "num_frames": self.processor.video_processor.num_frames,
                    "fps": self.processor.video_processor.fps,
                },
            )

            prompts.append(prompt)
            image_batches.append(
                [
                    sample["external_image"],
                    sample["wrist_image"],
                ]
            )

        encoded = self.processor(
            text=prompts,
            images=image_batches,
            padding=True,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"]

        valid_action_ids = self.action_token_id_tensor.to(
            device=input_ids.device
        )

        action_mask = torch.isin(
            input_ids,
            valid_action_ids,
        )

        labels = torch.full_like(
            input_ids,
            fill_value=IGNORE_INDEX,
        )

        labels[action_mask] = input_ids[action_mask]

        self._validate_target_positions(
            input_ids=input_ids,
            labels=labels,
            expected_count=EXPECTED_ACTION_DIMENSIONS,
        )

        encoded["labels"] = labels

        return {
            key: value
            for key, value in encoded.items()
            if isinstance(value, torch.Tensor)
        }
