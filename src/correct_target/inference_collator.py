from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from correct_target.collator import SYSTEM_PROMPT


@dataclass
class CorrectTargetInferenceCollator:
    """
    Build prompt-only batches for fixed seven-step constrained generation.

    The batch contains:

        current external image
        current wrist image
        instruction
        assistant generation prefix

    It does not contain ground-truth action tokens or labels.

    Left padding guarantees that logits[:, -1, :] corresponds to the
    assistant-generation position for every sample.
    """

    processor: Any

    def __post_init__(self) -> None:
        tokenizer = self.processor.tokenizer

        if tokenizer.pad_token_id is None:
            raise ValueError(
                "The tokenizer must define pad_token_id for batched inference."
            )

        tokenizer.padding_side = "left"

        if tokenizer.padding_side != "left":
            raise RuntimeError(
                "Failed to configure tokenizer for left-padded inference."
            )

    @staticmethod
    def _validate_sample(
        sample: dict[str, Any],
        sample_index: int,
    ) -> None:
        required_fields = {
            "instruction",
            "external_image",
            "wrist_image",
        }

        missing = required_fields.difference(sample)

        if missing:
            raise KeyError(
                f"Sample {sample_index} is missing fields: {sorted(missing)}"
            )

        instruction = str(sample["instruction"]).strip()

        if not instruction:
            raise ValueError(
                f"Sample {sample_index} has an empty instruction."
            )

    @staticmethod
    def _build_user_text(instruction: str) -> str:
        return (
            f"Robot instruction: {instruction.strip()}\n"
            "Predict the immediate next robot action."
        )

    def _build_messages(
        self,
        instruction: str,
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
        ]

    def __call__(
        self,
        samples: Sequence[dict[str, Any]],
    ) -> dict[str, torch.Tensor]:
        if not samples:
            raise ValueError("Cannot collate an empty inference batch.")

        prompts: list[str] = []
        image_batches: list[list[Any]] = []

        for sample_index, sample in enumerate(samples):
            self._validate_sample(sample, sample_index)

            messages = self._build_messages(
                str(sample["instruction"]),
            )

            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                processor_kwargs={
                    "num_frames": self.processor.video_processor.num_frames,
                    "fps": self.processor.video_processor.fps,
                },
            )

            # Training chat templates insert one whitespace token between
            # "Assistant:" and the first action token. Generation must use
            # the identical prefix, otherwise the first action is predicted
            # from a different causal context.
            prompt = prompt + " "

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
        attention_mask = encoded["attention_mask"]

        if input_ids.ndim != 2:
            raise RuntimeError(
                f"Expected 2D input_ids, found {tuple(input_ids.shape)}."
            )

        if attention_mask.shape != input_ids.shape:
            raise RuntimeError(
                "attention_mask and input_ids have different shapes."
            )

        # With left padding, the final token must be non-padding for all samples.
        if not torch.all(attention_mask[:, -1].eq(1)):
            raise RuntimeError(
                "The final sequence position is padding for at least one "
                "sample. Fixed-step generation requires left padding."
            )

        if "labels" in encoded:
            raise RuntimeError(
                "Inference batches must not contain training labels."
            )

        return {
            key: value
            for key, value in encoded.items()
            if isinstance(value, torch.Tensor)
        }
