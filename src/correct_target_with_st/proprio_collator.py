from __future__ import annotations

from typing import Any, Sequence

from correct_target.collator import CorrectTargetCollator
from correct_target.inference_collator import (
    CorrectTargetInferenceCollator,
)

from correct_target_with_st.proprio_format import (
    instruction_with_proprio,
)


def add_proprio_to_samples(
    samples: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Preserve the original sample fields and augment only the text
    presented to the model.

    This deliberately does NOT modify:
      - images
      - action
      - target tokenization
      - task/episode/frame metadata
    """

    output: list[dict[str, Any]] = []

    for sample in samples:
        if "proprio_state" not in sample:
            raise KeyError(
                "Sample does not contain 'proprio_state'."
            )

        modified = dict(sample)

        modified["instruction"] = instruction_with_proprio(
            sample["instruction"],
            sample["proprio_state"],
        )

        output.append(modified)

    return output


class ProprioCorrectTargetCollator(CorrectTargetCollator):
    """
    Training/teacher-forced Baseline-B collator.

    Baseline A:
        images + instruction -> action tokens

    Baseline B:
        images + instruction + proprio_state -> action tokens
    """

    def __call__(
        self,
        samples: Sequence[dict[str, Any]],
    ):
        return super().__call__(
            add_proprio_to_samples(samples)
        )


class ProprioCorrectTargetInferenceCollator(
    CorrectTargetInferenceCollator
):
    """
    Prompt-only inference collator for Baseline B.
    """

    def __call__(
        self,
        samples: Sequence[dict[str, Any]],
    ):
        return super().__call__(
            add_proprio_to_samples(samples)
        )
