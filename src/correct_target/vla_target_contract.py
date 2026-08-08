from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch


IGNORE_INDEX = -100
EXPECTED_ACTION_DIMENSIONS = 7


@dataclass(frozen=True)
class SampleTargetReport:
    sample_index: int
    supervised_positions: tuple[int, ...]
    predictor_positions: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    target_tokens: tuple[str, ...]


def _as_token_set(action_token_ids: Sequence[int] | torch.Tensor) -> set[int]:
    if isinstance(action_token_ids, torch.Tensor):
        values = action_token_ids.detach().cpu().reshape(-1).tolist()
    else:
        values = list(action_token_ids)
    return {int(value) for value in values}


def _token_strings(tokenizer: Any, token_ids: Sequence[int]) -> tuple[str, ...]:
    return tuple(tokenizer.convert_ids_to_tokens(list(token_ids)))


def inspect_target_contract(
    batch: Mapping[str, torch.Tensor],
    *,
    tokenizer: Any,
    action_token_ids: Sequence[int] | torch.Tensor,
    expected_count: int = EXPECTED_ACTION_DIMENSIONS,
) -> list[SampleTargetReport]:
    """Validate masking, target positions, token IDs, and causal alignment.

    Required batch fields:
      - ``input_ids``: [batch, sequence]
      - ``labels``: [batch, sequence]

    The function raises ``AssertionError`` at the first correctness violation.
    """
    if "input_ids" not in batch or "labels" not in batch:
        raise KeyError("Batch must contain both 'input_ids' and 'labels'.")

    input_ids = batch["input_ids"]
    labels = batch["labels"]

    if input_ids.ndim != 2 or labels.ndim != 2:
        raise AssertionError(
            "input_ids and labels must both be rank-2 tensors; "
            f"got {tuple(input_ids.shape)} and {tuple(labels.shape)}."
        )
    if input_ids.shape != labels.shape:
        raise AssertionError(
            "input_ids and labels must have identical shapes; "
            f"got {tuple(input_ids.shape)} and {tuple(labels.shape)}."
        )

    valid_action_ids = _as_token_set(action_token_ids)
    if not valid_action_ids:
        raise AssertionError("The valid action-token ID set is empty.")

    reports: list[SampleTargetReport] = []

    for sample_index in range(input_ids.shape[0]):
        sample_inputs = input_ids[sample_index]
        sample_labels = labels[sample_index]
        positions = torch.nonzero(
            sample_labels.ne(IGNORE_INDEX), as_tuple=False
        ).flatten()

        if positions.numel() != expected_count:
            raise AssertionError(
                f"Sample {sample_index}: expected exactly {expected_count} "
                f"supervised positions, found {positions.numel()}: "
                f"{positions.detach().cpu().tolist()}"
            )

        expected_positions = torch.arange(
            positions[0],
            positions[0] + expected_count,
            device=positions.device,
        )
        if not torch.equal(positions, expected_positions):
            raise AssertionError(
                f"Sample {sample_index}: supervised positions are not "
                f"consecutive. Found {positions.detach().cpu().tolist()}. "
                "This usually indicates hidden whitespace/newline/EOS tokens "
                "between action tokens or incorrect masking."
            )

        if int(positions[0]) == 0:
            raise AssertionError(
                f"Sample {sample_index}: first target is at position 0, so no "
                "causal logit exists immediately before it."
            )

        target_ids_tensor = sample_labels[positions]
        input_target_ids = sample_inputs[positions]

        if not torch.equal(target_ids_tensor, input_target_ids):
            raise AssertionError(
                f"Sample {sample_index}: labels at supervised positions differ "
                "from input_ids. Teacher-forced causal-LM targets must be the "
                "same token IDs at those positions before shifting."
            )

        target_ids = tuple(
            int(value) for value in target_ids_tensor.detach().cpu().tolist()
        )
        invalid_ids = [value for value in target_ids if value not in valid_action_ids]
        if invalid_ids:
            invalid_tokens = _token_strings(tokenizer, invalid_ids)
            raise AssertionError(
                f"Sample {sample_index}: supervised ordinary-vocabulary tokens "
                f"were found: {list(zip(invalid_ids, invalid_tokens, strict=True))}"
            )

        position_values = tuple(
            int(value) for value in positions.detach().cpu().tolist()
        )
        predictor_positions = tuple(position - 1 for position in position_values)
        target_tokens = _token_strings(tokenizer, target_ids)

        reports.append(
            SampleTargetReport(
                sample_index=sample_index,
                supervised_positions=position_values,
                predictor_positions=predictor_positions,
                target_token_ids=target_ids,
                target_tokens=target_tokens,
            )
        )

    return reports


def print_target_report(
    batch: Mapping[str, torch.Tensor],
    reports: Sequence[SampleTargetReport],
    *,
    tokenizer: Any,
    max_samples: int = 2,
) -> None:
    """Print readable target and causal-shift diagnostics."""
    input_ids = batch["input_ids"]

    for report in reports[:max_samples]:
        print("=" * 88)
        print(f"sample_index          : {report.sample_index}")
        print(f"supervised_positions  : {list(report.supervised_positions)}")
        print(f"predictor_positions   : {list(report.predictor_positions)}")
        print(f"target_token_ids      : {list(report.target_token_ids)}")
        print(f"target_tokens         : {list(report.target_tokens)}")
        print("causal alignment:")

        sample_inputs = input_ids[report.sample_index]
        for dimension, (predictor_pos, target_pos, target_id, target_token) in enumerate(
            zip(
                report.predictor_positions,
                report.supervised_positions,
                report.target_token_ids,
                report.target_tokens,
                strict=True,
            )
        ):
            previous_id = int(sample_inputs[predictor_pos].detach().cpu())
            previous_token = tokenizer.convert_ids_to_tokens(previous_id)
            print(
                f"  dim={dimension} logit_pos={predictor_pos:4d} "
                f"context_token={previous_token!r:18s} -> "
                f"label_pos={target_pos:4d} target={target_token!r} "
                f"target_id={target_id}"
            )


def inspect_logits_at_target_positions(
    logits: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    reports: Sequence[SampleTargetReport],
    *,
    tokenizer: Any,
    action_token_ids: Sequence[int] | torch.Tensor,
    top_k: int = 5,
    max_samples: int = 1,
) -> None:
    """Print predictions from the exact causal positions used by the LM loss."""
    input_ids = batch["input_ids"]
    if logits.ndim != 3:
        raise AssertionError(f"Expected logits [B, S, V], got {tuple(logits.shape)}.")
    if logits.shape[:2] != input_ids.shape:
        raise AssertionError(
            "Logits and input_ids must share [batch, sequence] dimensions; "
            f"got {tuple(logits.shape[:2])} and {tuple(input_ids.shape)}."
        )

    valid_ids = torch.as_tensor(
        sorted(_as_token_set(action_token_ids)),
        dtype=torch.long,
        device=logits.device,
    )
    k = min(top_k, int(valid_ids.numel()))

    for report in reports[:max_samples]:
        print("=" * 88)
        print(f"model predictions for sample {report.sample_index}")
        for dimension, (predictor_pos, target_id, target_token) in enumerate(
            zip(
                report.predictor_positions,
                report.target_token_ids,
                report.target_tokens,
                strict=True,
            )
        ):
            action_logits = logits[report.sample_index, predictor_pos, valid_ids]
            values, local_indices = torch.topk(action_logits.float(), k=k)
            predicted_ids = valid_ids[local_indices]
            predicted_tokens = tokenizer.convert_ids_to_tokens(
                predicted_ids.detach().cpu().tolist()
            )
            predicted_scores = values.detach().cpu().tolist()
            ranked = [
                (token, int(token_id), round(float(score), 5))
                for token, token_id, score in zip(
                    predicted_tokens,
                    predicted_ids.detach().cpu().tolist(),
                    predicted_scores,
                    strict=True,
                )
            ]
            print(
                f"  dim={dimension} logit_pos={predictor_pos} "
                f"target={target_token!r}/{target_id} top_action_tokens={ranked}"
            )


class ContractCheckingCollator:
    """Wrap an existing collator and assert the target contract per batch."""

    def __init__(
        self,
        base_collator: Any,
        *,
        tokenizer: Any,
        action_token_ids: Sequence[int] | torch.Tensor,
        expected_count: int = EXPECTED_ACTION_DIMENSIONS,
        print_first_batch: bool = True,
    ) -> None:
        self.base_collator = base_collator
        self.tokenizer = tokenizer
        self.action_token_ids = tuple(int(value) for value in action_token_ids)
        self.expected_count = expected_count
        self.print_first_batch = print_first_batch
        self._printed = False

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        batch = self.base_collator(samples)
        reports = inspect_target_contract(
            batch,
            tokenizer=self.tokenizer,
            action_token_ids=self.action_token_ids,
            expected_count=self.expected_count,
        )
        if self.print_first_batch and not self._printed:
            print_target_report(batch, reports, tokenizer=self.tokenizer)
            self._printed = True
        return batch
