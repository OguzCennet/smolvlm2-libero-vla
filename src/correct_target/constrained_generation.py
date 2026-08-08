from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch


ACTION_LENGTH = 7


@dataclass(frozen=True)
class ConstrainedGenerationOutput:
    """
    Result of fixed-length action-token generation.

    token_ids:
        Shape [batch_size, 7].

    scores:
        Selected pre-softmax logits, shape [batch_size, 7].

    probabilities:
        Probabilities after softmax over only the valid action-token
        vocabulary, shape [batch_size, 7].
    """

    token_ids: torch.Tensor
    scores: torch.Tensor
    probabilities: torch.Tensor


def _validate_action_token_ids(
    action_token_ids: Sequence[int] | torch.Tensor,
    *,
    vocabulary_size: int,
    device: torch.device,
) -> torch.Tensor:
    ids = torch.as_tensor(
        action_token_ids,
        dtype=torch.long,
        device=device,
    ).flatten()

    if ids.numel() == 0:
        raise ValueError("action_token_ids must not be empty.")

    if torch.unique(ids).numel() != ids.numel():
        raise ValueError("action_token_ids contains duplicate IDs.")

    if torch.any(ids < 0) or torch.any(ids >= vocabulary_size):
        raise ValueError(
            "Action-token IDs must lie inside the model vocabulary. "
            f"Valid range: [0, {vocabulary_size - 1}]."
        )

    return ids


def _prepare_model_inputs(
    batch: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """
    Move tensor inputs to the model device and remove training-only fields.

    The input batch must end at the assistant-generation prefix. It must not
    already contain ground-truth action tokens.
    """
    model_inputs: dict[str, Any] = {}

    for key, value in batch.items():
        if key == "labels":
            continue

        if isinstance(value, torch.Tensor):
            model_inputs[key] = value.to(device)
        else:
            model_inputs[key] = value

    if "input_ids" not in model_inputs:
        raise KeyError("Generation batch does not contain input_ids.")

    if "attention_mask" not in model_inputs:
        model_inputs["attention_mask"] = torch.ones_like(
            model_inputs["input_ids"],
            dtype=torch.long,
            device=device,
        )

    if model_inputs["input_ids"].ndim != 2:
        raise ValueError(
            "input_ids must have shape [batch_size, sequence_length], "
            f"found {tuple(model_inputs['input_ids'].shape)}."
        )

    if (
        model_inputs["attention_mask"].shape
        != model_inputs["input_ids"].shape
    ):
        raise ValueError(
            "attention_mask and input_ids must have identical shapes."
        )

    return model_inputs


@torch.inference_mode()
def generate_seven_action_tokens(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    *,
    action_token_ids: Sequence[int] | torch.Tensor,
    action_length: int = ACTION_LENGTH,
) -> ConstrainedGenerationOutput:
    """
    Greedily generate exactly seven action tokens.

    At every decoding step:

        1. Run the multimodal model.
        2. Read the logits at the final sequence position.
        3. Select only logits belonging to registered action tokens.
        4. Choose the highest-scoring valid action token.
        5. Append that token to input_ids.
        6. Stop manually after seven steps.

    Ordinary text tokens, EOS, newline tokens and chat-template tokens can
    never be selected because they are absent from the constrained logits.

    This function deliberately does not use model.generate(). The fixed loop
    makes the seven-step decoding contract explicit and auditable.
    """
    if action_length != ACTION_LENGTH:
        raise ValueError(
            "The current LIBERO action contract requires exactly seven "
            f"tokens, received action_length={action_length}."
        )

    try:
        model_device = next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("The model has no parameters.") from error

    model_inputs = _prepare_model_inputs(
        batch,
        device=model_device,
    )

    input_ids = model_inputs["input_ids"]
    attention_mask = model_inputs["attention_mask"]

    batch_size = input_ids.shape[0]

    selected_token_ids: list[torch.Tensor] = []
    selected_scores: list[torch.Tensor] = []
    selected_probabilities: list[torch.Tensor] = []

    model.eval()

    for _step in range(action_length):
        model_inputs["input_ids"] = input_ids
        model_inputs["attention_mask"] = attention_mask

        outputs = model(
            **model_inputs,
            use_cache=False,
            return_dict=True,
        )

        if not hasattr(outputs, "logits"):
            raise RuntimeError("Model output does not contain logits.")

        logits = outputs.logits

        if logits.ndim != 3:
            raise RuntimeError(
                "Expected logits with shape "
                "[batch_size, sequence_length, vocabulary_size], "
                f"found {tuple(logits.shape)}."
            )

        if logits.shape[0] != batch_size:
            raise RuntimeError(
                "Model output batch size differs from input batch size."
            )

        next_token_logits = logits[:, -1, :]

        valid_action_ids = _validate_action_token_ids(
            action_token_ids,
            vocabulary_size=next_token_logits.shape[-1],
            device=next_token_logits.device,
        )

        # Shape: [batch_size, number_of_action_tokens]
        constrained_logits = next_token_logits.index_select(
            dim=-1,
            index=valid_action_ids,
        )

        constrained_probabilities = torch.softmax(
            constrained_logits.float(),
            dim=-1,
        )

        selected_action_indices = constrained_logits.argmax(
            dim=-1,
        )

        next_token_ids = valid_action_ids[
            selected_action_indices
        ]

        next_token_scores = constrained_logits.gather(
            dim=-1,
            index=selected_action_indices.unsqueeze(-1),
        ).squeeze(-1)

        next_token_probabilities = constrained_probabilities.gather(
            dim=-1,
            index=selected_action_indices.unsqueeze(-1),
        ).squeeze(-1)

        selected_token_ids.append(next_token_ids)
        selected_scores.append(next_token_scores)
        selected_probabilities.append(next_token_probabilities)

        input_ids = torch.cat(
            [
                input_ids,
                next_token_ids.unsqueeze(-1),
            ],
            dim=-1,
        )

        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones(
                    (batch_size, 1),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                ),
            ],
            dim=-1,
        )

    generated_ids = torch.stack(
        selected_token_ids,
        dim=1,
    )

    generated_scores = torch.stack(
        selected_scores,
        dim=1,
    )

    generated_probabilities = torch.stack(
        selected_probabilities,
        dim=1,
    )

    if generated_ids.shape != (batch_size, ACTION_LENGTH):
        raise RuntimeError(
            "Constrained generation did not return exactly seven tokens. "
            f"Found shape {tuple(generated_ids.shape)}."
        )

    valid_action_ids = _validate_action_token_ids(
        action_token_ids,
        vocabulary_size=int(model.get_output_embeddings().weight.shape[0]),
        device=generated_ids.device,
    )

    valid_mask = torch.isin(
        generated_ids,
        valid_action_ids,
    )

    if not torch.all(valid_mask):
        invalid_ids = generated_ids[~valid_mask].detach().cpu().tolist()
        raise RuntimeError(
            "Constrained generation produced non-action token IDs: "
            f"{invalid_ids}"
        )

    return ConstrainedGenerationOutput(
        token_ids=generated_ids,
        scores=generated_scores,
        probabilities=generated_probabilities,
    )


def decode_generated_tokens(
    generated_token_ids: torch.Tensor,
    *,
    tokenizer: Any,
) -> list[list[str]]:
    """
    Convert a [batch_size, 7] tensor into action-token strings.
    """
    if generated_token_ids.ndim != 2:
        raise ValueError(
            "generated_token_ids must have shape [batch_size, 7]."
        )

    if generated_token_ids.shape[1] != ACTION_LENGTH:
        raise ValueError(
            f"Expected seven generated positions, found "
            f"{generated_token_ids.shape[1]}."
        )

    decoded: list[list[str]] = []

    for sample_ids in generated_token_ids.detach().cpu().tolist():
        tokens = tokenizer.convert_ids_to_tokens(sample_ids)

        if len(tokens) != ACTION_LENGTH:
            raise RuntimeError(
                "Tokenizer did not return exactly seven token strings."
            )

        decoded.append([str(token) for token in tokens])

    return decoded
