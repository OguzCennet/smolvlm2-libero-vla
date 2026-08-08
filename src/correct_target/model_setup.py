from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoProcessor, PreTrainedConfig

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    from transformers import (
        AutoModelForVision2Seq as AutoModelForImageTextToText,
    )

from correct_target.contiguous_action_targets import (
    validate_action_token_registration,
)
from utils.action_tokenizer_openvla import OpenVLAActionTokenizer


def load_sanitized_config(
    model_id: str,
    *,
    pad_token_id: int,
):
    """Load SmolVLM config after fixing its stale top-level pad token."""

    config_dict, _ = PreTrainedConfig.get_config_dict(model_id)

    model_type = config_dict.pop("model_type")

    config_dict["pad_token_id"] = int(pad_token_id)
    config_dict["use_cache"] = False

    text_config_dict = config_dict.get("text_config")
    if isinstance(text_config_dict, dict):
        text_config_dict["pad_token_id"] = int(pad_token_id)
        text_config_dict["use_cache"] = False

    return AutoConfig.for_model(
        model_type,
        **config_dict,
    )


def load_processor_with_action_tokens(
    *,
    model_id: str,
    action_tokenizer: OpenVLAActionTokenizer,
    padding_side: str,
) -> tuple[Any, list[int]]:
    """
    Load the original processor and register all action tokens.

    This does not depend on an old experiment's saved processor.
    """
    if padding_side not in {"left", "right"}:
        raise ValueError(
            "padding_side must be either 'left' or 'right'."
        )

    processor_config = load_sanitized_config(
        model_id,
        pad_token_id=2,
    )

    processor = AutoProcessor.from_pretrained(
        model_id,
        config=processor_config,
    )

    action_tokenizer.add_tokens_to_hf_tokenizer(
        processor.tokenizer
    )

    processor.tokenizer.padding_side = padding_side

    action_token_ids = list(
        validate_action_token_registration(
            processor,
            action_tokenizer,
        )
    )

    if len(action_token_ids) != action_tokenizer.vocabulary_size:
        raise RuntimeError(
            "Registered action-token count does not match the "
            "action-tokenizer vocabulary."
        )

    return processor, action_token_ids


def build_trainable_vla_model(
    *,
    model_id: str,
    tokenizer_size: int,
    pad_token_id: int,
    action_token_ids: Sequence[int],
    dtype: torch.dtype,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
) -> torch.nn.Module:
    """
    Load the backbone, resize its vocabulary and attach:

      - LoRA to q/k/v/o projections;
      - selective trainable action-token input rows;
      - selective trainable action-token lm_head rows.
    """
    if tokenizer_size <= 0:
        raise ValueError("tokenizer_size must be positive.")

    action_token_id_list = [
        int(token_id)
        for token_id in action_token_ids
    ]

    if not action_token_id_list:
        raise ValueError("action_token_ids must not be empty.")

    if len(set(action_token_id_list)) != len(action_token_id_list):
        raise ValueError("action_token_ids contains duplicates.")

    if min(action_token_id_list) < 0:
        raise ValueError("action_token_ids contains a negative ID.")

    if max(action_token_id_list) >= tokenizer_size:
        raise ValueError(
            "An action-token ID lies outside the tokenizer vocabulary."
        )

    config = load_sanitized_config(
        model_id,
        pad_token_id=int(pad_token_id),
    )

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        config=config,
        dtype=dtype,
    )

    original_input_size = int(
        model.get_input_embeddings().weight.shape[0]
    )

    original_output_size = int(
        model.get_output_embeddings().weight.shape[0]
    )

    print("Original input vocabulary :", original_input_size)
    print("Original output vocabulary:", original_output_size)
    print("Requested vocabulary      :", tokenizer_size)

    if (
        original_input_size != tokenizer_size
        or original_output_size != tokenizer_size
    ):
        model.resize_token_embeddings(tokenizer_size)

    resized_input_size = int(
        model.get_input_embeddings().weight.shape[0]
    )

    resized_output_size = int(
        model.get_output_embeddings().weight.shape[0]
    )

    if resized_input_size != tokenizer_size:
        raise RuntimeError(
            "Input embedding vocabulary was not resized correctly."
        )

    if resized_output_size != tokenizer_size:
        raise RuntimeError(
            "Output-head vocabulary was not resized correctly."
        )

    model.config.pad_token_id = int(pad_token_id)
    model.config.use_cache = False

    if hasattr(model.config, "text_config"):
        model.config.text_config.pad_token_id = int(pad_token_id)
        model.config.text_config.use_cache = False

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        trainable_token_indices={
            "model.text_model.embed_tokens": action_token_id_list,
            "lm_head": action_token_id_list,
        },
    )

    model = get_peft_model(
        model,
        peft_config,
    )

    return model


def classify_trainable_parameter(name: str) -> str:
    lowered = name.lower()

    if "embed_tokens.token_adapter.trainable_tokens_delta" in lowered:
        return "action_input_embeddings"

    if "lm_head.token_adapter.trainable_tokens_delta" in lowered:
        return "action_lm_head"

    if "lora_" in lowered:
        return "lora"

    return "other"


def collect_trainable_parameter_groups(
    model: torch.nn.Module,
) -> dict[str, list[torch.nn.Parameter]]:
    """
    Return disjoint optimizer groups for LoRA and action-token rows.
    """
    groups: dict[str, list[torch.nn.Parameter]] = defaultdict(list)
    seen_parameter_ids: set[int] = set()

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        parameter_id = id(parameter)

        if parameter_id in seen_parameter_ids:
            raise RuntimeError(
                f"Trainable parameter appears more than once: {name}"
            )

        seen_parameter_ids.add(parameter_id)

        group_name = classify_trainable_parameter(name)
        groups[group_name].append(parameter)

    required = {
        "lora",
        "action_input_embeddings",
        "action_lm_head",
    }

    missing = required.difference(groups)

    if missing:
        raise RuntimeError(
            "Missing trainable parameter groups: "
            f"{sorted(missing)}"
        )

    if groups.get("other"):
        other_count = sum(
            parameter.numel()
            for parameter in groups["other"]
        )

        raise RuntimeError(
            "Unexpected trainable parameters were found outside the "
            f"intended groups: {other_count} parameters."
        )

    return dict(groups)


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    moved: dict[str, torch.Tensor] = {}

    for key, value in batch.items():
        value = value.to(device)

        if key == "pixel_values":
            value = value.to(dtype=dtype)

        moved[key] = value

    return moved
