from __future__ import annotations

import argparse
import gc
from collections import Counter
import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoProcessor, StoppingCriteria, StoppingCriteriaList

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoModelForImageTextToText

from utils.action_tokenizer_openvla import ACTION_NAMES, OpenVLAActionTokenizer
from utils.libero_openvla_style_data import LiberoGoalDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data/libero_goal_image"
DEFAULT_TRAIN_MANIFEST = PROJECT_ROOT / "data/splits/train_episodes.json"
DEFAULT_VALIDATION_MANIFEST = PROJECT_ROOT / "data/splits/validation_episodes.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/full_validation_comparison.json"

SYSTEM_PROMPT = (
    "You are a vision-language-action controller for a robot arm. "
    "Predict the immediate next robot action as exactly seven action tokens "
    "in this order: delta x, delta y, delta z, axis-angle delta x, "
    "axis-angle delta y, axis-angle delta z, gripper."
)

DEFAULT_MODEL_SPECS = (
    f"final_vla|{PROJECT_ROOT / 'checkpoints/final_vla_epoch04'}|proprio",
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint: Path
    input_mode: str


@dataclass
class LoadedPolicy:
    spec: ModelSpec
    model: torch.nn.Module
    processor: Any
    action_tokenizer: OpenVLAActionTokenizer
    action_token_ids: list[int]
    device: torch.device
    dtype: torch.dtype


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare autoregressive action generation from several VLA checkpoints "
            "on exactly the same held-out LIBERO frames."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=DEFAULT_TRAIN_MANIFEST,
        help="Training split used to fit the leakage-free majority-token baseline.",
    )
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        default=DEFAULT_VALIDATION_MANIFEST,
    )
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="NAME|CHECKPOINT|MODE",
        help=(
            "Model specification. MODE must be 'image' or 'proprio'. Repeat for "
            "multiple models. Defaults to current_obs, new_logits_timeless, and proprio."
        ),
    )
    parser.add_argument(
        "--sample-indices",
        default=None,
        help="Comma-separated validation indices. Overrides --num-samples.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of evenly spaced validation frames when indices are not supplied.",
    )
    parser.add_argument(
        "--all-validation",
        action="store_true",
        help="Evaluate every frame in the validation manifest.",
    )
    parser.add_argument(
        "--print-samples",
        type=int,
        default=3,
        help="Print raw generations for the first N evaluated frames per model.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress after every N frames; use 0 to disable.",
    )
    parser.add_argument(
        "--raw-samples",
        type=int,
        default=1,
        help=(
            "Run and print unconstrained generation for the first N selected frames. "
            "Use 0 to disable; use a value >= --num-samples to print every sample."
        ),
    )
    parser.add_argument(
        "--max-generation-tokens",
        type=int,
        default=64,
        help=(
            "Maximum number of ordinary vocabulary tokens to generate while collecting "
            "seven action tokens. Separator/newline tokens are allowed."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of highest-scoring vocabulary tokens to print at each generation step.",
    )
    parser.add_argument(
        "--print-prompt",
        action="store_true",
        help="Print the exact rendered chat prompt and its decoded token sequence.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def parse_model_spec(value: str) -> ModelSpec:
    pieces = value.split("|")
    if len(pieces) != 3:
        raise ValueError(
            "Each --model must have the form NAME|CHECKPOINT|MODE; "
            f"received {value!r}."
        )

    name, checkpoint_text, input_mode = (piece.strip() for piece in pieces)
    if not name:
        raise ValueError("Model name cannot be empty.")
    if input_mode not in {"image", "proprio"}:
        raise ValueError(
            f"Input mode for {name!r} must be 'image' or 'proprio'; "
            f"received {input_mode!r}."
        )

    checkpoint = Path(checkpoint_text).expanduser().resolve()
    return ModelSpec(name=name, checkpoint=checkpoint, input_mode=input_mode)


def resolve_dtype(value: str, device: torch.device) -> torch.dtype:
    if value == "bfloat16":
        return torch.bfloat16
    if value == "float16":
        return torch.float16
    if value == "float32":
        return torch.float32

    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_adapter_weights(adapter_dir: Path) -> Path:
    candidates = (
        adapter_dir / "adapter_model.safetensors",
        adapter_dir / "adapter_model.bin",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No adapter_model.safetensors or adapter_model.bin found in {adapter_dir}."
    )


def validate_checkpoint_layout(spec: ModelSpec) -> dict[str, Path]:
    checkpoint = spec.checkpoint
    paths = {
        "checkpoint": checkpoint,
        "adapter": checkpoint / "model",
        "processor": checkpoint / "processor",
        "stats": checkpoint / "action_tokenizer_stats.json",
        "training_config": checkpoint / "training_config.json",
    }

    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    if not paths["adapter"].is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {paths['adapter']}")
    if not paths["processor"].is_dir():
        raise FileNotFoundError(f"Processor directory not found: {paths['processor']}")
    if not paths["stats"].is_file():
        raise FileNotFoundError(f"Action statistics not found: {paths['stats']}")

    paths["adapter_weights"] = locate_adapter_weights(paths["adapter"])
    return paths


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return value


def load_base_model_name(adapter_dir: Path, training_config_path: Path) -> str:
    try:
        peft_config = PeftConfig.from_pretrained(str(adapter_dir))
        name = str(peft_config.base_model_name_or_path).strip()
        if name:
            return name
    except Exception as error:
        print(f"Warning: could not read PEFT base-model name: {error}")

    if training_config_path.is_file():
        config = load_json(training_config_path)
        for key in ("model_id", "model-id", "base_model", "base_model_name"):
            value = config.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def load_base_model(
    model_name: str,
    *,
    dtype: torch.dtype,
    local_files_only: bool,
) -> torch.nn.Module:
    kwargs = {
        "low_cpu_mem_usage": True,
        "local_files_only": local_files_only,
    }

    try:
        return AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=dtype,
            **kwargs,
        )
    except TypeError:
        return AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=dtype,
            **kwargs,
        )


def valid_token_id(token_id: int | None, vocabulary_size: int) -> bool:
    return token_id is not None and 0 <= int(token_id) < vocabulary_size


def configure_special_token_ids(model: torch.nn.Module, processor: Any) -> None:
    tokenizer = processor.tokenizer
    vocabulary_size = len(tokenizer)

    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id

    if not valid_token_id(eos_token_id, vocabulary_size):
        eos_token_id = None

    if not valid_token_id(pad_token_id, vocabulary_size):
        pad_token_id = eos_token_id

    if pad_token_id is None:
        pad_token_id = 0

    tokenizer.pad_token_id = int(pad_token_id)

    model.config.pad_token_id = int(pad_token_id)
    if eos_token_id is not None:
        model.config.eos_token_id = int(eos_token_id)

    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        text_config.pad_token_id = int(pad_token_id)
        if eos_token_id is not None:
            text_config.eos_token_id = int(eos_token_id)

    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.pad_token_id = int(pad_token_id)
        if eos_token_id is not None:
            generation_config.eos_token_id = int(eos_token_id)


def load_policy(
    spec: ModelSpec,
    *,
    device: torch.device,
    dtype: torch.dtype,
    local_files_only: bool,
) -> tuple[LoadedPolicy, dict[str, Any]]:
    paths = validate_checkpoint_layout(spec)

    print("\n" + "=" * 88)
    print(f"Loading model: {spec.name}")
    print(f"Checkpoint:    {spec.checkpoint}")
    print(f"Input mode:    {spec.input_mode}")

    processor = AutoProcessor.from_pretrained(
        str(paths["processor"]),
        local_files_only=True,
    )
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "do_image_splitting"):
        image_processor.do_image_splitting = False

    action_tokenizer = OpenVLAActionTokenizer.from_stats_file(paths["stats"])
    action_tokens = action_tokenizer.get_tokens()
    action_token_ids = [
        int(token_id)
        for token_id in processor.tokenizer.convert_tokens_to_ids(action_tokens)
    ]

    if len(action_token_ids) != action_tokenizer.vocabulary_size:
        raise RuntimeError("Unexpected number of action token IDs.")
    if len(set(action_token_ids)) != action_tokenizer.vocabulary_size:
        raise RuntimeError("Action tokens do not map to unique token IDs.")

    unknown_id = processor.tokenizer.unk_token_id
    if unknown_id is not None and int(unknown_id) in action_token_ids:
        raise RuntimeError("At least one action token maps to the unknown token ID.")

    base_model_name = load_base_model_name(
        paths["adapter"],
        paths["training_config"],
    )
    print(f"Base model:    {base_model_name}")

    base_model = load_base_model(
        base_model_name,
        dtype=dtype,
        local_files_only=local_files_only,
    )

    tokenizer_size = len(processor.tokenizer)
    embedding_size = int(base_model.get_input_embeddings().num_embeddings)
    if embedding_size != tokenizer_size:
        print(f"Resizing token embeddings: {embedding_size} -> {tokenizer_size}")
        base_model.resize_token_embeddings(tokenizer_size)

    configure_special_token_ids(base_model, processor)

    model = PeftModel.from_pretrained(
        base_model,
        str(paths["adapter"]),
        is_trainable=False,
    )
    model = model.to(device)
    model.eval()

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None and hasattr(text_config, "use_cache"):
        text_config.use_cache = True

    configure_special_token_ids(model, processor)

    metadata = {
        "name": spec.name,
        "checkpoint": str(spec.checkpoint),
        "input_mode": spec.input_mode,
        "base_model": base_model_name,
        "adapter_weights": str(paths["adapter_weights"]),
        "adapter_sha256": sha256(paths["adapter_weights"]),
        "action_stats_file": str(paths["stats"]),
        "action_stats_sha256": sha256(paths["stats"]),
        "action_token_id_min": min(action_token_ids),
        "action_token_id_max": max(action_token_ids),
        "action_token_count": len(action_token_ids),
        "lower_bounds": action_tokenizer.lower_bounds.tolist(),
        "upper_bounds": action_tokenizer.upper_bounds.tolist(),
    }

    print(f"Adapter SHA256: {metadata['adapter_sha256']}")
    print(f"Stats SHA256:   {metadata['action_stats_sha256']}")
    print(
        "Action IDs:    "
        f"{metadata['action_token_id_min']}..{metadata['action_token_id_max']} "
        f"({metadata['action_token_count']} tokens)"
    )

    return (
        LoadedPolicy(
            spec=spec,
            model=model,
            processor=processor,
            action_tokenizer=action_tokenizer,
            action_token_ids=action_token_ids,
            device=device,
            dtype=dtype,
        ),
        metadata,
    )


def format_proprio_state(state: torch.Tensor | np.ndarray | Sequence[float]) -> str:
    tensor = torch.as_tensor(state, dtype=torch.float32)
    if tensor.shape != (8,):
        raise ValueError(
            f"Expected proprioceptive state shape (8,), found {tuple(tensor.shape)}."
        )
    if not torch.isfinite(tensor).all():
        raise ValueError("Proprioceptive state contains NaN or infinity.")

    values = tensor.tolist()
    return (
        "Current robot proprioceptive state:\n"
        f"end_effector_position=[{values[0]:+.5f}, {values[1]:+.5f}, {values[2]:+.5f}]\n"
        f"end_effector_axis_angle=[{values[3]:+.5f}, {values[4]:+.5f}, {values[5]:+.5f}]\n"
        f"gripper_finger_positions=[{values[6]:+.5f}, {values[7]:+.5f}]"
    )


def user_text(sample: dict[str, Any], input_mode: str) -> str:
    instruction = str(sample["instruction"]).strip()
    if not instruction:
        raise ValueError("Instruction must not be empty.")

    if input_mode == "image":
        return (
            f"Robot instruction: {instruction}\n"
            "Predict the immediate next robot action."
        )

    if input_mode == "proprio":
        return (
            f"Robot instruction: {instruction}\n\n"
            f"{format_proprio_state(sample['proprio_state'])}\n\n"
            "Predict the immediate next robot action."
        )

    raise ValueError(f"Unknown input mode: {input_mode!r}")


def build_messages(
    sample: dict[str, Any],
    input_mode: str,
    *,
    action_text: str | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": user_text(sample, input_mode)},
            ],
        },
    ]

    if action_text is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": action_text}],
            }
        )

    return messages


def build_generation_inputs(
    policy: LoadedPolicy,
    sample: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], str, list[str], list[int]]:
    target_tokens = policy.action_tokenizer.encode(sample["action"])
    target_ids = [
        int(token_id)
        for token_id in policy.processor.tokenizer.convert_tokens_to_ids(target_tokens)
    ]

    prompt_messages = build_messages(sample, policy.spec.input_mode)
    full_messages = build_messages(
        sample,
        policy.spec.input_mode,
        action_text=" ".join(target_tokens),
    )

    prompt_text = policy.processor.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = policy.processor.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if not full_text.startswith(prompt_text):
        raise RuntimeError(
            "Prompt-only chat template is not an exact prefix of the training-style "
            "prompt. Inference would not match training."
        )

    encoded = policy.processor(
        text=[prompt_text],
        images=[[sample["external_image"], sample["wrist_image"]]],
        padding=False,
        return_tensors="pt",
    )

    model_inputs: dict[str, torch.Tensor] = {}
    for key, value in encoded.items():
        if not isinstance(value, torch.Tensor):
            continue

        if value.is_floating_point():
            value = value.to(device=policy.device, dtype=policy.dtype)
        else:
            value = value.to(device=policy.device)
        model_inputs[key] = value

    return model_inputs, prompt_text, target_tokens, target_ids


def autocast_context(device: torch.device, dtype: torch.dtype) -> Any:
    if device.type == "cuda" and dtype in {torch.bfloat16, torch.float16}:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def extract_new_tokens(
    sequences: torch.Tensor,
    input_ids: torch.Tensor,
    number_of_tokens: int,
) -> torch.Tensor:
    sequence = sequences[0]
    prompt = input_ids[0]

    if sequence.numel() >= prompt.numel() and torch.equal(
        sequence[: prompt.numel()],
        prompt,
    ):
        new_tokens = sequence[prompt.numel() :]
    else:
        new_tokens = sequence

    if new_tokens.numel() < number_of_tokens:
        raise RuntimeError(
            f"Generation produced only {new_tokens.numel()} new tokens; "
            f"expected {number_of_tokens}."
        )

    return new_tokens[:number_of_tokens].detach().cpu()


class StopAfterActionTokenCount(StoppingCriteria):
    """Stop greedy generation after every batch item contains N action tokens."""

    def __init__(
        self,
        *,
        action_token_ids: Sequence[int],
        prompt_length: int,
        required_count: int,
    ) -> None:
        super().__init__()
        self.action_token_ids = {int(token_id) for token_id in action_token_ids}
        self.prompt_length = int(prompt_length)
        self.required_count = int(required_count)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor | None,
        **kwargs: Any,
    ) -> torch.BoolTensor:
        del scores, kwargs
        suffix = input_ids[:, self.prompt_length :]
        done: list[bool] = []
        for row in suffix:
            count = sum(int(token_id) in self.action_token_ids for token_id in row.tolist())
            done.append(count >= self.required_count)
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def separator_aware_generation_trace(
    policy: LoadedPolicy,
    model_inputs: dict[str, torch.Tensor],
    *,
    number_of_action_tokens: int = 7,
    max_generation_tokens: int = 64,
    top_k: int = 10,
    detailed_scores: bool = False,
) -> dict[str, Any]:
    """Generate freely and extract the first N action tokens from the output stream."""

    if max_generation_tokens < number_of_action_tokens:
        raise ValueError(
            "--max-generation-tokens must be at least the requested action-token count."
        )

    prompt_length = int(model_inputs["input_ids"].shape[1])
    stopping = StoppingCriteriaList(
        [
            StopAfterActionTokenCount(
                action_token_ids=policy.action_token_ids,
                prompt_length=prompt_length,
                required_count=number_of_action_tokens,
            )
        ]
    )

    generation_kwargs: dict[str, Any] = {
        **model_inputs,
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": int(max_generation_tokens),
        "use_cache": True,
        "pad_token_id": int(policy.processor.tokenizer.pad_token_id),
        "stopping_criteria": stopping,
        "return_dict_in_generate": True,
        "output_scores": bool(detailed_scores),
    }

    with torch.inference_mode(), autocast_context(policy.device, policy.dtype):
        output = policy.model.generate(**generation_kwargs)

    sequence = output.sequences[0].detach().cpu()
    prompt_ids_tensor = model_inputs["input_ids"][0].detach().cpu()
    if sequence.numel() >= prompt_ids_tensor.numel() and torch.equal(
        sequence[: prompt_ids_tensor.numel()], prompt_ids_tensor
    ):
        stream = sequence[prompt_ids_tensor.numel() :]
    else:
        stream = sequence

    action_id_set = set(policy.action_token_ids)
    action_positions: list[int] = []
    extracted_action_ids: list[int] = []
    for position, token_id in enumerate(stream.tolist()):
        token_id = int(token_id)
        if token_id in action_id_set:
            action_positions.append(position)
            extracted_action_ids.append(token_id)
            if len(extracted_action_ids) == number_of_action_tokens:
                break

    tokenizer = policy.processor.tokenizer
    prompt_ids = [int(value) for value in prompt_ids_tensor.tolist()]
    full_sequence_ids = [int(value) for value in sequence.tolist()]
    stream_ids = [int(value) for value in stream.tolist()]

    steps: list[dict[str, Any]] = []
    if detailed_scores:
        action_id_set = set(policy.action_token_ids)
        for step_index, score_tensor in enumerate(output.scores):
            scores = score_tensor[0].detach().float().cpu()
            probabilities = torch.softmax(scores, dim=-1)
            selected_id = stream_ids[step_index] if step_index < len(stream_ids) else None
            k = min(max(1, int(top_k)), scores.numel())
            top_scores, top_ids = torch.topk(scores, k=k)
            top_probabilities = probabilities[top_ids]
            candidates = []
            for token_id, score, probability in zip(
                top_ids.tolist(),
                top_scores.tolist(),
                top_probabilities.tolist(),
                strict=True,
            ):
                candidates.append(
                    {
                        "token_id": int(token_id),
                        "token": str(tokenizer.convert_ids_to_tokens(int(token_id))),
                        "decoded": tokenizer.decode(
                            [int(token_id)], skip_special_tokens=False
                        ),
                        "score": float(score),
                        "probability": float(probability),
                        "is_action_token": int(token_id) in action_id_set,
                    }
                )
            steps.append(
                {
                    "stream_step": step_index + 1,
                    "selected_token_id": selected_id,
                    "selected_token": (
                        str(tokenizer.convert_ids_to_tokens(selected_id))
                        if selected_id is not None
                        else None
                    ),
                    "selected_decoded": (
                        tokenizer.decode([selected_id], skip_special_tokens=False)
                        if selected_id is not None
                        else None
                    ),
                    "selected_is_action_token": (
                        selected_id in action_id_set if selected_id is not None else False
                    ),
                    "top_k": candidates,
                }
            )

    return {
        "mode": "unconstrained_separator_aware",
        "required_action_tokens": int(number_of_action_tokens),
        "max_generation_tokens": int(max_generation_tokens),
        "prompt_token_ids": prompt_ids,
        "prompt_tokens": token_strings(policy.processor, prompt_ids),
        "prompt_decoded": tokenizer.decode(prompt_ids, skip_special_tokens=False),
        "full_sequence_ids": full_sequence_ids,
        "full_sequence_tokens": token_strings(policy.processor, full_sequence_ids),
        "full_sequence_decoded": tokenizer.decode(
            full_sequence_ids, skip_special_tokens=False
        ),
        "generated_stream_ids": stream_ids,
        "generated_stream_tokens": token_strings(policy.processor, stream_ids),
        "generated_stream_decoded": tokenizer.decode(
            stream_ids, skip_special_tokens=False
        ),
        "action_token_positions_in_stream": action_positions,
        "extracted_action_token_ids": extracted_action_ids,
        "extracted_action_tokens": token_strings(
            policy.processor, extracted_action_ids
        ),
        "collected_action_token_count": len(extracted_action_ids),
        "complete_action": len(extracted_action_ids) == number_of_action_tokens,
        "terminated_at_eos": bool(
            stream_ids
            and tokenizer.eos_token_id is not None
            and stream_ids[-1] == int(tokenizer.eos_token_id)
        ),
        "steps": steps,
    }


def action_prefix_constraint(
    action_token_ids: Sequence[int],
) -> Callable[[int, torch.Tensor], list[int]]:
    allowed = [int(token_id) for token_id in action_token_ids]

    def prefix_allowed_tokens_fn(
        batch_id: int,
        generated_ids: torch.Tensor,
    ) -> list[int]:
        del batch_id, generated_ids
        return allowed

    return prefix_allowed_tokens_fn


def direct_model_logit_traces(
    policy: LoadedPolicy,
    model_inputs: dict[str, torch.Tensor],
    generated_ids: Sequence[int],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Collect true next-token logits before generation processors or constraints."""

    tokenizer = policy.processor.tokenizer
    action_id_set = set(policy.action_token_ids)
    traces: list[dict[str, Any]] = []
    prompt_input_ids = model_inputs["input_ids"]

    for step_index in range(len(generated_ids)):
        prefix_ids = torch.tensor(
            [list(generated_ids[:step_index])],
            dtype=prompt_input_ids.dtype,
            device=prompt_input_ids.device,
        )
        step_input_ids = torch.cat([prompt_input_ids, prefix_ids], dim=1)

        step_inputs: dict[str, torch.Tensor] = {}
        for key, value in model_inputs.items():
            if key == "input_ids":
                step_inputs[key] = step_input_ids
            elif key == "attention_mask":
                extension = torch.ones(
                    (value.shape[0], prefix_ids.shape[1]),
                    dtype=value.dtype,
                    device=value.device,
                )
                step_inputs[key] = torch.cat([value, extension], dim=1)
            elif key == "position_ids":
                # Rebuild monotonically increasing positions for the longer sequence.
                step_inputs[key] = torch.arange(
                    step_input_ids.shape[1],
                    dtype=value.dtype,
                    device=value.device,
                ).unsqueeze(0)
            elif key == "token_type_ids":
                if prefix_ids.shape[1] == 0:
                    step_inputs[key] = value
                else:
                    extension = value[:, -1:].expand(-1, prefix_ids.shape[1])
                    step_inputs[key] = torch.cat([value, extension], dim=1)
            else:
                step_inputs[key] = value

        with torch.inference_mode(), autocast_context(policy.device, policy.dtype):
            output = policy.model(
                **step_inputs,
                use_cache=False,
                return_dict=True,
            )

        logits = output.logits[0, -1].detach().float().cpu()
        probabilities = torch.softmax(logits, dim=-1)
        selected_id = int(generated_ids[step_index])
        selected_logit = float(logits[selected_id].item())
        selected_probability = float(probabilities[selected_id].item())
        selected_rank = int((logits > logits[selected_id]).sum().item()) + 1

        k = min(max(1, int(top_k)), logits.numel())
        top_logits, top_ids = torch.topk(logits, k=k)
        top_probabilities = probabilities[top_ids]
        candidates = []
        for token_id, logit, probability in zip(
            top_ids.tolist(),
            top_logits.tolist(),
            top_probabilities.tolist(),
            strict=True,
        ):
            candidates.append(
                {
                    "token_id": int(token_id),
                    "token": str(tokenizer.convert_ids_to_tokens(int(token_id))),
                    "decoded": tokenizer.decode([int(token_id)], skip_special_tokens=False),
                    "logit": float(logit),
                    "probability": float(probability),
                    "is_action_token": int(token_id) in action_id_set,
                }
            )

        traces.append(
            {
                "step": step_index + 1,
                "selected_token_id": selected_id,
                "selected_token": str(tokenizer.convert_ids_to_tokens(selected_id)),
                "selected_raw_logit": selected_logit,
                "selected_raw_probability": selected_probability,
                "selected_raw_rank": selected_rank,
                "top_k_raw_model_logits": candidates,
            }
        )

    return traces


def generation_trace(
    policy: LoadedPolicy,
    model_inputs: dict[str, torch.Tensor],
    *,
    constrain_to_actions: bool,
    number_of_tokens: int = 7,
    top_k: int = 10,
) -> dict[str, Any]:
    """Run generation and preserve the complete raw generation trace."""

    generation_kwargs: dict[str, Any] = {
        **model_inputs,
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": number_of_tokens,
        "min_new_tokens": number_of_tokens,
        "use_cache": True,
        "pad_token_id": int(policy.processor.tokenizer.pad_token_id),
        "return_dict_in_generate": True,
        "output_scores": True,
    }

    if constrain_to_actions:
        generation_kwargs["prefix_allowed_tokens_fn"] = action_prefix_constraint(
            policy.action_token_ids
        )

    with torch.inference_mode(), autocast_context(policy.device, policy.dtype):
        output = policy.model.generate(**generation_kwargs)

    sequences = output.sequences.detach().cpu()
    input_ids = model_inputs["input_ids"].detach().cpu()
    new_tokens = extract_new_tokens(sequences, input_ids, number_of_tokens)

    tokenizer = policy.processor.tokenizer
    prompt_ids = [int(value) for value in input_ids[0].tolist()]
    full_sequence_ids = [int(value) for value in sequences[0].tolist()]
    generated_ids = [int(value) for value in new_tokens.tolist()]

    step_traces: list[dict[str, Any]] = []
    for step_index, score_tensor in enumerate(output.scores):
        # With greedy generation, scores has shape [1, vocabulary_size].
        scores = score_tensor[0].detach().float().cpu()
        probabilities = torch.softmax(scores, dim=-1)
        k = min(max(1, int(top_k)), scores.numel())
        top_scores, top_ids = torch.topk(scores, k=k)
        top_probabilities = probabilities[top_ids]

        selected_id = generated_ids[step_index] if step_index < len(generated_ids) else None
        selected_score = None
        selected_probability = None
        if selected_id is not None:
            selected_score = float(scores[selected_id].item())
            selected_probability = float(probabilities[selected_id].item())

        candidates = []
        for token_id, score, probability in zip(
            top_ids.tolist(),
            top_scores.tolist(),
            top_probabilities.tolist(),
            strict=True,
        ):
            candidates.append(
                {
                    "token_id": int(token_id),
                    "token": str(tokenizer.convert_ids_to_tokens(int(token_id))),
                    "decoded": tokenizer.decode([int(token_id)], skip_special_tokens=False),
                    "score": float(score),
                    "probability": float(probability),
                    "is_action_token": int(token_id) in set(policy.action_token_ids),
                }
            )

        step_traces.append(
            {
                "step": step_index + 1,
                "selected_token_id": selected_id,
                "selected_token": (
                    str(tokenizer.convert_ids_to_tokens(selected_id))
                    if selected_id is not None
                    else None
                ),
                "selected_decoded": (
                    tokenizer.decode([selected_id], skip_special_tokens=False)
                    if selected_id is not None
                    else None
                ),
                "selected_score": selected_score,
                "selected_probability": selected_probability,
                "top_k": candidates,
            }
        )

    raw_model_steps = direct_model_logit_traces(
        policy,
        model_inputs,
        generated_ids,
        top_k=top_k,
    )
    for processed_step, raw_step in zip(step_traces, raw_model_steps, strict=True):
        processed_step["raw_model"] = raw_step

    return {
        "constrained_to_action_vocabulary": bool(constrain_to_actions),
        "prompt_token_ids": prompt_ids,
        "prompt_tokens": token_strings(policy.processor, prompt_ids),
        "prompt_decoded": tokenizer.decode(prompt_ids, skip_special_tokens=False),
        "full_sequence_ids": full_sequence_ids,
        "full_sequence_tokens": token_strings(policy.processor, full_sequence_ids),
        "full_sequence_decoded": tokenizer.decode(
            full_sequence_ids,
            skip_special_tokens=False,
        ),
        "generated_token_ids": generated_ids,
        "generated_tokens": token_strings(policy.processor, generated_ids),
        "generated_decoded": tokenizer.decode(
            generated_ids,
            skip_special_tokens=False,
        ),
        "steps": step_traces,
    }


def token_strings(processor: Any, token_ids: Sequence[int]) -> list[str]:
    return [
        str(token)
        for token in processor.tokenizer.convert_ids_to_tokens(
            [int(token_id) for token_id in token_ids]
        )
    ]


def decode_action(
    action_tokenizer: OpenVLAActionTokenizer,
    tokens: Sequence[str],
) -> np.ndarray:
    action = np.asarray(action_tokenizer.decode(tokens), dtype=np.float64).reshape(7)
    action = np.clip(action, -1.0, 1.0)
    action[6] = 1.0 if action[6] >= 0.0 else -1.0
    return action


def evaluate_extracted_action(
    policy: LoadedPolicy,
    predicted_ids: Sequence[int],
    target_ids: Sequence[int],
    target_action: np.ndarray,
    *,
    required_count: int = 7,
) -> dict[str, Any]:
    predicted_id_list = [int(value) for value in predicted_ids[:required_count]]
    predicted_tokens = token_strings(policy.processor, predicted_id_list)
    action_id_set = set(policy.action_token_ids)
    valid_action_tokens = all(token_id in action_id_set for token_id in predicted_id_list)
    complete_action = len(predicted_id_list) == required_count

    per_dimension_correct = [False] * required_count
    for dimension, predicted_id in enumerate(predicted_id_list):
        if dimension < len(target_ids):
            per_dimension_correct[dimension] = predicted_id == int(target_ids[dimension])

    correct_count = sum(per_dimension_correct)
    result: dict[str, Any] = {
        "token_ids": predicted_id_list,
        "tokens": predicted_tokens,
        "text": policy.processor.tokenizer.decode(
            predicted_id_list, skip_special_tokens=False
        ),
        "valid_action_tokens": bool(valid_action_tokens),
        "complete_action": bool(complete_action),
        "missing_action_tokens": max(0, required_count - len(predicted_id_list)),
        "per_dimension_correct": per_dimension_correct,
        "token_accuracy": float(correct_count / required_count),
        "exact_match": bool(complete_action and all(per_dimension_correct)),
    }

    if complete_action and valid_action_tokens:
        predicted_action = decode_action(policy.action_tokenizer, predicted_tokens)
        absolute_error = np.abs(predicted_action - target_action)
        result.update(
            {
                "decoded_action": predicted_action.tolist(),
                "absolute_error": absolute_error.tolist(),
                "mae": float(absolute_error.mean()),
            }
        )

    return result


def infer_one_sample(
    policy: LoadedPolicy,
    sample: dict[str, Any],
    sample_index: int,
    *,
    detailed_scores: bool,
    top_k: int,
    print_prompt: bool,
    max_generation_tokens: int,
    print_sample: bool,
    retain_trace: bool,
) -> dict[str, Any]:
    model_inputs, prompt_text, target_tokens, target_ids = build_generation_inputs(
        policy,
        sample,
    )

    target_action = np.asarray(sample["action"], dtype=np.float64).reshape(7)
    trace = separator_aware_generation_trace(
        policy,
        model_inputs,
        number_of_action_tokens=7,
        max_generation_tokens=max_generation_tokens,
        top_k=top_k,
        detailed_scores=detailed_scores,
    )
    evaluation = evaluate_extracted_action(
        policy,
        trace["extracted_action_token_ids"],
        target_ids,
        target_action,
        required_count=7,
    )
    evaluation["collected_action_token_count"] = int(
        trace["collected_action_token_count"]
    )
    evaluation["terminated_at_eos"] = bool(trace["terminated_at_eos"])
    if retain_trace:
        evaluation["generation_trace"] = trace

    result = {
        "sample_index": sample_index,
        "task_index": int(sample["task_index"]),
        "episode_index": int(sample["episode_index"]),
        "frame_index": int(sample["frame_index"]),
        "global_index": int(sample["global_index"]),
        "instruction": str(sample["instruction"]),
        "prompt_length": int(model_inputs["input_ids"].shape[1]),
        **({"prompt_text": prompt_text} if retain_trace else {}),
        "target_action": target_action.tolist(),
        "target_token_ids": target_ids,
        "target_tokens": target_tokens,
        "separator_aware": evaluation,
    }

    if print_sample:
        print("\n" + "-" * 88)
        print(
            f"[{policy.spec.name}] sample={sample_index} task={result['task_index']} "
            f"episode={result['episode_index']} frame={result['frame_index']}"
        )
        print(f"Instruction: {result['instruction']}")
        print(f"Target:      {' '.join(target_tokens)}")
        print("\nRAW GENERATED STREAM")
        print(f"IDs:         {trace['generated_stream_ids']}")
        print(f"Tokens:      {trace['generated_stream_tokens']}")
        print(f"Decoded:     {trace['generated_stream_decoded']!r}")
        print(f"Action positions in stream: {trace['action_token_positions_in_stream']}")
        print(
            "Collected:   "
            f"{trace['collected_action_token_count']}/7 action tokens "
            f"(complete={trace['complete_action']}, eos={trace['terminated_at_eos']})"
        )
        print(
            "Extracted:   "
            + (
                " ".join(trace["extracted_action_tokens"])
                if trace["extracted_action_tokens"]
                else "<none>"
            )
        )
        print(f"Correct:     {evaluation['per_dimension_correct']}")
        print(
            f"Token acc:   {evaluation['token_accuracy']:.4f} | "
            f"exact={evaluation['exact_match']} | "
            f"missing={evaluation['missing_action_tokens']} | "
            f"MAE={evaluation.get('mae', float('nan')):.6f}"
        )

        if print_prompt:
            print("\nEXACT RENDERED PROMPT")
            print("=" * 88)
            print(prompt_text)
            print("=" * 88)
            print("Prompt token IDs:")
            print(trace["prompt_token_ids"])
            print("Prompt decoded from IDs:")
            print(trace["prompt_decoded"])

        if detailed_scores:
            print("\nPER-STREAM-TOKEN TOP-K SCORES")
            for step in trace["steps"]:
                print(
                    f"  stream_step={step['stream_step']} "
                    f"selected={step['selected_token']!r} "
                    f"decoded={step['selected_decoded']!r} "
                    f"action={step['selected_is_action_token']}"
                )
                for rank, candidate in enumerate(step["top_k"], start=1):
                    print(
                        f"    {rank:02d}. id={candidate['token_id']} "
                        f"token={candidate['token']!r} "
                        f"decoded={candidate['decoded']!r} "
                        f"score={candidate['score']:.6f} "
                        f"prob={candidate['probability']:.8f} "
                        f"action={candidate['is_action_token']}"
                    )

    return result


def select_sample_indices(
    dataset_length: int,
    *,
    explicit: str | None,
    count: int,
) -> list[int]:
    if dataset_length < 1:
        raise ValueError("Validation dataset is empty.")

    if explicit is not None:
        indices = [
            int(piece.strip())
            for piece in explicit.split(",")
            if piece.strip()
        ]
        if not indices:
            raise ValueError("--sample-indices did not contain any indices.")
    else:
        if count < 1:
            raise ValueError("--num-samples must be positive.")
        count = min(count, dataset_length)
        indices = np.linspace(0, dataset_length - 1, num=count, dtype=int).tolist()

    unique_indices: list[int] = []
    seen: set[int] = set()
    for index in indices:
        if index < 0:
            index += dataset_length
        if not 0 <= index < dataset_length:
            raise IndexError(
                f"Validation index {index} is outside [0, {dataset_length - 1}]."
            )
        if index not in seen:
            seen.add(index)
            unique_indices.append(index)

    return unique_indices


def summarize_model(model_result: dict[str, Any]) -> dict[str, Any]:
    samples = model_result["samples"]
    evaluations = [sample["separator_aware"] for sample in samples]
    token_accuracies = [evaluation["token_accuracy"] for evaluation in evaluations]
    exact_matches = [evaluation["exact_match"] for evaluation in evaluations]
    complete_actions = [evaluation["complete_action"] for evaluation in evaluations]
    collected_counts = [
        evaluation["collected_action_token_count"]
        for evaluation in evaluations
    ]
    maes = [
        evaluation["mae"]
        for evaluation in evaluations
        if "mae" in evaluation
    ]

    dimension_correct = np.zeros(7, dtype=np.int64)
    for evaluation in evaluations:
        dimension_correct += np.asarray(
            evaluation["per_dimension_correct"],
            dtype=np.int64,
        )

    dimension_absolute_errors: list[list[float]] = [[] for _ in range(7)]
    complete_sequences: list[tuple[int, ...]] = []
    for evaluation in evaluations:
        if evaluation.get("complete_action"):
            complete_sequences.append(tuple(int(v) for v in evaluation["token_ids"]))
        if "absolute_error" in evaluation:
            for dimension, value in enumerate(evaluation["absolute_error"]):
                dimension_absolute_errors[dimension].append(float(value))

    per_dimension_mae = [
        float(np.mean(values)) if values else None
        for values in dimension_absolute_errors
    ]

    return {
        "samples": len(samples),
        "complete_action_rate": float(np.mean(complete_actions)),
        "mean_collected_action_tokens": float(np.mean(collected_counts)),
        "token_accuracy": float(np.mean(token_accuracies)),
        "action_exact_accuracy": float(np.mean(exact_matches)),
        "dimension_accuracy": (dimension_correct / max(1, len(samples))).tolist(),
        "continuous_mae_complete_actions_only": (
            float(np.mean(maes)) if maes else None
        ),
        "per_dimension_mae_complete_actions_only": per_dimension_mae,
        "unique_complete_action_sequences": len(set(complete_sequences)),
        "unique_complete_sequence_fraction": (
            len(set(complete_sequences)) / max(1, len(complete_sequences))
        ),
    }



def encode_action_rows(
    action_tokenizer: OpenVLAActionTokenizer,
    actions: np.ndarray,
) -> list[list[str]]:
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 7:
        raise ValueError(f"Expected action array shape [N, 7], found {array.shape}.")
    return [
        [str(token) for token in action_tokenizer.encode(action)]
        for action in array
    ]


def compute_training_majority_baseline(
    *,
    action_tokenizer: OpenVLAActionTokenizer,
    training_actions: np.ndarray,
    validation_actions: np.ndarray,
) -> dict[str, Any]:
    """Fit one constant majority token per action dimension on training labels."""

    training_tokens = encode_action_rows(action_tokenizer, training_actions)
    validation_tokens = encode_action_rows(action_tokenizer, validation_actions)
    validation_array = np.asarray(validation_actions, dtype=np.float64)

    majority_tokens: list[str] = []
    majority_counts: list[int] = []
    distributions: list[dict[str, int]] = []

    for dimension in range(7):
        counter = Counter(row[dimension] for row in training_tokens)
        token, count = sorted(
            counter.items(),
            key=lambda item: (-item[1], item[0]),
        )[0]
        majority_tokens.append(token)
        majority_counts.append(int(count))
        distributions.append(dict(sorted(counter.items())))

    predicted_action = decode_action(action_tokenizer, majority_tokens)
    dimension_correct = np.zeros(7, dtype=np.int64)
    exact_count = 0

    for target_tokens in validation_tokens:
        correct = np.asarray(
            [
                prediction == target
                for prediction, target in zip(
                    majority_tokens,
                    target_tokens,
                    strict=True,
                )
            ],
            dtype=np.int64,
        )
        dimension_correct += correct
        exact_count += int(bool(correct.all()))

    absolute_errors = np.abs(validation_array - predicted_action[None, :])
    validation_count = len(validation_tokens)
    training_count = len(training_tokens)

    return {
        "name": "training_set_per_dimension_majority",
        "fit_split": "train",
        "evaluation_split": "validation",
        "training_samples": training_count,
        "validation_samples": validation_count,
        "tokens": majority_tokens,
        "decoded_action": predicted_action.tolist(),
        "training_majority_counts": majority_counts,
        "training_majority_fractions": [
            count / training_count for count in majority_counts
        ],
        "training_token_distributions": distributions,
        "token_accuracy": float(
            dimension_correct.sum() / (validation_count * 7)
        ),
        "action_exact_accuracy": float(exact_count / validation_count),
        "dimension_accuracy": (
            dimension_correct / validation_count
        ).tolist(),
        "continuous_mae": float(absolute_errors.mean()),
        "per_dimension_mae": absolute_errors.mean(axis=0).tolist(),
    }

def compare_models_to_majority_baseline(
    model_results: Sequence[dict[str, Any]],
    baseline: dict[str, Any],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    baseline_mae = float(baseline["continuous_mae"])
    baseline_dimension_accuracy = np.asarray(
        baseline["dimension_accuracy"], dtype=np.float64
    )

    for model_result in model_results:
        summary = model_result["summary"]
        model_mae = summary["continuous_mae_complete_actions_only"]
        model_dimension_accuracy = np.asarray(
            summary["dimension_accuracy"], dtype=np.float64
        )
        comparisons.append(
            {
                "model": model_result["metadata"]["name"],
                "token_accuracy_delta_vs_training_majority": float(
                    summary["token_accuracy"] - baseline["token_accuracy"]
                ),
                "action_exact_accuracy_delta_vs_training_majority": float(
                    summary["action_exact_accuracy"]
                    - baseline["action_exact_accuracy"]
                ),
                "dimension_accuracy_delta_vs_training_majority": (
                    model_dimension_accuracy - baseline_dimension_accuracy
                ).tolist(),
                "continuous_mae_improvement_vs_training_majority": (
                    float(baseline_mae - model_mae)
                    if model_mae is not None
                    else None
                ),
            }
        )

    return comparisons

def compare_model_predictions(
    model_results: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []

    for left, right in combinations(model_results, 2):
        left_samples = left["samples"]
        right_samples = right["samples"]
        if len(left_samples) != len(right_samples):
            raise RuntimeError("Models were evaluated on different sample counts.")

        identical_sequences = 0
        token_disagreements = 0
        total_positions = 0

        for left_sample, right_sample in zip(left_samples, right_samples, strict=True):
            if left_sample["sample_index"] != right_sample["sample_index"]:
                raise RuntimeError("Models were evaluated on different sample indices.")

            left_ids = left_sample["separator_aware"]["token_ids"]
            right_ids = right_sample["separator_aware"]["token_ids"]
            identical_sequences += int(left_ids == right_ids and len(left_ids) == 7)

            for position in range(7):
                left_id = left_ids[position] if position < len(left_ids) else None
                right_id = right_ids[position] if position < len(right_ids) else None
                token_disagreements += int(left_id != right_id)
                total_positions += 1

        comparisons.append(
            {
                "left": left["metadata"]["name"],
                "right": right["metadata"]["name"],
                "identical_complete_action_sequences": identical_sequences,
                "sample_count": len(left_samples),
                "identical_complete_sequence_fraction": (
                    identical_sequences / max(1, len(left_samples))
                ),
                "seven_position_disagreement_fraction": (
                    token_disagreements / max(1, total_positions)
                ),
            }
        )

    return comparisons


def unload_policy(policy: LoadedPolicy) -> None:
    del policy.model
    del policy.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")

    dtype = resolve_dtype(args.dtype, device)
    spec_values = args.model if args.model is not None else list(DEFAULT_MODEL_SPECS)
    specs = [parse_model_spec(value) for value in spec_values]

    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("Model names must be unique.")

    print("===== INFERENCE COMPARISON CONFIGURATION =====")
    print(f"Device:              {device}")
    print(f"Dtype:               {dtype}")
    print(f"Dataset:             {args.dataset_root.resolve()}")
    print(f"Train manifest:      {args.train_manifest.resolve()}")
    print(f"Validation manifest: {args.validation_manifest.resolve()}")

    dataset = LiberoGoalDataset(
        dataset_root=args.dataset_root,
        split_manifest=args.validation_manifest,
    )
    if args.all_validation:
        if args.sample_indices is not None:
            raise ValueError("--all-validation cannot be combined with --sample-indices.")
        sample_indices = list(range(len(dataset)))
    else:
        sample_indices = select_sample_indices(
            len(dataset),
            explicit=args.sample_indices,
            count=args.num_samples,
        )

    first_paths = validate_checkpoint_layout(specs[0])
    baseline_action_tokenizer = OpenVLAActionTokenizer.from_stats_file(
        first_paths["stats"]
    )
    training_dataset = LiberoGoalDataset(
        dataset_root=args.dataset_root,
        split_manifest=args.train_manifest,
    )
    training_actions = np.asarray(
        training_dataset.data["action"],
        dtype=np.float64,
    )
    if args.all_validation:
        baseline_validation_actions = np.asarray(
            dataset.data["action"],
            dtype=np.float64,
        )
    else:
        validation_action_column = dataset.data["action"]
        baseline_validation_actions = np.asarray(
            [validation_action_column[index] for index in sample_indices],
            dtype=np.float64,
        )
    majority_baseline = compute_training_majority_baseline(
        action_tokenizer=baseline_action_tokenizer,
        training_actions=training_actions,
        validation_actions=baseline_validation_actions,
    )
    del training_dataset, training_actions, baseline_validation_actions
    gc.collect()

    print(f"Validation frames:   {len(dataset)}")
    if args.all_validation:
        print(f"Selected indices:    all {len(sample_indices)} validation frames")
    else:
        print(f"Selected indices:    {sample_indices}")
    print(f"Printed samples:     first {max(0, args.print_samples)} per model")
    print(f"Progress interval:   {max(0, args.progress_every)}")
    print(f"Detailed score traces:first {max(0, args.raw_samples)} samples per model")
    print(f"Max generated tokens:{args.max_generation_tokens}")
    print(f"Top-k trace:         {args.top_k} tokens per generation step")
    print(f"Print exact prompt:  {args.print_prompt}")

    result: dict[str, Any] = {
        "configuration": {
            "device": str(device),
            "dtype": str(dtype),
            "dataset_root": str(args.dataset_root.resolve()),
            "train_manifest": str(args.train_manifest.resolve()),
            "validation_manifest": str(args.validation_manifest.resolve()),
            "validation_frames": len(dataset),
            "all_validation": bool(args.all_validation),
            "sample_indices": sample_indices,
            "printed_samples": max(0, args.print_samples),
            "progress_every": max(0, args.progress_every),
            "detailed_score_samples": max(0, args.raw_samples),
            "max_generation_tokens": int(args.max_generation_tokens),
            "top_k": args.top_k,
            "print_prompt": bool(args.print_prompt),
        },
        "models": [],
    }

    for spec in specs:
        policy, metadata = load_policy(
            spec,
            device=device,
            dtype=dtype,
            local_files_only=args.local_files_only,
        )

        model_result: dict[str, Any] = {
            "metadata": metadata,
            "samples": [],
        }

        try:
            total_samples = len(sample_indices)
            for ordinal, sample_index in enumerate(sample_indices):
                sample = dataset[sample_index]
                print_sample = ordinal < max(0, args.print_samples)
                detailed_scores = ordinal < max(0, args.raw_samples)
                retain_trace = print_sample or detailed_scores or args.print_prompt
                model_result["samples"].append(
                    infer_one_sample(
                        policy,
                        sample,
                        sample_index,
                        detailed_scores=detailed_scores,
                        top_k=args.top_k,
                        print_prompt=(args.print_prompt and print_sample),
                        max_generation_tokens=args.max_generation_tokens,
                        print_sample=print_sample,
                        retain_trace=retain_trace,
                    )
                )
                completed = ordinal + 1
                if (
                    args.progress_every > 0
                    and (completed % args.progress_every == 0 or completed == total_samples)
                ):
                    print(
                        f"[{spec.name}] progress: {completed}/{total_samples} "
                        f"validation frames"
                    )
        finally:
            unload_policy(policy)

        model_result["summary"] = summarize_model(model_result)
        result["models"].append(model_result)

        summary = model_result["summary"]
        print("\n" + "=" * 88)
        print(f"SUMMARY: {spec.name}")
        print(f"Complete action rate: {summary['complete_action_rate']:.4f}")
        print(f"Mean actions found:   {summary['mean_collected_action_tokens']:.3f}/7")
        print(f"Token accuracy:       {summary['token_accuracy']:.4f}")
        print(f"Action exact accuracy:{summary['action_exact_accuracy']:.4f}")
        print(f"Dimension accuracy:   {summary['dimension_accuracy']}")
        print(f"Per-dimension MAE:    {summary['per_dimension_mae_complete_actions_only']}")
        print(
            "Unique complete seqs: "
            f"{summary['unique_complete_action_sequences']} "
            f"({summary['unique_complete_sequence_fraction']:.4f})"
        )
        mae = summary['continuous_mae_complete_actions_only']
        print(
            "Continuous MAE:       "
            + (f"{mae:.6f} (complete actions only)" if mae is not None else "N/A")
        )

    result["majority_baseline"] = majority_baseline
    result["model_vs_majority_baseline"] = compare_models_to_majority_baseline(
        result["models"],
        result["majority_baseline"],
    )

    baseline = result["majority_baseline"]
    print("\n" + "=" * 88)
    print("TRAINING-SET PER-DIMENSION MAJORITY-TOKEN BASELINE")
    print(f"Tokens:               {' '.join(baseline['tokens'])}")
    print(f"Train majority frac:  {baseline['training_majority_fractions']}")
    print(f"Token accuracy:       {baseline['token_accuracy']:.4f}")
    print(f"Action exact accuracy:{baseline['action_exact_accuracy']:.4f}")
    print(f"Dimension accuracy:   {baseline['dimension_accuracy']}")
    print(f"Continuous MAE:       {baseline['continuous_mae']:.6f}")
    print(f"Per-dimension MAE:    {baseline['per_dimension_mae']}")

    print("\nMODEL DELTAS VS TRAINING MAJORITY BASELINE")
    for comparison in result["model_vs_majority_baseline"]:
        print(
            f"{comparison['model']}: "
            f"token_acc_delta={comparison['token_accuracy_delta_vs_training_majority']:+.4f}, "
            f"exact_delta={comparison['action_exact_accuracy_delta_vs_training_majority']:+.4f}, "
            f"MAE_improvement={comparison['continuous_mae_improvement_vs_training_majority']:+.6f}"
            if comparison['continuous_mae_improvement_vs_training_majority'] is not None
            else f"{comparison['model']}: MAE unavailable"
        )

    result["pairwise_comparisons"] = compare_model_predictions(result["models"])

    print("\n" + "=" * 88)
    print("PAIRWISE PREDICTION COMPARISON")
    for comparison in result["pairwise_comparisons"]:
        print(
            f"{comparison['left']} vs {comparison['right']}: "
            f"identical complete sequences="
            f"{comparison['identical_complete_action_sequences']}/{comparison['sample_count']}, "
            f"7-position disagreement="
            f"{comparison['seven_position_disagreement_fraction']:.4f}"
        )

    stats_hashes = {
        model_result["metadata"]["action_stats_sha256"]
        for model_result in result["models"]
    }
    result["all_action_stats_identical"] = len(stats_hashes) == 1
    print(
        "Action-tokenizer statistics identical across checkpoints:",
        result["all_action_stats_identical"],
    )

    args.output = args.output.expanduser().resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    print(f"\nSaved comparison: {args.output}")


if __name__ == "__main__":
    main()
