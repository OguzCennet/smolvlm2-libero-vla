from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from correct_target.collator import CorrectTargetCollator
from correct_target.constrained_generation import (
    decode_generated_tokens,
    generate_seven_action_tokens,
)
from correct_target.inference_collator import (
    CorrectTargetInferenceCollator,
)
from correct_target.model_setup import (
    build_trainable_vla_model,
    collect_trainable_parameter_groups,
    load_processor_with_action_tokens,
    move_batch_to_device,
)
from utils.action_tokenizer_openvla import OpenVLAActionTokenizer
from utils.libero_openvla_style_data import LiberoGoalDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTION_LENGTH = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Overfit SmolVLM2 on exactly 32 fixed frames using corrected "
            "contiguous targets and fixed seven-step constrained generation."
        )
    )

    parser.add_argument(
        "--model-id",
        default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    )
    parser.add_argument(
        "--action-stats",
        default=str(
            PROJECT_ROOT
            / "configs/action_tokenizer_stats.json"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        default=str(PROJECT_ROOT / "data/libero_goal_image"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "data/splits/train_episodes.json"),
    )
    parser.add_argument(
        "--indices-file",
        default=str(
            PROJECT_ROOT
            / "code/correct_target/overfit_32_indices.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT
            / "artifacts/correct_target_overfit_32"
        ),
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=5)

    parser.add_argument("--lora-learning-rate", type=float, default=2e-4)
    parser.add_argument("--action-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_fixed_indices(path: str) -> list[int]:
    index_path = Path(path)

    if not index_path.is_file():
        raise FileNotFoundError(
            f"Index file does not exist: {index_path}"
        )

    payload = json.loads(index_path.read_text())
    indices = [int(index) for index in payload["indices"]]

    if len(indices) != 32:
        raise ValueError(
            f"Expected exactly 32 indices, found {len(indices)}."
        )

    if len(set(indices)) != 32:
        raise ValueError("The fixed index list contains duplicates.")

    return indices


def sample_batches(
    samples: Sequence[dict[str, Any]],
    batch_size: int,
):
    for start in range(0, len(samples), batch_size):
        yield samples[start : start + batch_size]


def expected_action_ids(
    samples: Sequence[dict[str, Any]],
    *,
    action_tokenizer: OpenVLAActionTokenizer,
    tokenizer: Any,
) -> torch.Tensor:
    rows: list[list[int]] = []

    for sample in samples:
        tokens = action_tokenizer.encode(sample["action"])
        token_ids = tokenizer.convert_tokens_to_ids(tokens)

        if len(token_ids) != ACTION_LENGTH:
            raise RuntimeError(
                f"Expected seven target IDs, found {len(token_ids)}."
            )

        rows.append([int(token_id) for token_id in token_ids])

    return torch.tensor(rows, dtype=torch.long)


def initialize_metric_counts() -> dict[str, Any]:
    return {
        "examples": 0,
        "tokens": 0,
        "correct_by_dimension": torch.zeros(
            ACTION_LENGTH,
            dtype=torch.long,
        ),
        "exact_correct": 0,
    }


def finalize_accuracy_metrics(
    counts: dict[str, Any],
) -> dict[str, Any]:
    examples = int(counts["examples"])
    tokens = int(counts["tokens"])
    correct_by_dimension = counts["correct_by_dimension"]

    if examples <= 0 or tokens <= 0:
        raise RuntimeError("No examples were evaluated.")

    return {
        "examples": examples,
        "token_accuracy": (
            int(correct_by_dimension.sum().item()) / tokens
        ),
        "exact_accuracy": (
            int(counts["exact_correct"]) / examples
        ),
        "dimension_accuracy": [
            int(value) / examples
            for value in correct_by_dimension.tolist()
        ],
    }


@torch.inference_mode()
def evaluate_teacher_forced(
    model: torch.nn.Module,
    samples: Sequence[dict[str, Any]],
    *,
    collator: CorrectTargetCollator,
    action_token_ids: Sequence[int],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    model.eval()

    full_counts = initialize_metric_counts()
    constrained_counts = initialize_metric_counts()

    weighted_loss = 0.0
    supervised_tokens = 0

    valid_action_ids = torch.tensor(
        list(action_token_ids),
        dtype=torch.long,
        device=device,
    )

    for sample_batch in sample_batches(samples, batch_size):
        batch = collator(sample_batch)
        batch = move_batch_to_device(
            batch,
            device=device,
            dtype=dtype,
        )

        outputs = model(
            **batch,
            use_cache=False,
            return_dict=True,
        )

        labels = batch["labels"]
        logits = outputs.logits

        batch_supervised = int(labels.ne(-100).sum().item())

        weighted_loss += (
            float(outputs.loss.detach().float().item())
            * batch_supervised
        )
        supervised_tokens += batch_supervised

        for sample_index in range(labels.shape[0]):
            target_positions = torch.nonzero(
                labels[sample_index].ne(-100),
                as_tuple=False,
            ).flatten()

            if target_positions.numel() != ACTION_LENGTH:
                raise RuntimeError(
                    "Teacher-forced evaluation found a sample without "
                    "exactly seven supervised positions."
                )

            predictor_positions = target_positions - 1
            target_ids = labels[
                sample_index,
                target_positions,
            ]

            predictor_logits = logits[
                sample_index,
                predictor_positions,
                :,
            ]

            full_predictions = predictor_logits.argmax(dim=-1)

            constrained_logits = predictor_logits.index_select(
                dim=-1,
                index=valid_action_ids,
            )
            constrained_indices = constrained_logits.argmax(dim=-1)
            constrained_predictions = valid_action_ids[
                constrained_indices
            ]

            full_correct = full_predictions.eq(target_ids)
            constrained_correct = constrained_predictions.eq(target_ids)

            full_counts["examples"] += 1
            full_counts["tokens"] += ACTION_LENGTH
            full_counts["correct_by_dimension"] += (
                full_correct.detach().cpu().long()
            )
            full_counts["exact_correct"] += int(
                bool(torch.all(full_correct).item())
            )

            constrained_counts["examples"] += 1
            constrained_counts["tokens"] += ACTION_LENGTH
            constrained_counts["correct_by_dimension"] += (
                constrained_correct.detach().cpu().long()
            )
            constrained_counts["exact_correct"] += int(
                bool(torch.all(constrained_correct).item())
            )

    if supervised_tokens == 0:
        raise RuntimeError("Teacher-forced evaluation had no targets.")

    return {
        "loss": weighted_loss / supervised_tokens,
        "full_vocabulary": finalize_accuracy_metrics(full_counts),
        "action_constrained": finalize_accuracy_metrics(
            constrained_counts
        ),
    }


@torch.inference_mode()
def evaluate_autoregressive(
    model: torch.nn.Module,
    samples: Sequence[dict[str, Any]],
    *,
    collator: CorrectTargetInferenceCollator,
    processor: Any,
    action_tokenizer: OpenVLAActionTokenizer,
    action_token_ids: Sequence[int],
    batch_size: int,
) -> dict[str, Any]:
    model.eval()

    counts = initialize_metric_counts()
    prediction_records: list[dict[str, Any]] = []

    for batch_offset, sample_batch in enumerate(
        sample_batches(samples, batch_size)
    ):
        prompt_batch = collator(sample_batch)

        generated = generate_seven_action_tokens(
            model,
            prompt_batch,
            action_token_ids=action_token_ids,
        )

        predicted_ids = generated.token_ids.detach().cpu()

        target_ids = expected_action_ids(
            sample_batch,
            action_tokenizer=action_tokenizer,
            tokenizer=processor.tokenizer,
        )

        correct = predicted_ids.eq(target_ids)

        counts["examples"] += predicted_ids.shape[0]
        counts["tokens"] += predicted_ids.numel()
        counts["correct_by_dimension"] += (
            correct.sum(dim=0).long()
        )
        counts["exact_correct"] += int(
            correct.all(dim=1).sum().item()
        )

        predicted_tokens = decode_generated_tokens(
            predicted_ids,
            tokenizer=processor.tokenizer,
        )

        target_tokens = [
            processor.tokenizer.convert_ids_to_tokens(row)
            for row in target_ids.tolist()
        ]

        for local_index, sample in enumerate(sample_batch):
            prediction_records.append(
                {
                    "batch": batch_offset,
                    "instruction": str(sample["instruction"]),
                    "task_index": int(sample["task_index"]),
                    "episode_index": int(sample["episode_index"]),
                    "frame_index": int(sample["frame_index"]),
                    "predicted_token_ids": (
                        predicted_ids[local_index].tolist()
                    ),
                    "target_token_ids": (
                        target_ids[local_index].tolist()
                    ),
                    "predicted_tokens": predicted_tokens[local_index],
                    "target_tokens": target_tokens[local_index],
                    "correct_by_dimension": (
                        correct[local_index].tolist()
                    ),
                    "exact_correct": bool(
                        correct[local_index].all().item()
                    ),
                    "selected_probabilities": (
                        generated.probabilities[
                            local_index
                        ].detach().cpu().tolist()
                    ),
                }
            )

    metrics = finalize_accuracy_metrics(counts)
    metrics["predictions"] = prediction_records

    return metrics


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    optimizer: AdamW,
    device: torch.device,
    dtype: torch.dtype,
    max_grad_norm: float,
) -> float:
    model.train()

    total_weighted_loss = 0.0
    total_supervised_tokens = 0

    for batch in loader:
        batch = move_batch_to_device(
            batch,
            device=device,
            dtype=dtype,
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            **batch,
            use_cache=False,
            return_dict=True,
        )

        loss = outputs.loss

        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(
                f"Invalid training loss: {loss}"
            )

        loss.backward()

        clip_grad_norm_(
            [
                parameter
                for parameter in model.parameters()
                if parameter.requires_grad
            ],
            max_norm=max_grad_norm,
        )

        optimizer.step()

        supervised = int(
            batch["labels"].ne(-100).sum().item()
        )

        total_weighted_loss += (
            float(loss.detach().float().item()) * supervised
        )
        total_supervised_tokens += supervised

    if total_supervised_tokens == 0:
        raise RuntimeError("Training epoch had no supervised tokens.")

    return total_weighted_loss / total_supervised_tokens


def print_metrics(
    *,
    epoch: int,
    train_loss: float | None,
    teacher: dict[str, Any],
    autoregressive: dict[str, Any],
) -> None:
    print("=" * 100)
    print(f"epoch: {epoch}")

    if train_loss is not None:
        print(f"train_loss: {train_loss:.6f}")

    print(f"teacher_loss: {teacher['loss']:.6f}")

    full = teacher["full_vocabulary"]
    constrained = teacher["action_constrained"]

    print(
        "teacher_full_vocab: "
        f"token={full['token_accuracy']:.6f} "
        f"exact={full['exact_accuracy']:.6f}"
    )
    print(
        "teacher_constrained: "
        f"token={constrained['token_accuracy']:.6f} "
        f"exact={constrained['exact_accuracy']:.6f}"
    )
    print(
        "autoregressive: "
        f"token={autoregressive['token_accuracy']:.6f} "
        f"exact={autoregressive['exact_accuracy']:.6f}"
    )

    print(
        "teacher_dimension_accuracy:",
        [
            round(value, 6)
            for value in constrained["dimension_accuracy"]
        ],
    )
    print(
        "autoregressive_dimension_accuracy:",
        [
            round(value, 6)
            for value in autoregressive["dimension_accuracy"]
        ],
    )


def save_checkpoint(
    *,
    output_dir: Path,
    name: str,
    model: torch.nn.Module,
    processor: Any,
    action_tokenizer: OpenVLAActionTokenizer,
    history: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    checkpoint_dir = output_dir / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(
        checkpoint_dir / "model",
        save_embedding_layers=False,
    )

    processor.save_pretrained(
        checkpoint_dir / "processor"
    )

    action_tokenizer.save_stats(
        checkpoint_dir / "action_tokenizer_stats.json"
    )

    serializable_args = {
        key: value
        for key, value in vars(args).items()
    }

    (checkpoint_dir / "training_config.json").write_text(
        json.dumps(serializable_args, indent=2) + "\n"
    )

    (checkpoint_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n"
    )


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")

    if args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("Batch sizes must be positive.")

    if args.eval_every <= 0:
        raise ValueError("--eval-every must be positive.")

    set_seed(args.seed)

    device = torch.device("cuda")
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_indices = load_fixed_indices(args.indices_file)

    action_tokenizer = OpenVLAActionTokenizer.from_stats_file(
        args.action_stats
    )

    train_processor, train_action_ids = (
        load_processor_with_action_tokens(
            model_id=args.model_id,
            action_tokenizer=action_tokenizer,
            padding_side="right",
        )
    )

    inference_processor, inference_action_ids = (
        load_processor_with_action_tokens(
            model_id=args.model_id,
            action_tokenizer=action_tokenizer,
            padding_side="left",
        )
    )

    if train_action_ids != inference_action_ids:
        raise RuntimeError(
            "Training and inference processors assigned different "
            "action-token IDs."
        )

    dataset = LiberoGoalDataset(
        dataset_root=args.dataset_root,
        split_manifest=args.manifest,
    )

    for index in fixed_indices:
        if index < 0 or index >= len(dataset):
            raise IndexError(
                f"Fixed dataset index is invalid: {index}"
            )

    fixed_samples = [
        dataset[index]
        for index in fixed_indices
    ]

    train_subset = Subset(
        dataset,
        fixed_indices,
    )

    train_collator = CorrectTargetCollator(
        processor=train_processor,
        action_tokenizer=action_tokenizer,
    )

    inference_collator = CorrectTargetInferenceCollator(
        processor=inference_processor,
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        collate_fn=train_collator,
        generator=loader_generator,
    )

    model = build_trainable_vla_model(
        model_id=args.model_id,
        tokenizer_size=len(train_processor.tokenizer),
        pad_token_id=train_processor.tokenizer.pad_token_id,
        action_token_ids=train_action_ids,
        dtype=dtype,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    model.to(device)

    parameter_groups = collect_trainable_parameter_groups(model)

    optimizer = AdamW(
        [
            {
                "params": parameter_groups["lora"],
                "lr": args.lora_learning_rate,
            },
            {
                "params": parameter_groups[
                    "action_input_embeddings"
                ],
                "lr": args.action_learning_rate,
            },
            {
                "params": parameter_groups["action_lm_head"],
                "lr": args.action_learning_rate,
            },
        ],
        weight_decay=args.weight_decay,
    )

    print("Fixed samples:", len(fixed_samples))
    print("Training batches per epoch:", len(train_loader))
    print("Action-token IDs:", min(train_action_ids), max(train_action_ids))
    print("LoRA learning rate:", args.lora_learning_rate)
    print("Action learning rate:", args.action_learning_rate)

    history: list[dict[str, Any]] = []

    # Evaluate the randomly initialized adaptation before training.
    teacher_metrics = evaluate_teacher_forced(
        model,
        fixed_samples,
        collator=train_collator,
        action_token_ids=train_action_ids,
        batch_size=args.eval_batch_size,
        device=device,
        dtype=dtype,
    )

    autoregressive_metrics = evaluate_autoregressive(
        model,
        fixed_samples,
        collator=inference_collator,
        processor=inference_processor,
        action_tokenizer=action_tokenizer,
        action_token_ids=inference_action_ids,
        batch_size=args.eval_batch_size,
    )

    initial_record = {
        "epoch": 0,
        "train_loss": None,
        "teacher_forced": teacher_metrics,
        "autoregressive": autoregressive_metrics,
    }
    history.append(initial_record)

    print_metrics(
        epoch=0,
        train_loss=None,
        teacher=teacher_metrics,
        autoregressive=autoregressive_metrics,
    )

    best_autoregressive_exact = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            device=device,
            dtype=dtype,
            max_grad_norm=args.max_grad_norm,
        )

        should_evaluate = (
            epoch == 1
            or epoch % args.eval_every == 0
            or epoch == args.epochs
        )

        if not should_evaluate:
            print(
                f"epoch={epoch:03d} "
                f"train_loss={train_loss:.6f}"
            )
            continue

        teacher_metrics = evaluate_teacher_forced(
            model,
            fixed_samples,
            collator=train_collator,
            action_token_ids=train_action_ids,
            batch_size=args.eval_batch_size,
            device=device,
            dtype=dtype,
        )

        autoregressive_metrics = evaluate_autoregressive(
            model,
            fixed_samples,
            collator=inference_collator,
            processor=inference_processor,
            action_tokenizer=action_tokenizer,
            action_token_ids=inference_action_ids,
            batch_size=args.eval_batch_size,
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "teacher_forced": teacher_metrics,
            "autoregressive": autoregressive_metrics,
        }
        history.append(record)

        print_metrics(
            epoch=epoch,
            train_loss=train_loss,
            teacher=teacher_metrics,
            autoregressive=autoregressive_metrics,
        )

        autoregressive_exact = float(
            autoregressive_metrics["exact_accuracy"]
        )

        if autoregressive_exact > best_autoregressive_exact:
            best_autoregressive_exact = autoregressive_exact

            save_checkpoint(
                output_dir=output_dir,
                name="best",
                model=model,
                processor=train_processor,
                action_tokenizer=action_tokenizer,
                history=history,
                args=args,
            )

        teacher_constrained_exact = float(
            teacher_metrics[
                "action_constrained"
            ]["exact_accuracy"]
        )

        if (
            autoregressive_exact == 1.0
            and teacher_constrained_exact == 1.0
        ):
            print("=" * 100)
            print(
                "PASS: all 32 samples were reproduced exactly "
                "with constrained autoregressive generation."
            )
            break

    save_checkpoint(
        output_dir=output_dir,
        name="final",
        model=model,
        processor=train_processor,
        action_tokenizer=action_tokenizer,
        history=history,
        args=args,
    )

    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n"
    )

    print("=" * 100)
    print("Finished 32-sample overfitting experiment.")
    print("Output directory:", output_dir)
    print(
        "Best autoregressive exact accuracy:",
        best_autoregressive_exact,
    )


if __name__ == "__main__":
    main()
