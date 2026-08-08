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
from torch.utils.data import DataLoader

from correct_target_with_st.proprio_collator import (
    ProprioCorrectTargetCollator,
    ProprioCorrectTargetInferenceCollator,
)
from correct_target.model_setup import (
    build_trainable_vla_model,
    collect_trainable_parameter_groups,
    load_processor_with_action_tokens,
    move_batch_to_device,
)
from correct_target.overfit_32 import (
    evaluate_autoregressive,
    evaluate_teacher_forced,
    save_checkpoint,
)
from utils.action_tokenizer_openvla import OpenVLAActionTokenizer
from utils.libero_openvla_style_data import LiberoGoalDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class LazyDatasetSequence(Sequence):
    """
    Sequence interface over a dataset without materializing all images.
    """

    def __init__(
        self,
        dataset: Any,
        max_samples: int | None = None,
    ) -> None:
        self.dataset = dataset

        if max_samples is None:
            self.length = len(dataset)
        else:
            self.length = min(
                len(dataset),
                int(max_samples),
            )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.length)

            return [
                self.dataset[i]
                for i in range(start, stop, step)
            ]

        if index < 0:
            index += self.length

        if index < 0 or index >= self.length:
            raise IndexError(index)

        return self.dataset[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Corrected full-data SmolVLM2 VLA baseline with current proprioceptive state."
        )
    )

    parser.add_argument(
        "--model-id",
        default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    )

    parser.add_argument(
        "--dataset-root",
        default=str(
            PROJECT_ROOT / "data/libero_goal_image"
        ),
    )

    parser.add_argument(
        "--train-manifest",
        default=str(
            PROJECT_ROOT / "data/splits/train_episodes.json"
        ),
    )

    parser.add_argument(
        "--validation-manifest",
        default=str(
            PROJECT_ROOT / "data/splits/validation_episodes.json"
        ),
    )

    parser.add_argument(
        "--action-stats",
        default=str(
            PROJECT_ROOT / "configs/action_tokenizer_stats.json"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT
            / "outputs/final_vla"
        ),
    )

    parser.add_argument("--epochs", type=int, default=4)

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Per-GPU micro-batch size.",
    )

    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=2,
        help="Number of micro-batches accumulated per optimizer step.",
    )

    parser.add_argument(
        "--teacher-eval-batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--ar-eval-batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--ar-eval-every",
        type=int,
        default=1,
        help=(
            "Run full autoregressive validation every N epochs. "
            "The final epoch is always evaluated autoregressively."
        ),
    )

    parser.add_argument(
        "--lora-learning-rate",
        type=float,
        default=2e-4,
    )

    parser.add_argument(
        "--action-learning-rate",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
    )

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)

    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
    )

    # Diagnostics only. Zero means unrestricted.
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--save-ar-predictions",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compact_ar_metrics(
    metrics: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predictions = metrics.get("predictions", [])

    compact = {
        key: value
        for key, value in metrics.items()
        if key != "predictions"
    }

    return compact, predictions


def append_jsonl(
    path: Path,
    record: dict[str, Any],
) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(record) + "\n"
        )


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    optimizer: AdamW,
    device: torch.device,
    dtype: torch.dtype,
    max_grad_norm: float,
    epoch: int,
    log_every: int,
    max_train_batches: int,
    gradient_accumulation_steps: int,
) -> float:
    model.train()

    if gradient_accumulation_steps <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be positive."
        )

    total_weighted_loss = 0.0
    total_supervised_tokens = 0
    optimizer_steps = 0

    total_batches = len(loader)

    if max_train_batches > 0:
        total_batches = min(
            total_batches,
            max_train_batches,
        )

    optimizer.zero_grad(set_to_none=True)

    for batch_index, batch in enumerate(loader, start=1):
        if batch_index > total_batches:
            break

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

        loss = outputs.loss

        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(
                f"Invalid loss at epoch={epoch}, "
                f"batch={batch_index}: {loss}"
            )

        # Keep the unscaled loss for reporting.
        raw_loss = loss

        # Scale so accumulated gradients equal the mean over
        # gradient_accumulation_steps micro-batches.
        (
            loss / gradient_accumulation_steps
        ).backward()

        supervised = int(
            batch["labels"].ne(-100).sum().item()
        )

        total_weighted_loss += (
            float(raw_loss.detach().float().item())
            * supervised
        )
        total_supervised_tokens += supervised

        accumulation_boundary = (
            batch_index % gradient_accumulation_steps == 0
        )

        final_batch = (
            batch_index == total_batches
        )

        if accumulation_boundary or final_batch:
            clip_grad_norm_(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                max_norm=max_grad_norm,
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            optimizer_steps += 1

        if (
            log_every > 0
            and batch_index % log_every == 0
        ):
            running_loss = (
                total_weighted_loss
                / total_supervised_tokens
            )

            print(
                f"epoch={epoch:02d} "
                f"microbatch={batch_index:05d}/{total_batches:05d} "
                f"optimizer_steps={optimizer_steps:05d} "
                f"loss={running_loss:.6f}",
                flush=True,
            )

    if total_supervised_tokens == 0:
        raise RuntimeError(
            "Training epoch contained no supervised tokens."
        )

    print(
        f"epoch={epoch:02d} completed: "
        f"microbatches={total_batches}, "
        f"optimizer_steps={optimizer_steps}",
        flush=True,
    )

    return (
        total_weighted_loss
        / total_supervised_tokens
    )


def print_epoch_metrics(
    *,
    epoch: int,
    train_loss: float,
    teacher: dict[str, Any],
    autoregressive: dict[str, Any] | None,
) -> None:
    print("=" * 100)
    print(f"epoch: {epoch}")
    print(f"train_loss: {train_loss:.6f}")
    print(f"validation_loss: {teacher['loss']:.6f}")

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
        "teacher_dimension_accuracy:",
        [
            round(value, 6)
            for value in constrained[
                "dimension_accuracy"
            ]
        ],
    )

    if autoregressive is None:
        print("autoregressive: not evaluated this epoch")
    else:
        print(
            "autoregressive: "
            f"token={autoregressive['token_accuracy']:.6f} "
            f"exact={autoregressive['exact_accuracy']:.6f}"
        )

        print(
            "autoregressive_dimension_accuracy:",
            [
                round(value, 6)
                for value in autoregressive[
                    "dimension_accuracy"
                ]
            ],
        )

    print("=" * 100, flush=True)


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")

    if args.ar_eval_every <= 0:
        raise ValueError(
            "--ar-eval-every must be positive."
        )

    set_seed(args.seed)

    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    output_dir = Path(args.output_dir)

    if output_dir.exists():
        has_contents = any(output_dir.iterdir())

        if has_contents and not args.overwrite:
            raise RuntimeError(
                f"Output directory is not empty: {output_dir}\n"
                "Use --overwrite only if this is intentional."
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_file = output_dir / "metrics.jsonl"

    if metrics_file.exists() and args.overwrite:
        metrics_file.unlink()

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    train_dataset = LiberoGoalDataset(
        dataset_root=args.dataset_root,
        split_manifest=args.train_manifest,
    )

    validation_dataset = LiberoGoalDataset(
        dataset_root=args.dataset_root,
        split_manifest=args.validation_manifest,
    )

    validation_limit = (
        None
        if args.max_validation_samples <= 0
        else args.max_validation_samples
    )

    validation_samples = LazyDatasetSequence(
        validation_dataset,
        max_samples=validation_limit,
    )

    print("Policy inputs     : external image + wrist image + proprioception + instruction")
    print("Train frames      :", len(train_dataset))
    print("Validation frames :", len(validation_dataset))
    print(
        "Evaluated val     :",
        len(validation_samples),
    )

    # ------------------------------------------------------------------
    # Action tokenizer
    # ------------------------------------------------------------------

    action_tokenizer = (
        OpenVLAActionTokenizer.from_stats_file(
            args.action_stats
        )
    )

    # Training processor must right-pad.
    train_processor, train_action_ids = (
        load_processor_with_action_tokens(
            model_id=args.model_id,
            action_tokenizer=action_tokenizer,
            padding_side="right",
        )
    )

    # AR processor must left-pad so logits[:, -1, :]
    # always corresponds to the actual end of each prompt.
    inference_processor, inference_action_ids = (
        load_processor_with_action_tokens(
            model_id=args.model_id,
            action_tokenizer=action_tokenizer,
            padding_side="left",
        )
    )

    if train_action_ids != inference_action_ids:
        raise RuntimeError(
            "Training and inference processors assigned "
            "different action-token IDs."
        )

    print(
        "Action-token IDs  :",
        min(train_action_ids),
        max(train_action_ids),
    )

    # ------------------------------------------------------------------
    # Collators
    # ------------------------------------------------------------------

    train_collator = ProprioCorrectTargetCollator(
        processor=train_processor,
        action_tokenizer=action_tokenizer,
    )

    inference_collator = ProprioCorrectTargetInferenceCollator(
        processor=inference_processor,
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        collate_fn=train_collator,
        generator=loader_generator,
        pin_memory=True,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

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

    parameter_groups = (
        collect_trainable_parameter_groups(model)
    )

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
                "params": parameter_groups[
                    "action_lm_head"
                ],
                "lr": args.action_learning_rate,
            },
        ],
        weight_decay=args.weight_decay,
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Training microbatches:", len(train_loader))
    print("Micro-batch size     :", args.batch_size)
    print(
        "Gradient accumulation:",
        args.gradient_accumulation_steps,
    )
    print(
        "Effective batch size  :",
        args.batch_size * args.gradient_accumulation_steps,
    )
    print("Trainable params      :", trainable_parameters)
    print("LoRA LR           :", args.lora_learning_rate)
    print("Action LR         :", args.action_learning_rate)
    print("LoRA dropout      :", args.lora_dropout)
    print("dtype             :", dtype)
    print("device            :", device)
    print("=" * 100)

    history: list[dict[str, Any]] = []

    best_ar_exact = -1.0
    best_ar_epoch: int | None = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            device=device,
            dtype=dtype,
            max_grad_norm=args.max_grad_norm,
            epoch=epoch,
            log_every=args.log_every,
            max_train_batches=args.max_train_batches,
            gradient_accumulation_steps=(
                args.gradient_accumulation_steps
            ),
        )

        # --------------------------------------------------------------
        # Full teacher-forced validation every epoch.
        # --------------------------------------------------------------

        teacher_metrics = evaluate_teacher_forced(
            model,
            validation_samples,
            collator=train_collator,
            action_token_ids=train_action_ids,
            batch_size=args.teacher_eval_batch_size,
            device=device,
            dtype=dtype,
        )

        # --------------------------------------------------------------
        # Full constrained AR validation on selected epochs.
        # Final epoch is always evaluated.
        # --------------------------------------------------------------

        run_ar = (
            epoch % args.ar_eval_every == 0
            or epoch == args.epochs
        )

        ar_metrics: dict[str, Any] | None = None

        if run_ar:
            full_ar_metrics = evaluate_autoregressive(
                model,
                validation_samples,
                collator=inference_collator,
                processor=inference_processor,
                action_tokenizer=action_tokenizer,
                action_token_ids=inference_action_ids,
                batch_size=args.ar_eval_batch_size,
            )

            ar_metrics, predictions = compact_ar_metrics(
                full_ar_metrics
            )

            if args.save_ar_predictions:
                prediction_path = (
                    output_dir
                    / f"ar_predictions_epoch_{epoch:02d}.json"
                )

                prediction_path.write_text(
                    json.dumps(
                        predictions,
                        indent=2,
                    )
                    + "\n"
                )

            ar_exact = float(
                ar_metrics["exact_accuracy"]
            )

            if ar_exact > best_ar_exact:
                best_ar_exact = ar_exact
                best_ar_epoch = epoch

                (
                    output_dir / "best_ar_epoch.txt"
                ).write_text(
                    f"{epoch}\n"
                )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "teacher_forced": teacher_metrics,
            "autoregressive": ar_metrics,
        }

        history.append(record)

        append_jsonl(
            metrics_file,
            record,
        )

        print_epoch_metrics(
            epoch=epoch,
            train_loss=train_loss,
            teacher=teacher_metrics,
            autoregressive=ar_metrics,
        )

        # --------------------------------------------------------------
        # Checkpoint every epoch.
        # --------------------------------------------------------------

        save_checkpoint(
            output_dir=output_dir,
            name=f"epoch_{epoch:02d}",
            model=model,
            processor=train_processor,
            action_tokenizer=action_tokenizer,
            history=history,
            args=args,
        )

        # Validation switches model to eval mode.
        model.train()

    # ------------------------------------------------------------------
    # Final metadata
    # ------------------------------------------------------------------

    summary = {
        "epochs": args.epochs,
        "train_frames": len(train_dataset),
        "validation_frames": len(validation_dataset),
        "evaluated_validation_frames": len(validation_samples),
        "best_ar_epoch": best_ar_epoch,
        "best_ar_exact_accuracy": (
            None
            if best_ar_epoch is None
            else best_ar_exact
        ),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("=" * 100)
    print("Training finished.")
    print("Output:", output_dir)
    print("Best AR epoch:", best_ar_epoch)
    print("Best AR exact:", best_ar_exact)
    print("=" * 100)


if __name__ == "__main__":
    main()
