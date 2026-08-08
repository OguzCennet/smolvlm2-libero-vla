from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluate_base_nlu_selection_semantic import (
    load_jsonl,
    write_jsonl,
    evaluate_example,
    build_summary,
)


BASE_MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

REPO_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = REPO_ROOT / "checkpoints/final_vla_epoch04"

PROCESSOR_DIR = CHECKPOINT / "processor"
ADAPTER_DIR = CHECKPOINT / "model"

ROOT = Path(__file__).resolve().parent

BENCHMARK_PATH = (
    ROOT
    / "data"
    / "vla_nlu_vlu_benchmark"
    / "nlu_selection.jsonl"
)

OUTPUT_DIR = REPO_ROOT / "outputs/task3/final_vla"

PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "nlu_selection_semantic_predictions.jsonl"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "nlu_selection_semantic_summary.json"
)

DEVICE = "cuda"
DTYPE = torch.bfloat16


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "FINE-TUNED VLA — SEMANTIC NLU GOAL-STATE SELECTION"
    )
    print("=" * 78)

    examples = load_jsonl(
        BENCHMARK_PATH
    )

    if len(examples) != 50:
        raise RuntimeError(
            f"Expected 50 examples, got {len(examples)}"
        )

    print(f"Examples   : {len(examples)}")
    print(f"Checkpoint : {CHECKPOINT}")
    print()

    # --------------------------------------------------------
    # Saved processor
    # --------------------------------------------------------

    print("Loading saved VLA processor...")

    processor = AutoProcessor.from_pretrained(
        PROCESSOR_DIR
    )

    print(
        "Tokenizer size:",
        len(processor.tokenizer),
    )

    yes_ids = processor.tokenizer.encode(
        "yes",
        add_special_tokens=False,
    )

    no_ids = processor.tokenizer.encode(
        "no",
        add_special_tokens=False,
    )

    print(f"yes IDs: {yes_ids}")
    print(f"no IDs : {no_ids}")

    if len(yes_ids) != 1:
        raise RuntimeError(
            f"'yes' must be one token: {yes_ids}"
        )

    if len(no_ids) != 1:
        raise RuntimeError(
            f"'no' must be one token: {no_ids}"
        )

    yes_id = yes_ids[0]
    no_id = no_ids[0]

    # --------------------------------------------------------
    # Base model
    # --------------------------------------------------------

    print()
    print("Loading base SmolVLM2...")

    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        dtype=DTYPE,
        low_cpu_mem_usage=True,
    )

    target_vocab_size = len(
        processor.tokenizer
    )

    print(
        "Base vocabulary:",
        model.get_input_embeddings().weight.shape[0],
    )

    print(
        "Target vocabulary:",
        target_vocab_size,
    )

    # Required because the VLA added 256 action tokens.
    model.resize_token_embeddings(
        target_vocab_size
    )

    # --------------------------------------------------------
    # Adapter
    # --------------------------------------------------------

    print("Loading epoch-4 final VLA adapter...")

    model = PeftModel.from_pretrained(
        model,
        ADAPTER_DIR,
        is_trainable=False,
    )

    model.to(DEVICE)
    model.eval()

    print("VLA loaded.")
    print()

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    predictions = []

    for index, example in enumerate(
        examples,
        start=1,
    ):

        result = evaluate_example(
            model=model,
            processor=processor,
            example=example,
            yes_id=yes_id,
            no_id=no_id,
        )

        predictions.append(result)

        status = (
            "✓"
            if result["correct"]
            else "✗"
        )

        print(
            f"[{index:02d}/50] "
            f"{example['label']} "
            f"{example['level']} "
            f"gold={result['correct_option']} "
            f"pred={result['predicted_option']} "
            f"margin={result['prediction_margin']:+.4f} "
            f"{status}"
        )

        if not result["correct"]:
            print(
                "         "
                f"error="
                f"{result['selected_diagnostic_category']}"
            )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    write_jsonl(
        PREDICTIONS_PATH,
        predictions,
    )

    summary = build_summary(
        predictions
    )

    # Override base-model metadata inherited from helper.
    summary["model"] = (
        "correct_target_with_st_full_baseline/epoch_04"
    )

    summary["base_model"] = BASE_MODEL
    summary["adapter"] = str(ADAPTER_DIR)

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print("RESULTS")
    print("=" * 78)

    total_correct = sum(
        int(x["correct"])
        for x in predictions
    )

    accuracy = (
        total_correct
        / len(predictions)
    )

    print(
        f"Overall accuracy: "
        f"{accuracy:.4f} "
        f"({total_correct}/"
        f"{len(predictions)})"
    )

    print(
        f"Mean prediction margin: "
        f"{summary['mean_prediction_margin']:.4f}"
    )

    print()
    print("Per level:")

    for level in [
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
    ]:

        values = summary[
            "per_level"
        ][level]

        print(
            f"  {level}: "
            f"{values['accuracy']:.4f} "
            f"({values['num_correct']}/"
            f"{values['num_examples']}) "
            f"margin="
            f"{values['mean_margin']:.4f}"
        )

    print()
    print("Per task:")

    for label, values in (
        summary["per_task"].items()
    ):

        print(
            f"  {label:4s}: "
            f"{values['accuracy']:.4f} "
            f"({values['num_correct']}/"
            f"{values['num_examples']})"
        )

    print()
    print("Predicted-option distribution:")

    print(
        summary[
            "predicted_option_distribution"
        ]
    )

    print()
    print("Error diagnostics:")

    print(
        summary[
            "error_diagnostic_distribution"
        ]
    )

    print()
    print(
        f"Predictions: {PREDICTIONS_PATH}"
    )

    print(
        f"Summary    : {SUMMARY_PATH}"
    )

    print()
    print(
        "FINE-TUNED VLA NLU "
        "EVALUATION PASSED"
    )


if __name__ == "__main__":
    main()
