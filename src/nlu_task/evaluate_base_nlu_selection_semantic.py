from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

ROOT = Path(__file__).resolve().parent

BENCHMARK_PATH = (
    ROOT
    / "data"
    / "vla_nlu_vlu_benchmark"
    / "nlu_selection.jsonl"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "base_smolvlm2"
)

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


def load_jsonl(path: Path) -> list[dict]:
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def build_prompt(
    processor,
    instruction: str,
    candidate: str,
) -> str:

    text = (
        "Read the robot instruction and the candidate final state.\n\n"
        f"Instruction: {instruction}\n\n"
        f"Candidate final state: {candidate}\n\n"
        "Does the candidate correctly describe the intended final state "
        "after the instruction has been successfully completed?\n"
        "Answer only yes or no."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": text,
                }
            ],
        }
    ]

    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.inference_mode()
def score_candidate(
    model,
    processor,
    instruction: str,
    candidate: str,
    yes_id: int,
    no_id: int,
) -> dict:

    prompt = build_prompt(
        processor,
        instruction,
        candidate,
    )

    inputs = processor(
        text=[prompt],
        return_tensors="pt",
        padding=False,
    )

    inputs = {
        key: (
            value.to(DEVICE)
            if torch.is_tensor(value)
            else value
        )
        for key, value in inputs.items()
    }

    outputs = model(
        **inputs,
        use_cache=False,
    )

    # Last prompt position predicts the first answer token.
    logits = outputs.logits[0, -1].float()

    yes_logit = float(logits[yes_id].item())
    no_logit = float(logits[no_id].item())

    # For two tokens at the same position:
    #
    # log P(yes) - log P(no)
    #
    # is exactly equal to:
    #
    # logit(yes) - logit(no)
    score = yes_logit - no_logit

    return {
        "yes_logit": yes_logit,
        "no_logit": no_logit,
        "yes_minus_no": score,
    }


@torch.inference_mode()
def evaluate_example(
    model,
    processor,
    example: dict,
    yes_id: int,
    no_id: int,
) -> dict:

    scored_candidates = []

    for candidate in example["candidates"]:

        scores = score_candidate(
            model=model,
            processor=processor,
            instruction=example["instruction"],
            candidate=candidate["text"],
            yes_id=yes_id,
            no_id=no_id,
        )

        scored_candidates.append(
            {
                "option": candidate["option"],
                "text": candidate["text"],
                "correct": candidate["correct"],
                "diagnostic_category": candidate[
                    "diagnostic_category"
                ],
                "selection_meaning": candidate[
                    "selection_meaning"
                ],
                **scores,
            }
        )

    ranked = sorted(
        scored_candidates,
        key=lambda x: x["yes_minus_no"],
        reverse=True,
    )

    predicted = ranked[0]
    runner_up = ranked[1]

    margin = (
        predicted["yes_minus_no"]
        - runner_up["yes_minus_no"]
    )

    correct_option = example["correct_option"]

    return {
        "example_id": example["example_id"],
        "task_id": example["task_id"],
        "label": example["label"],
        "level": example["level"],
        "goal": example["goal"],
        "instruction": example["instruction"],
        "main_nlu_demand": example["main_nlu_demand"],

        "correct_option": correct_option,
        "predicted_option": predicted["option"],
        "correct": predicted["option"] == correct_option,

        "prediction_margin": margin,

        "selected_text": predicted["text"],
        "selected_diagnostic_category": predicted[
            "diagnostic_category"
        ],
        "selected_meaning": predicted[
            "selection_meaning"
        ],

        "candidate_scores": scored_candidates,
        "ranking": [
            {
                "option": x["option"],
                "text": x["text"],
                "score": x["yes_minus_no"],
            }
            for x in ranked
        ],
    }


def accuracy(records: list[dict]) -> float:
    if not records:
        return 0.0

    return (
        sum(int(x["correct"]) for x in records)
        / len(records)
    )


def mean(values: list[float]) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def build_summary(predictions: list[dict]) -> dict:

    summary = {
        "model": MODEL_ID,
        "track": "nlu_goal_state_selection_semantic_yes_no",
        "num_examples": len(predictions),
        "chance_accuracy": 0.20,
        "overall_accuracy": accuracy(predictions),
        "mean_prediction_margin": mean(
            [
                x["prediction_margin"]
                for x in predictions
            ]
        ),
    }

    # --------------------------------------------------------
    # Per level
    # --------------------------------------------------------

    by_level = defaultdict(list)

    for record in predictions:
        by_level[record["level"]].append(record)

    summary["per_level"] = {}

    for level in ["L1", "L2", "L3", "L4", "L5"]:

        items = by_level[level]

        summary["per_level"][level] = {
            "num_examples": len(items),
            "num_correct": sum(
                int(x["correct"])
                for x in items
            ),
            "accuracy": accuracy(items),
            "mean_margin": mean(
                [
                    x["prediction_margin"]
                    for x in items
                ]
            ),
        }

    # --------------------------------------------------------
    # Per task
    # --------------------------------------------------------

    by_task = defaultdict(list)

    for record in predictions:
        by_task[record["label"]].append(record)

    summary["per_task"] = {}

    for label in sorted(
        by_task,
        key=lambda x: int(x[1:]),
    ):

        items = by_task[label]

        summary["per_task"][label] = {
            "num_examples": len(items),
            "num_correct": sum(
                int(x["correct"])
                for x in items
            ),
            "accuracy": accuracy(items),
            "mean_margin": mean(
                [
                    x["prediction_margin"]
                    for x in items
                ]
            ),
        }

    # --------------------------------------------------------
    # Option distribution
    # --------------------------------------------------------

    summary["predicted_option_distribution"] = dict(
        Counter(
            x["predicted_option"]
            for x in predictions
        )
    )

    # --------------------------------------------------------
    # Error diagnostics
    # --------------------------------------------------------

    errors = [
        x
        for x in predictions
        if not x["correct"]
    ]

    summary["num_errors"] = len(errors)

    summary["error_diagnostic_distribution"] = dict(
        Counter(
            x["selected_diagnostic_category"]
            for x in errors
        )
    )

    return summary


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("BASE SMOLVLM2 — SEMANTIC NLU GOAL-STATE SELECTION")
    print("=" * 78)

    examples = load_jsonl(BENCHMARK_PATH)

    if len(examples) != 50:
        raise RuntimeError(
            f"Expected 50 examples, got {len(examples)}"
        )

    print(f"Examples: {len(examples)}")
    print()

    print("Loading processor...")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID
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
            f"'yes' must be one token, got {yes_ids}"
        )

    if len(no_ids) != 1:
        raise RuntimeError(
            f"'no' must be one token, got {no_ids}"
        )

    yes_id = yes_ids[0]
    no_id = no_ids[0]

    print()
    print("Loading pristine SmolVLM2...")

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded.")
    print()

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

        status = "✓" if result["correct"] else "✗"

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

    write_jsonl(
        PREDICTIONS_PATH,
        predictions,
    )

    summary = build_summary(predictions)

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

    print()
    print("=" * 78)
    print("RESULTS")
    print("=" * 78)

    total_correct = sum(
        int(x["correct"])
        for x in predictions
    )

    print(
        f"Overall accuracy: "
        f"{summary['overall_accuracy']:.4f} "
        f"({total_correct}/{len(predictions)})"
    )

    print(
        f"Mean prediction margin: "
        f"{summary['mean_prediction_margin']:.4f}"
    )

    print()
    print("Per level:")

    for level in ["L1", "L2", "L3", "L4", "L5"]:

        values = summary["per_level"][level]

        print(
            f"  {level}: "
            f"{values['accuracy']:.4f} "
            f"({values['num_correct']}/"
            f"{values['num_examples']}) "
            f"margin={values['mean_margin']:.4f}"
        )

    print()
    print("Per task:")

    for label, values in summary["per_task"].items():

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
    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Summary    : {SUMMARY_PATH}")

    print()
    print("SEMANTIC NLU EVALUATION PASSED")


if __name__ == "__main__":
    main()
