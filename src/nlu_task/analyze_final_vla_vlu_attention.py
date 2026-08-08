from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluate_base_vlu_selection_semantic import build_prompt


# ============================================================
# Configuration
# ============================================================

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
    / "vlu_selection.jsonl"
)

BASE_PRED_PATH = REPO_ROOT / "results/task3/base_vlu_predictions.jsonl"

VLA_PRED_PATH = REPO_ROOT / "results/task3/vlu_predictions.jsonl"

OUTPUT_DIR = REPO_ROOT / "outputs/task3/attention_vlu"

DEVICE = "cuda"
DTYPE = torch.bfloat16

LEVELS = ["L1", "L2", "L3", "L4", "L5"]


# ============================================================
# IO
# ============================================================

def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Lookup helpers
# ============================================================

def example_key(x: dict) -> tuple[str, str]:
    return (
        x["label"],
        x["level"],
    )


def index_by_example(
    rows: list[dict],
) -> dict[tuple[str, str], dict]:

    return {
        example_key(x): x
        for x in rows
    }


def candidate_by_option(
    example: dict,
    option: str,
) -> dict:

    for candidate in example["candidates"]:
        if candidate["option"] == option:
            return candidate

    raise RuntimeError(
        f"Option {option} missing from "
        f"{example['label']}-{example['level']}"
    )


# ============================================================
# Frozen-behavior tie detection
# ============================================================

def frozen_top_tie(
    prediction: dict,
) -> bool:

    scores = [
        float(x["yes_minus_no"])
        for x in prediction["candidate_scores"]
    ]

    top = max(scores)

    count = sum(
        score == top
        for score in scores
    )

    return count > 1


def frozen_top_gap(
    prediction: dict,
) -> float:

    scores = sorted(
        [
            float(x["yes_minus_no"])
            for x in prediction["candidate_scores"]
        ],
        reverse=True,
    )

    return (
        scores[0]
        - scores[1]
    )


# ============================================================
# Instruction token localization
# ============================================================

def instruction_token_ids(
    tokenizer,
    prompt: str,
    instruction: str,
) -> list[int]:

    encoded = tokenizer(
        prompt,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    ids = encoded["input_ids"]
    offsets = encoded[
        "offset_mapping"
    ]

    char_start = prompt.find(
        instruction
    )

    if char_start < 0:
        raise RuntimeError(
            f"Instruction missing from prompt: "
            f"{instruction!r}"
        )

    char_end = (
        char_start
        + len(instruction)
    )

    positions = []

    for idx, (
        token_start,
        token_end,
    ) in enumerate(offsets):

        if token_start == token_end:
            continue

        if (
            token_start < char_end
            and token_end > char_start
        ):
            positions.append(idx)

    if not positions:
        raise RuntimeError(
            "Instruction mapped to no tokens."
        )

    return [
        ids[i]
        for i in positions
    ]


def find_subsequence(
    sequence: list[int],
    subsequence: list[int],
    start_at: int = 0,
) -> list[int]:

    n = len(subsequence)

    for i in range(
        start_at,
        len(sequence) - n + 1,
    ):
        if (
            sequence[i:i+n]
            == subsequence
        ):
            return list(
                range(i, i+n)
            )

    return []


# ============================================================
# Models
# ============================================================

def load_base():

    model = (
        AutoModelForImageTextToText
        .from_pretrained(
            BASE_MODEL,
            dtype=DTYPE,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


def load_vla(processor):

    model = (
        AutoModelForImageTextToText
        .from_pretrained(
            BASE_MODEL,
            dtype=DTYPE,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )
    )

    model.resize_token_embeddings(
        len(processor.tokenizer),
        mean_resizing=False,
    )

    model = PeftModel.from_pretrained(
        model,
        ADAPTER_DIR,
        is_trainable=False,
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# Attention utilities
# ============================================================

def mass(
    vector: torch.Tensor,
    positions: list[int],
) -> float:

    if not positions:
        return 0.0

    return float(
        vector[positions]
        .sum()
        .item()
    )


def density(
    attention_mass: float,
    positions: list[int],
) -> float:

    if not positions:
        return 0.0

    return (
        attention_mass
        / len(positions)
    )


def share(
    a: float,
    b: float,
) -> float:

    denominator = (
        a + b
    )

    if denominator <= 0:
        return 0.0

    return (
        a / denominator
    )


def layer_groups(
    n_layers: int,
) -> dict[str, range]:

    a = n_layers // 3
    b = 2 * n_layers // 3

    return {
        "early": range(0, a),
        "middle": range(a, b),
        "late": range(b, n_layers),
    }


# ============================================================
# One image attention pass
# ============================================================

@torch.inference_mode()
def analyze_image(
    model,
    processor,
    instruction: str,
    image_path: Path,
) -> dict:

    image = (
        Image.open(image_path)
        .convert("RGB")
    )

    prompt = build_prompt(
        processor,
        instruction,
    )

    inputs = processor(
        text=[prompt],
        images=[[image]],
        return_tensors="pt",
        padding=False,
    )

    ids = (
        inputs["input_ids"][0]
        .tolist()
    )

    # --------------------------------------------------------
    # Image-token positions
    # --------------------------------------------------------

    image_token_id = int(
        processor.image_token_id
    )

    image_positions = [
        idx
        for idx, token_id
        in enumerate(ids)
        if token_id == image_token_id
    ]

    if not image_positions:
        raise RuntimeError(
            "No visual tokens found."
        )

    # --------------------------------------------------------
    # Instruction-token positions
    # --------------------------------------------------------

    instruction_ids = (
        instruction_token_ids(
            tokenizer=processor.tokenizer,
            prompt=prompt,
            instruction=instruction,
        )
    )

    instruction_positions = (
        find_subsequence(
            sequence=ids,
            subsequence=instruction_ids,
            start_at=max(image_positions) + 1,
        )
    )

    if not instruction_positions:
        instruction_positions = (
            find_subsequence(
                sequence=ids,
                subsequence=instruction_ids,
                start_at=0,
            )
        )

    if not instruction_positions:
        raise RuntimeError(
            "Could not locate instruction "
            "inside multimodal sequence."
        )

    model_inputs = {
        key: (
            value.to(DEVICE)
            if torch.is_tensor(value)
            else value
        )
        for key, value
        in inputs.items()
    }

    outputs = model(
        **model_inputs,
        output_attentions=True,
        use_cache=False,
        return_dict=True,
    )

    if outputs.attentions is None:
        raise RuntimeError(
            "Attention tensors missing."
        )

    # --------------------------------------------------------
    # Eager score is recorded ONLY as a diagnostic.
    # It is never used to define the frozen prediction.
    # --------------------------------------------------------

    tokenizer = (
        processor.tokenizer
    )

    yes_id = tokenizer.encode(
        "yes",
        add_special_tokens=False,
    )[0]

    no_id = tokenizer.encode(
        "no",
        add_special_tokens=False,
    )[0]

    logits = (
        outputs.logits[
            0,
            -1,
        ]
        .float()
    )

    eager_score = float(
        (
            logits[yes_id]
            - logits[no_id]
        ).item()
    )

    # --------------------------------------------------------
    # Layer attention
    # --------------------------------------------------------

    layer_rows = []

    for layer_idx, layer_attn in enumerate(
        outputs.attentions
    ):

        decision_attention = (
            layer_attn[
                0,
                :,
                -1,
                :
            ]
            .float()
            .mean(dim=0)
        )

        text_mass = mass(
            decision_attention,
            instruction_positions,
        )

        image_mass = mass(
            decision_attention,
            image_positions,
        )

        text_density = density(
            text_mass,
            instruction_positions,
        )

        image_density = density(
            image_mass,
            image_positions,
        )

        layer_rows.append(
            {
                "layer": layer_idx,

                "text_mass":
                    text_mass,

                "image_mass":
                    image_mass,

                # Primary raw modality balance
                "text_mass_share":
                    share(
                        text_mass,
                        image_mass,
                    ),

                "image_mass_share":
                    share(
                        image_mass,
                        text_mass,
                    ),

                # Secondary length-normalized measures
                "text_density":
                    text_density,

                "image_density":
                    image_density,

                "text_density_share":
                    share(
                        text_density,
                        image_density,
                    ),

                "image_density_share":
                    share(
                        image_density,
                        text_density,
                    ),
            }
        )

    # --------------------------------------------------------
    # Early / middle / late
    # --------------------------------------------------------

    groups = {}

    for group_name, indices in (
        layer_groups(
            len(layer_rows)
        ).items()
    ):

        rows = [
            layer_rows[i]
            for i in indices
        ]

        groups[group_name] = {}

        for metric in (
            "text_mass",
            "image_mass",
            "text_mass_share",
            "image_mass_share",
            "text_density",
            "image_density",
            "text_density_share",
            "image_density_share",
        ):

            groups[
                group_name
            ][metric] = mean(
                row[metric]
                for row in rows
            )

    return {
        "eager_score":
            eager_score,

        "instruction_token_count":
            len(instruction_positions),

        "image_token_count":
            len(image_positions),

        "sequence_length":
            len(ids),

        "layers":
            layer_rows,

        "groups":
            groups,
    }


# ============================================================
# Flatten summary
# ============================================================

def flatten_groups(
    groups: dict,
    prefix: str,
) -> dict:

    result = {}

    for group in (
        "early",
        "middle",
        "late",
    ):

        for metric, value in (
            groups[group].items()
        ):

            result[
                f"{prefix}_{group}_{metric}"
            ] = value

    return result


# ============================================================
# Full model analysis
# ============================================================

def evaluate_model(
    model_name: str,
    model,
    processor,
    benchmark_index: dict,
    frozen_predictions: list[dict],
):

    summary_rows = []
    layer_rows = []

    print()
    print("=" * 100)
    print(
        f"{model_name.upper()} VLU ATTENTION"
    )
    print("=" * 100)

    for idx, pred in enumerate(
        frozen_predictions,
        start=1,
    ):

        key = example_key(
            pred
        )

        example = benchmark_index[
            key
        ]

        gold_option = example[
            "correct_option"
        ]

        selected_option = pred[
            "predicted_option"
        ]

        tie = (
            frozen_top_tie(pred)
            if model_name == "base"
            else False
        )

        frozen_gap = (
            frozen_top_gap(pred)
        )

        print(
            f"[{model_name}] "
            f"{idx:02d}/{len(frozen_predictions):02d} "
            f"{example['label']}-{example['level']} "
            f"gold={gold_option} "
            f"frozen_pred={selected_option} "
            f"correct={pred['correct']} "
            f"tie={tie}",
            flush=True,
        )

        gold_candidate = (
            candidate_by_option(
                example,
                gold_option,
            )
        )

        selected_candidate = (
            candidate_by_option(
                example,
                selected_option,
            )
        )

        # ----------------------------------------------------
        # Gold attention
        # ----------------------------------------------------

        gold_analysis = analyze_image(
            model=model,
            processor=processor,
            instruction=example[
                "instruction"
            ],
            image_path=(
                ROOT
                / gold_candidate["image"]
            ),
        )

        # ----------------------------------------------------
        # Selected attention
        #
        # Reuse if frozen model selected gold.
        # ----------------------------------------------------

        if (
            selected_option
            == gold_option
        ):
            selected_analysis = (
                gold_analysis
            )

        else:
            selected_analysis = (
                analyze_image(
                    model=model,
                    processor=processor,
                    instruction=example[
                        "instruction"
                    ],
                    image_path=(
                        ROOT
                        / selected_candidate[
                            "image"
                        ]
                    ),
                )
            )

        row = {
            "model":
                model_name,

            "label":
                example["label"],

            "level":
                example["level"],

            "instruction":
                example["instruction"],

            "gold_option":
                gold_option,

            "frozen_predicted_option":
                selected_option,

            "frozen_correct":
                int(
                    pred["correct"]
                ),

            "frozen_top_tie":
                int(tie),

            "frozen_top_gap":
                frozen_gap,

            "selected_category":
                selected_candidate[
                    "diagnostic_category"
                ],

            "gold_image":
                gold_candidate[
                    "image"
                ],

            "selected_image":
                selected_candidate[
                    "image"
                ],

            "instruction_token_count":
                gold_analysis[
                    "instruction_token_count"
                ],

            "image_token_count":
                gold_analysis[
                    "image_token_count"
                ],

            "gold_eager_score":
                gold_analysis[
                    "eager_score"
                ],

            "selected_eager_score":
                selected_analysis[
                    "eager_score"
                ],
        }

        row.update(
            flatten_groups(
                gold_analysis[
                    "groups"
                ],
                prefix="gold",
            )
        )

        row.update(
            flatten_groups(
                selected_analysis[
                    "groups"
                ],
                prefix="selected",
            )
        )

        summary_rows.append(
            row
        )

        # ----------------------------------------------------
        # Layer rows
        # ----------------------------------------------------

        for source_name, analysis in (
            ("gold", gold_analysis),
            (
                "selected",
                selected_analysis,
            ),
        ):

            for layer_info in analysis[
                "layers"
            ]:

                layer_rows.append(
                    {
                        "model":
                            model_name,

                        "label":
                            example[
                                "label"
                            ],

                        "level":
                            example[
                                "level"
                            ],

                        "instruction":
                            example[
                                "instruction"
                            ],

                        "source":
                            source_name,

                        "option":
                            (
                                gold_option
                                if source_name
                                == "gold"
                                else selected_option
                            ),

                        "frozen_correct":
                            int(
                                pred["correct"]
                            ),

                        "frozen_top_tie":
                            int(tie),

                        "selected_category":
                            selected_candidate[
                                "diagnostic_category"
                            ],

                        **layer_info,
                    }
                )

    return (
        summary_rows,
        layer_rows,
    )


# ============================================================
# Base ↔ VLA paired transitions
# ============================================================

def build_paired(
    summaries: list[dict],
) -> list[dict]:

    index = {
        (
            x["model"],
            x["label"],
            x["level"],
        ): x
        for x in summaries
    }

    keys = sorted(
        {
            (
                x["label"],
                x["level"],
            )
            for x in summaries
        },
        key=lambda x: (
            int(x[0][1:]),
            int(x[1][1:]),
        ),
    )

    rows = []

    for label, level in keys:

        base = index[
            (
                "base",
                label,
                level,
            )
        ]

        vla = index[
            (
                "vla",
                label,
                level,
            )
        ]

        if base[
            "frozen_top_tie"
        ]:

            transition = (
                "BaseTie_to_VLA"
            )

        elif (
            base["frozen_correct"]
            and vla["frozen_correct"]
        ):
            transition = (
                "BaseCorrect_VLACorrect"
            )

        elif (
            base["frozen_correct"]
            and not vla[
                "frozen_correct"
            ]
        ):
            transition = (
                "BaseCorrect_VLAWrong"
            )

        elif (
            not base[
                "frozen_correct"
            ]
            and vla[
                "frozen_correct"
            ]
        ):
            transition = (
                "BaseWrong_VLACorrect"
            )

        else:
            transition = (
                "BaseWrong_VLAWrong"
            )

        row = {
            "label":
                label,

            "level":
                level,

            "transition":
                transition,

            "base_correct":
                base[
                    "frozen_correct"
                ],

            "vla_correct":
                vla[
                    "frozen_correct"
                ],

            "base_tie":
                base[
                    "frozen_top_tie"
                ],

            "base_selected_category":
                base[
                    "selected_category"
                ],

            "vla_selected_category":
                vla[
                    "selected_category"
                ],
        }

        # ----------------------------------------------------
        # Compare gold-image modality attention
        # ----------------------------------------------------

        for group in (
            "early",
            "middle",
            "late",
        ):

            for metric in (
                "text_mass",
                "image_mass",
                "text_mass_share",
                "text_density",
                "image_density",
                "text_density_share",
            ):

                b_key = (
                    f"gold_{group}_{metric}"
                )

                v_key = (
                    f"gold_{group}_{metric}"
                )

                row[
                    f"base_{group}_{metric}"
                ] = base[b_key]

                row[
                    f"vla_{group}_{metric}"
                ] = vla[v_key]

                row[
                    f"delta_{group}_{metric}"
                ] = (
                    vla[v_key]
                    - base[b_key]
                )

        rows.append(
            row
        )

    return rows


# ============================================================
# Printed summaries
# ============================================================

def print_level_summary(
    summaries: list[dict],
):

    print()
    print("=" * 120)
    print(
        "GOLD-IMAGE MODALITY ATTENTION "
        "BY LINGUISTIC COMPLEXITY"
    )
    print("=" * 120)

    print(
        "Model Level N  "
        "Text(E/M/L)              "
        "Image(E/M/L)             "
        "TextShare(E/M/L)"
    )

    print("-" * 120)

    for model_name in (
        "base",
        "vla",
    ):

        for level in LEVELS:

            rows = [
                x
                for x in summaries
                if (
                    x["model"]
                    == model_name
                    and x["level"]
                    == level
                )
            ]

            if not rows:
                continue

            def avg(key):
                return mean(
                    x[key]
                    for x in rows
                )

            print(
                f"{model_name:5s} "
                f"{level:5s} "
                f"{len(rows):2d}  "
                f"{avg('gold_early_text_mass'):.4f}/"
                f"{avg('gold_middle_text_mass'):.4f}/"
                f"{avg('gold_late_text_mass'):.4f}   "
                f"{avg('gold_early_image_mass'):.4f}/"
                f"{avg('gold_middle_image_mass'):.4f}/"
                f"{avg('gold_late_image_mass'):.4f}   "
                f"{avg('gold_early_text_mass_share'):.3f}/"
                f"{avg('gold_middle_text_mass_share'):.3f}/"
                f"{avg('gold_late_text_mass_share'):.3f}"
            )


def print_transition_summary(
    paired: list[dict],
):

    print()
    print("=" * 120)
    print(
        "BASE → VLA MODALITY-ATTENTION CHANGE"
    )
    print("=" * 120)

    transitions = [
        "BaseCorrect_VLACorrect",
        "BaseCorrect_VLAWrong",
        "BaseWrong_VLACorrect",
        "BaseWrong_VLAWrong",
        "BaseTie_to_VLA",
    ]

    print(
        "Transition                  N   "
        "ΔLateText   ΔLateImage   "
        "ΔLateTextShare"
    )

    print("-" * 100)

    for transition in transitions:

        rows = [
            x
            for x in paired
            if x["transition"]
            == transition
        ]

        if not rows:
            continue

        print(
            f"{transition:27s} "
            f"{len(rows):2d}  "
            f"{mean(x['delta_late_text_mass'] for x in rows):+10.5f} "
            f"{mean(x['delta_late_image_mass'] for x in rows):+11.5f} "
            f"{mean(x['delta_late_text_mass_share'] for x in rows):+14.5f}"
        )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--model",
        choices=[
            "base",
            "vla",
            "both",
        ],
        default="both",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    benchmark = load_jsonl(
        BENCHMARK_PATH
    )

    base_predictions = load_jsonl(
        BASE_PRED_PATH
    )

    vla_predictions = load_jsonl(
        VLA_PRED_PATH
    )

    benchmark.sort(
        key=lambda x: (
            int(x["label"][1:]),
            int(x["level"][1:]),
        )
    )

    base_predictions.sort(
        key=lambda x: (
            int(x["label"][1:]),
            int(x["level"][1:]),
        )
    )

    vla_predictions.sort(
        key=lambda x: (
            int(x["label"][1:]),
            int(x["level"][1:]),
        )
    )

    if (
        args.max_examples
        is not None
    ):
        n = args.max_examples

        benchmark = benchmark[:n]
        base_predictions = (
            base_predictions[:n]
        )
        vla_predictions = (
            vla_predictions[:n]
        )

    benchmark_index = (
        index_by_example(
            benchmark
        )
    )

    print(
        "Examples:",
        len(benchmark),
    )

    processor = (
        AutoProcessor
        .from_pretrained(
            PROCESSOR_DIR
        )
    )

    print(
        "image_token_id:",
        processor.image_token_id,
    )

    all_summaries = []
    all_layers = []

    models = (
        ["base", "vla"]
        if args.model == "both"
        else [args.model]
    )

    for model_name in models:

        print()
        print(
            "Loading",
            model_name.upper(),
        )

        if model_name == "base":
            model = load_base()
            predictions = (
                base_predictions
            )
        else:
            model = load_vla(
                processor
            )
            predictions = (
                vla_predictions
            )

        summary_rows, layer_rows = (
            evaluate_model(
                model_name=model_name,
                model=model,
                processor=processor,
                benchmark_index=
                    benchmark_index,
                frozen_predictions=
                    predictions,
            )
        )

        all_summaries.extend(
            summary_rows
        )

        all_layers.extend(
            layer_rows
        )

        save_csv(
            OUTPUT_DIR
            / f"{model_name}_summary.csv",
            summary_rows,
        )

        save_csv(
            OUTPUT_DIR
            / f"{model_name}_layers.csv",
            layer_rows,
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    save_csv(
        OUTPUT_DIR
        / "all_summary.csv",
        all_summaries,
    )

    save_csv(
        OUTPUT_DIR
        / "all_layers.csv",
        all_layers,
    )

    print_level_summary(
        all_summaries
    )

    if args.model == "both":

        paired = build_paired(
            all_summaries
        )

        save_csv(
            OUTPUT_DIR
            / "base_vla_paired.csv",
            paired,
        )

        print_transition_summary(
            paired
        )

    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)

    print(
        "Output:",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
