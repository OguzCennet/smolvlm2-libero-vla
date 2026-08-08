from __future__ import annotations

import argparse
import csv
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluate_base_nlu_selection_semantic import build_prompt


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
    / "nlu_selection.jsonl"
)

OUTPUT_DIR = REPO_ROOT / "outputs/task3/attention_nlu"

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


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# Candidate metadata
# ============================================================

def get_candidate_type(candidate: dict) -> str:
    if "diagnostic_category" in candidate:
        return str(candidate["diagnostic_category"])

    if candidate.get("correct", False):
        return "Correct Goal"

    return "unknown"


# ============================================================
# Character-offset based span detection
# ============================================================

def token_positions_for_text(
    prompt: str,
    text: str,
    offsets: list[list[int]],
    start_at: int = 0,
) -> tuple[list[int], int, int]:

    char_start = prompt.find(
        text,
        start_at,
    )

    if char_start < 0:
        raise RuntimeError(
            f"Could not find text in prompt: {text!r}"
        )

    char_end = (
        char_start
        + len(text)
    )

    positions = []

    for token_idx, (
        token_start,
        token_end,
    ) in enumerate(offsets):

        # Special tokens normally map to (0, 0).
        if token_start == token_end:
            continue

        if (
            token_start < char_end
            and token_end > char_start
        ):
            positions.append(
                token_idx
            )

    if not positions:
        raise RuntimeError(
            f"Text found but no token positions: {text!r}"
        )

    return (
        positions,
        char_start,
        char_end,
    )


# ============================================================
# Model loading
# ============================================================

def load_base(processor):

    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        dtype=DTYPE,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )

    model.resize_token_embeddings(
        len(processor.tokenizer),
        mean_resizing=False,
    )

    model.to(DEVICE)
    model.eval()

    return model


def load_vla(processor):

    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        dtype=DTYPE,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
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
# Attention helpers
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


def top_tokens(
    vector: torch.Tensor,
    positions: list[int],
    tokens: list[str],
    k: int = 5,
) -> str:

    values = []

    for pos in positions:
        values.append(
            (
                float(
                    vector[pos].item()
                ),
                pos,
                tokens[pos],
            )
        )

    values.sort(
        reverse=True,
        key=lambda x: x[0],
    )

    pieces = []

    for value, pos, token in values[:k]:
        pieces.append(
            f"{token}@{pos}:{value:.6f}"
        )

    return " | ".join(pieces)


def group_bounds(num_layers: int):

    a = num_layers // 3
    b = 2 * num_layers // 3

    return {
        "early": range(0, a),
        "middle": range(a, b),
        "late": range(b, num_layers),
    }


# ============================================================
# Single candidate analysis
# ============================================================

@torch.inference_mode()
def analyze_candidate(
    model,
    processor,
    instruction: str,
    candidate_text: str,
):

    tokenizer = processor.tokenizer

    # --------------------------------------------------------
    # Exact same prompt as semantic NLU evaluation
    # --------------------------------------------------------

    prompt = build_prompt(
        processor,
        instruction,
        candidate_text,
    )

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        return_offsets_mapping=True,
    )

    offsets = encoded.pop(
        "offset_mapping"
    )[0].tolist()

    input_ids = encoded[
        "input_ids"
    ].to(DEVICE)

    attention_mask = encoded[
        "attention_mask"
    ].to(DEVICE)

    ids = input_ids[
        0
    ].tolist()

    tokens = (
        tokenizer
        .convert_ids_to_tokens(ids)
    )

    # --------------------------------------------------------
    # Locate instruction and candidate
    # --------------------------------------------------------

    (
        instruction_positions,
        instruction_start,
        instruction_end,
    ) = token_positions_for_text(
        prompt=prompt,
        text=instruction,
        offsets=offsets,
        start_at=0,
    )

    (
        candidate_positions,
        candidate_start,
        candidate_end,
    ) = token_positions_for_text(
        prompt=prompt,
        text=candidate_text,
        offsets=offsets,
        start_at=instruction_end,
    )

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
        use_cache=False,
        return_dict=True,
    )

    if outputs.attentions is None:
        raise RuntimeError(
            "Model did not return attention tensors."
        )

    # --------------------------------------------------------
    # Semantic yes/no score
    # --------------------------------------------------------

    yes_ids = tokenizer.encode(
        "yes",
        add_special_tokens=False,
    )

    no_ids = tokenizer.encode(
        "no",
        add_special_tokens=False,
    )

    if (
        len(yes_ids) != 1
        or len(no_ids) != 1
    ):
        raise RuntimeError(
            "yes/no tokenization changed."
        )

    logits = (
        outputs.logits[
            0,
            -1,
        ]
        .float()
    )

    score = float(
        (
            logits[yes_ids[0]]
            - logits[no_ids[0]]
        ).item()
    )

    # --------------------------------------------------------
    # Every layer
    # --------------------------------------------------------

    per_layer = []

    for layer_idx, layer_attn in enumerate(
        outputs.attentions
    ):

        # [heads, keys]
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

        instr_mass = mass(
            decision_attention,
            instruction_positions,
        )

        cand_mass = mass(
            decision_attention,
            candidate_positions,
        )

        content_mass = (
            instr_mass
            + cand_mass
        )

        instr_density = density(
            instr_mass,
            instruction_positions,
        )

        cand_density = density(
            cand_mass,
            candidate_positions,
        )

        if content_mass > 0:
            instr_share = (
                instr_mass
                / content_mass
            )
        else:
            instr_share = 0.0

        per_layer.append(
            {
                "layer": layer_idx,
                "instruction_mass": instr_mass,
                "candidate_mass": cand_mass,
                "content_mass": content_mass,
                "instruction_density": instr_density,
                "candidate_density": cand_density,
                "instruction_share": instr_share,
            }
        )

    # --------------------------------------------------------
    # Early / middle / late averages
    # --------------------------------------------------------

    groups = {}

    bounds = group_bounds(
        len(per_layer)
    )

    metric_names = [
        "instruction_mass",
        "candidate_mass",
        "content_mass",
        "instruction_density",
        "candidate_density",
        "instruction_share",
    ]

    for group_name, indices in bounds.items():

        rows = [
            per_layer[i]
            for i in indices
        ]

        groups[group_name] = {}

        for metric in metric_names:
            groups[
                group_name
            ][metric] = mean(
                row[metric]
                for row in rows
            )

    # --------------------------------------------------------
    # Top content tokens in final layer
    # --------------------------------------------------------

    last_attention = (
        outputs.attentions[-1][
            0,
            :,
            -1,
            :
        ]
        .float()
        .mean(dim=0)
    )

    top_instruction = top_tokens(
        last_attention,
        instruction_positions,
        tokens,
    )

    top_candidate = top_tokens(
        last_attention,
        candidate_positions,
        tokens,
    )

    result = {
        "score": score,
        "instruction_token_count": len(
            instruction_positions
        ),
        "candidate_token_count": len(
            candidate_positions
        ),
        "groups": groups,
        "layers": per_layer,
        "top_instruction_tokens": top_instruction,
        "top_candidate_tokens": top_candidate,
    }

    del outputs
    del logits

    return result


# ============================================================
# Flatten grouped metrics
# ============================================================

def flatten_groups(
    groups: dict,
    prefix: str = "",
) -> dict:

    row = {}

    for group_name in (
        "early",
        "middle",
        "late",
    ):
        for metric_name, value in groups[
            group_name
        ].items():

            key = (
                f"{prefix}{group_name}_"
                f"{metric_name}"
            )

            row[key] = value

    return row


# ============================================================
# Evaluate one complete model
# ============================================================

def evaluate_model(
    model_name: str,
    model,
    processor,
    benchmark: list[dict],
):

    candidate_rows = []
    layer_rows = []
    example_rows = []

    total = len(benchmark)

    print()
    print("=" * 100)
    print(
        f"EVALUATING {model_name.upper()}"
    )
    print("=" * 100)

    for example_idx, example in enumerate(
        benchmark,
        start=1,
    ):

        label = example["label"]
        level = example["level"]
        instruction = example[
            "instruction"
        ]

        gold_option = example[
            "correct_option"
        ]

        analyses = {}

        print(
            f"[{model_name}] "
            f"{example_idx:02d}/{total:02d} "
            f"{label}-{level}",
            flush=True,
        )

        # ----------------------------------------------------
        # All 5 candidates
        # ----------------------------------------------------

        for candidate in example[
            "candidates"
        ]:

            option = candidate[
                "option"
            ]

            text = candidate[
                "text"
            ]

            ctype = get_candidate_type(
                candidate
            )

            analysis = analyze_candidate(
                model=model,
                processor=processor,
                instruction=instruction,
                candidate_text=text,
            )

            analyses[
                option
            ] = {
                "candidate": candidate,
                "analysis": analysis,
            }

            row = {
                "model": model_name,
                "label": label,
                "level": level,
                "instruction": instruction,
                "option": option,
                "candidate_type": ctype,
                "candidate_text": text,
                "is_gold": int(
                    option == gold_option
                ),
                "score": analysis[
                    "score"
                ],
                "instruction_token_count":
                    analysis[
                        "instruction_token_count"
                    ],
                "candidate_token_count":
                    analysis[
                        "candidate_token_count"
                    ],
                "top_instruction_tokens":
                    analysis[
                        "top_instruction_tokens"
                    ],
                "top_candidate_tokens":
                    analysis[
                        "top_candidate_tokens"
                    ],
            }

            row.update(
                flatten_groups(
                    analysis[
                        "groups"
                    ]
                )
            )

            candidate_rows.append(
                row
            )

            # ----------------------------------------------
            # Full layer-level output
            # ----------------------------------------------

            for layer_info in analysis[
                "layers"
            ]:

                layer_rows.append(
                    {
                        "model": model_name,
                        "label": label,
                        "level": level,
                        "instruction":
                            instruction,
                        "option": option,
                        "candidate_type":
                            ctype,
                        "candidate_text":
                            text,
                        "is_gold": int(
                            option
                            == gold_option
                        ),
                        "score":
                            analysis[
                                "score"
                            ],
                        **layer_info,
                    }
                )

        # ----------------------------------------------------
        # Model's predicted candidate
        # ----------------------------------------------------

        predicted_option = max(
            analyses,
            key=lambda opt: analyses[
                opt
            ]["analysis"]["score"],
        )

        correct = (
            predicted_option
            == gold_option
        )

        # ----------------------------------------------------
        # Gold candidate
        # ----------------------------------------------------

        gold = analyses[
            gold_option
        ]

        gold_analysis = gold[
            "analysis"
        ]

        # ----------------------------------------------------
        # Strongest non-gold distractor
        # ----------------------------------------------------

        distractor_options = [
            opt
            for opt in analyses
            if opt != gold_option
        ]

        top_distractor_option = max(
            distractor_options,
            key=lambda opt: analyses[
                opt
            ]["analysis"]["score"],
        )

        distractor = analyses[
            top_distractor_option
        ]

        distractor_analysis = (
            distractor[
                "analysis"
            ]
        )

        margin = (
            gold_analysis["score"]
            - distractor_analysis["score"]
        )

        # ----------------------------------------------------
        # Example-level row
        # ----------------------------------------------------

        summary = {
            "model": model_name,
            "label": label,
            "level": level,
            "instruction": instruction,
            "gold_option": gold_option,
            "predicted_option":
                predicted_option,
            "correct": int(correct),

            "gold_score":
                gold_analysis["score"],

            "top_distractor_option":
                top_distractor_option,

            "top_distractor_type":
                get_candidate_type(
                    distractor[
                        "candidate"
                    ]
                ),

            "top_distractor_text":
                distractor[
                    "candidate"
                ]["text"],

            "top_distractor_score":
                distractor_analysis[
                    "score"
                ],

            "gold_margin":
                margin,
        }

        # Gold attention
        summary.update(
            flatten_groups(
                gold_analysis[
                    "groups"
                ],
                prefix="gold_",
            )
        )

        # Strongest distractor attention
        summary.update(
            flatten_groups(
                distractor_analysis[
                    "groups"
                ],
                prefix="distractor_",
            )
        )

        # Gold-minus-distractor attention
        for group_name in (
            "early",
            "middle",
            "late",
        ):

            for metric_name in (
                "instruction_mass",
                "candidate_mass",
                "content_mass",
                "instruction_density",
                "candidate_density",
                "instruction_share",
            ):

                gold_value = (
                    gold_analysis[
                        "groups"
                    ][group_name][
                        metric_name
                    ]
                )

                dist_value = (
                    distractor_analysis[
                        "groups"
                    ][group_name][
                        metric_name
                    ]
                )

                summary[
                    f"delta_{group_name}_"
                    f"{metric_name}"
                ] = (
                    gold_value
                    - dist_value
                )

        example_rows.append(
            summary
        )

    return (
        candidate_rows,
        layer_rows,
        example_rows,
    )


# ============================================================
# Model × level summaries
# ============================================================

def print_level_summary(
    example_rows: list[dict],
):

    print()
    print("=" * 120)
    print("MODEL × LINGUISTIC COMPLEXITY SUMMARY")
    print("=" * 120)

    header = (
        "Model  Level  N   Acc    Margin   "
        "GoldInstr(E/M/L)          "
        "GoldCand(E/M/L)           "
        "InstrShare(E/M/L)"
    )

    print(header)
    print("-" * 120)

    for model_name in (
        "base",
        "vla",
    ):

        for level in LEVELS:

            rows = [
                x
                for x in example_rows
                if (
                    x["model"]
                    == model_name
                    and x["level"]
                    == level
                )
            ]

            if not rows:
                continue

            accuracy = mean(
                x["correct"]
                for x in rows
            )

            margin = mean(
                x["gold_margin"]
                for x in rows
            )

            ei = mean(
                x[
                    "gold_early_instruction_mass"
                ]
                for x in rows
            )

            mi = mean(
                x[
                    "gold_middle_instruction_mass"
                ]
                for x in rows
            )

            li = mean(
                x[
                    "gold_late_instruction_mass"
                ]
                for x in rows
            )

            ec = mean(
                x[
                    "gold_early_candidate_mass"
                ]
                for x in rows
            )

            mc = mean(
                x[
                    "gold_middle_candidate_mass"
                ]
                for x in rows
            )

            lc = mean(
                x[
                    "gold_late_candidate_mass"
                ]
                for x in rows
            )

            es = mean(
                x[
                    "gold_early_instruction_share"
                ]
                for x in rows
            )

            ms = mean(
                x[
                    "gold_middle_instruction_share"
                ]
                for x in rows
            )

            ls = mean(
                x[
                    "gold_late_instruction_share"
                ]
                for x in rows
            )

            print(
                f"{model_name:5s}  "
                f"{level:5s} "
                f"{len(rows):2d}  "
                f"{accuracy:5.2f}  "
                f"{margin:+7.4f}   "
                f"{ei:.4f}/{mi:.4f}/{li:.4f}   "
                f"{ec:.4f}/{mc:.4f}/{lc:.4f}   "
                f"{es:.3f}/{ms:.3f}/{ls:.3f}"
            )


# ============================================================
# Pair base and VLA
# ============================================================

def build_paired_rows(
    example_rows: list[dict],
):

    index = {
        (
            row["model"],
            row["label"],
            row["level"],
        ): row
        for row in example_rows
    }

    keys = sorted(
        {
            (
                row["label"],
                row["level"],
            )
            for row in example_rows
        }
    )

    paired = []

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

        if (
            base["correct"]
            and vla["correct"]
        ):
            transition = (
                "Base✓_VLA✓"
            )

        elif (
            base["correct"]
            and not vla["correct"]
        ):
            transition = (
                "Base✓_VLA✗"
            )

        elif (
            not base["correct"]
            and vla["correct"]
        ):
            transition = (
                "Base✗_VLA✓"
            )

        else:
            transition = (
                "Base✗_VLA✗"
            )

        paired.append(
            {
                "label": label,
                "level": level,
                "transition":
                    transition,

                "base_correct":
                    base["correct"],

                "vla_correct":
                    vla["correct"],

                "base_margin":
                    base["gold_margin"],

                "vla_margin":
                    vla["gold_margin"],

                "delta_margin":
                    (
                        vla[
                            "gold_margin"
                        ]
                        - base[
                            "gold_margin"
                        ]
                    ),

                "base_late_instruction_mass":
                    base[
                        "gold_late_instruction_mass"
                    ],

                "vla_late_instruction_mass":
                    vla[
                        "gold_late_instruction_mass"
                    ],

                "delta_late_instruction_mass":
                    (
                        vla[
                            "gold_late_instruction_mass"
                        ]
                        - base[
                            "gold_late_instruction_mass"
                        ]
                    ),

                "base_late_candidate_mass":
                    base[
                        "gold_late_candidate_mass"
                    ],

                "vla_late_candidate_mass":
                    vla[
                        "gold_late_candidate_mass"
                    ],

                "delta_late_candidate_mass":
                    (
                        vla[
                            "gold_late_candidate_mass"
                        ]
                        - base[
                            "gold_late_candidate_mass"
                        ]
                    ),

                "base_late_instruction_density":
                    base[
                        "gold_late_instruction_density"
                    ],

                "vla_late_instruction_density":
                    vla[
                        "gold_late_instruction_density"
                    ],

                "delta_late_instruction_density":
                    (
                        vla[
                            "gold_late_instruction_density"
                        ]
                        - base[
                            "gold_late_instruction_density"
                        ]
                    ),

                "base_late_candidate_density":
                    base[
                        "gold_late_candidate_density"
                    ],

                "vla_late_candidate_density":
                    vla[
                        "gold_late_candidate_density"
                    ],

                "delta_late_candidate_density":
                    (
                        vla[
                            "gold_late_candidate_density"
                        ]
                        - base[
                            "gold_late_candidate_density"
                        ]
                    ),

                "base_late_instruction_share":
                    base[
                        "gold_late_instruction_share"
                    ],

                "vla_late_instruction_share":
                    vla[
                        "gold_late_instruction_share"
                    ],

                "delta_late_instruction_share":
                    (
                        vla[
                            "gold_late_instruction_share"
                        ]
                        - base[
                            "gold_late_instruction_share"
                        ]
                    ),

                "base_predicted_option":
                    base[
                        "predicted_option"
                    ],

                "vla_predicted_option":
                    vla[
                        "predicted_option"
                    ],

                "base_top_distractor_type":
                    base[
                        "top_distractor_type"
                    ],

                "vla_top_distractor_type":
                    vla[
                        "top_distractor_type"
                    ],
            }
        )

    return paired


# ============================================================
# Behavioral transition summary
# ============================================================

def print_transition_summary(
    paired_rows: list[dict],
):

    print()
    print("=" * 110)
    print("BASE → VLA BEHAVIORAL TRANSITIONS")
    print("=" * 110)

    order = [
        "Base✓_VLA✓",
        "Base✓_VLA✗",
        "Base✗_VLA✓",
        "Base✗_VLA✗",
    ]

    print(
        "Transition     N   "
        "ΔMargin    "
        "ΔLateInstrMass   "
        "ΔLateCandMass   "
        "ΔLateInstrDensity   "
        "ΔInstrShare"
    )

    print("-" * 110)

    for transition in order:

        rows = [
            x
            for x in paired_rows
            if x[
                "transition"
            ] == transition
        ]

        if not rows:
            continue

        print(
            f"{transition:14s} "
            f"{len(rows):2d}  "
            f"{mean(x['delta_margin'] for x in rows):+8.4f}   "
            f"{mean(x['delta_late_instruction_mass'] for x in rows):+10.4f}      "
            f"{mean(x['delta_late_candidate_mass'] for x in rows):+10.4f}      "
            f"{mean(x['delta_late_instruction_density'] for x in rows):+10.6f}          "
            f"{mean(x['delta_late_instruction_share'] for x in rows):+9.4f}"
        )


# ============================================================
# Error-type distribution
# ============================================================

def print_error_types(
    example_rows: list[dict],
):

    print()
    print("=" * 80)
    print("STRONGEST DISTRACTOR TYPES FOR INCORRECT DECISIONS")
    print("=" * 80)

    for model_name in (
        "base",
        "vla",
    ):

        counter = Counter(
            row[
                "top_distractor_type"
            ]
            for row in example_rows
            if (
                row["model"]
                == model_name
                and not row[
                    "correct"
                ]
            )
        )

        print()
        print(
            model_name.upper()
        )

        for distractor_type, count in (
            counter.most_common()
        ):
            print(
                f"  {distractor_type}: "
                f"{count}"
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
        help=(
            "Use only the first N benchmark "
            "examples for a smoke test."
        ),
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

    torch.manual_seed(0)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    benchmark = load_jsonl(
        BENCHMARK_PATH
    )

    # Keep stable benchmark order.
    benchmark.sort(
        key=lambda x: (
            int(
                x["label"][1:]
            ),
            int(
                x["level"][1:]
            ),
        )
    )

    if args.max_examples is not None:
        benchmark = benchmark[
            :args.max_examples
        ]

    print(
        f"Benchmark examples: "
        f"{len(benchmark)}"
    )

    processor = (
        AutoProcessor
        .from_pretrained(
            PROCESSOR_DIR
        )
    )

    all_candidate_rows = []
    all_layer_rows = []
    all_example_rows = []

    models_to_run = (
        ["base", "vla"]
        if args.model == "both"
        else [args.model]
    )

    for model_name in models_to_run:

        print()
        print(
            f"Loading {model_name.upper()}..."
        )

        if model_name == "base":
            model = load_base(
                processor
            )
        else:
            model = load_vla(
                processor
            )

        (
            candidate_rows,
            layer_rows,
            example_rows,
        ) = evaluate_model(
            model_name=model_name,
            model=model,
            processor=processor,
            benchmark=benchmark,
        )

        all_candidate_rows.extend(
            candidate_rows
        )

        all_layer_rows.extend(
            layer_rows
        )

        all_example_rows.extend(
            example_rows
        )

        # Save intermediate output immediately.
        save_csv(
            OUTPUT_DIR
            / f"{model_name}_all_candidates.csv",
            candidate_rows,
        )

        save_csv(
            OUTPUT_DIR
            / f"{model_name}_layer_attention.csv",
            layer_rows,
        )

        save_csv(
            OUTPUT_DIR
            / f"{model_name}_example_summary.csv",
            example_rows,
        )

        del model

        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Combined outputs
    # --------------------------------------------------------

    save_csv(
        OUTPUT_DIR
        / "all_candidates.csv",
        all_candidate_rows,
    )

    save_csv(
        OUTPUT_DIR
        / "layer_attention.csv",
        all_layer_rows,
    )

    save_csv(
        OUTPUT_DIR
        / "example_summary.csv",
        all_example_rows,
    )

    # --------------------------------------------------------
    # Print model × level summaries
    # --------------------------------------------------------

    print_level_summary(
        all_example_rows
    )

    print_error_types(
        all_example_rows
    )

    # --------------------------------------------------------
    # Paired base-vs-VLA analysis
    # --------------------------------------------------------

    if set(
        row["model"]
        for row in all_example_rows
    ) == {"base", "vla"}:

        paired_rows = build_paired_rows(
            all_example_rows
        )

        save_csv(
            OUTPUT_DIR
            / "base_vla_paired.csv",
            paired_rows,
        )

        print_transition_summary(
            paired_rows
        )

        transition_counts = Counter(
            row["transition"]
            for row in paired_rows
        )

        save_json(
            OUTPUT_DIR
            / "transition_counts.json",
            dict(
                transition_counts
            ),
        )

    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)

    print(
        "Output directory:"
    )

    print(
        OUTPUT_DIR
    )

    print()
    print(
        "Key files:"
    )

    print(
        "  all_candidates.csv"
    )

    print(
        "  layer_attention.csv"
    )

    print(
        "  example_summary.csv"
    )

    if args.model == "both":
        print(
            "  base_vla_paired.csv"
        )


if __name__ == "__main__":
    main()
