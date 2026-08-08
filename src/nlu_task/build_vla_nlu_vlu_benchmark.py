from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

VARIANTS_PATH = DATA_DIR / "challenging_instruction_variants_L1_L5.json"
NLU_PATH = DATA_DIR / "language_only_goal_state_selection.json"
VLU_PATH = DATA_DIR / "vlu_candidate_interpretations.json"
IMAGE_ROOT = DATA_DIR / "task_images"

OUT_DIR = DATA_DIR / "vla_nlu_vlu_benchmark"

GLOBAL_SEED = 42

LETTERS = ["A", "B", "C", "D", "E"]

VLU_CORRECT_OPTIONS = {
    "I1": "A",
    "I2": "B",
    "I3": "C",
    "I4": "D",
    "I5": "E",
    "I6": "A",
    "I7": "B",
    "I8": "C",
    "I9": "D",
    "I10": "E",
}

NLU_CORRECT_OPTIONS = {
    "I1": "C",
    "I2": "D",
    "I3": "E",
    "I4": "A",
    "I5": "B",
    "I6": "C",
    "I7": "D",
    "I8": "E",
    "I9": "A",
    "I10": "B",
}


VLU_PROMPT = (
    "Look at the candidate images and read the robot instruction. "
    "Pick the image that shows the final result of successfully completing "
    "the instruction. Answer with only A, B, C, D, or E."
)

NLU_SELECTION_PROMPT = (
    "Read the robot instruction and select the statement that correctly "
    "describes the intended final state. "
    "Answer with only A, B, C, D, or E."
)

NLU_GENERATION_PROMPT = (
    "Read the robot instruction and describe the intended final state "
    "in one short declarative sentence."
)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stable_seed(*parts) -> int:
    """
    Deterministic seed independent of Python's randomized hash().
    """
    text = "|".join(str(x) for x in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return GLOBAL_SEED + int(digest[:8], 16)


def shuffle_candidates(
    candidates,
    correct_option,
    *seed_parts,
):
    """
    Keep the correct answer at a predefined balanced option
    while deterministically shuffling the four distractors.
    """

    if len(candidates) != 5:
        raise ValueError(
            f"Expected exactly 5 candidates, got {len(candidates)}"
        )

    if correct_option not in LETTERS:
        raise ValueError(
            f"Invalid correct option: {correct_option}"
        )

    correct_items = [
        dict(x)
        for x in candidates
        if x["correct"]
    ]

    distractors = [
        dict(x)
        for x in candidates
        if not x["correct"]
    ]

    if len(correct_items) != 1:
        raise ValueError(
            f"Expected exactly one correct candidate, "
            f"found {len(correct_items)}"
        )

    if len(distractors) != 4:
        raise ValueError(
            f"Expected exactly four distractors, "
            f"found {len(distractors)}"
        )

    rng = random.Random(stable_seed(*seed_parts))
    rng.shuffle(distractors)

    output = []
    distractor_index = 0

    for letter in LETTERS:

        if letter == correct_option:
            item = dict(correct_items[0])
        else:
            item = dict(distractors[distractor_index])
            distractor_index += 1

        item["option"] = letter
        output.append(item)

    return output, correct_option


def find_task_directory(label: str) -> Path:
    matches = sorted(
        p
        for p in IMAGE_ROOT.iterdir()
        if p.is_dir() and p.name.startswith(f"{label}_")
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"{label}: expected exactly one task-image directory, "
            f"found {matches}"
        )

    return matches[0]


def resolve_image(task_dir: Path, image_name: str) -> Path:
    """
    vlu_candidate_interpretations.json stores stems such as:
        final_frame_111
        wrong_I5_final_frame_089

    Resolve these to the actual image file.
    """
    requested = Path(image_name)

    # JSON may already contain an extension.
    direct = task_dir / requested

    if direct.exists():
        return direct

    # Otherwise search by stem.
    matches = []

    for extension in [".png", ".jpg", ".jpeg", ".webp"]:
        path = task_dir / f"{image_name}{extension}"
        if path.exists():
            matches.append(path)

    if len(matches) != 1:
        available = sorted(p.name for p in task_dir.iterdir() if p.is_file())

        raise RuntimeError(
            f"\nCould not uniquely resolve image:\n"
            f"  task dir : {task_dir}\n"
            f"  requested: {image_name}\n"
            f"  matches  : {matches}\n"
            f"  available: {available}\n"
        )

    return matches[0]


def relative_to_root(path: Path) -> str:
    return str(path.relative_to(ROOT))


def write_jsonl(path: Path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def main():
    print("Loading benchmark sources...")

    variants_data = load_json(VARIANTS_PATH)
    nlu_data = load_json(NLU_PATH)
    vlu_data = load_json(VLU_PATH)

    variants_by_label = {
        task["label"]: task
        for task in variants_data["tasks"]
    }

    nlu_by_label = {
        task["label"]: task
        for task in nlu_data["tasks"]
    }

    vlu_by_label = {
        task["label"]: task
        for task in vlu_data["tasks"]
    }

    expected_labels = [f"I{i}" for i in range(1, 11)]

    for label in expected_labels:
        if label not in variants_by_label:
            raise RuntimeError(f"{label} missing from instruction variants")

        if label not in nlu_by_label:
            raise RuntimeError(f"{label} missing from NLU candidate file")

        if label not in vlu_by_label:
            raise RuntimeError(f"{label} missing from VLU candidate file")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vlu_records = []
    nlu_selection_records = []
    nlu_generation_records = []

    # ============================================================
    # Build all 10 tasks × 5 language levels.
    # ============================================================

    for label in expected_labels:

        variant_task = variants_by_label[label]
        nlu_task = nlu_by_label[label]
        vlu_task = vlu_by_label[label]

        task_id = int(variant_task["task_id"])
        goal = variant_task["goal"]

        task_dir = find_task_directory(label)

        variants = variant_task["variants"]

        if len(variants) != 5:
            raise RuntimeError(
                f"{label}: expected 5 language variants, got {len(variants)}"
            )

        # --------------------------------------------------------
        # Canonical generation target = correct textual goal.
        # --------------------------------------------------------

        correct_text_candidates = [
            c
            for c in nlu_task["candidates"]
            if c["correct"]
        ]

        if len(correct_text_candidates) != 1:
            raise RuntimeError(
                f"{label}: expected one correct textual goal"
            )

        generation_target = correct_text_candidates[0]["text"]

        # --------------------------------------------------------
        # Resolve VLU image candidates once.
        # --------------------------------------------------------

        raw_vlu_candidates = []

        for candidate in vlu_task["candidates"]:

            image_path = resolve_image(
                task_dir,
                candidate["image"],
            )

            raw_vlu_candidates.append(
                {
                    "image": relative_to_root(image_path),
                    "image_name": candidate["image"],
                    "correct": bool(candidate["correct"]),
                    "diagnostic_category": candidate[
                        "diagnostic_category"
                    ],
                    "selection_meaning": candidate[
                        "selection_meaning"
                    ],
                    "nlu_vlu_interpretation": candidate[
                        "nlu_vlu_interpretation"
                    ],
                }
            )

        # --------------------------------------------------------
        # Build L1-L5.
        # --------------------------------------------------------

        for variant in variants:

            level = variant["level"]
            instruction = variant["instruction"]
            nlu_demand = variant["main_nlu_demand"]

            base_id = f"{label}_{level}"

            # ====================================================
            # 1. VLU IMAGE SELECTION
            # ====================================================

            shuffled_vlu, correct_vlu_option = shuffle_candidates(
                raw_vlu_candidates,
                VLU_CORRECT_OPTIONS[label],
                "vlu",
                label,
            )

            vlu_record = {
                "example_id": f"VLU_{base_id}",
                "benchmark": "vlu_goal_state_selection",
                "modality": "vision_language",
                "task_id": task_id,
                "label": label,
                "level": level,
                "goal": goal,
                "instruction": instruction,
                "main_nlu_demand": nlu_demand,
                "prompt": VLU_PROMPT,
                "candidates": shuffled_vlu,
                "correct_option": correct_vlu_option,
            }

            vlu_records.append(vlu_record)

            # ====================================================
            # 2. NLU TEXTUAL GOAL SELECTION
            # ====================================================

            raw_nlu_candidates = [
                {
                    "text": candidate["text"],
                    "candidate_id": candidate["id"],
                    "correct": bool(candidate["correct"]),
                    "diagnostic_category": candidate[
                        "diagnostic_category"
                    ],
                    "selection_meaning": candidate[
                        "selection_meaning"
                    ],
                }
                for candidate in nlu_task["candidates"]
            ]

            shuffled_nlu, correct_nlu_option = shuffle_candidates(
                raw_nlu_candidates,
                NLU_CORRECT_OPTIONS[label],
                "nlu_selection",
                label,
            )

            nlu_selection_record = {
                "example_id": f"NLU_SELECT_{base_id}",
                "benchmark": "nlu_goal_state_selection",
                "modality": "language_only",
                "task_id": task_id,
                "label": label,
                "level": level,
                "goal": goal,
                "instruction": instruction,
                "main_nlu_demand": nlu_demand,
                "prompt": NLU_SELECTION_PROMPT,
                "candidates": shuffled_nlu,
                "correct_option": correct_nlu_option,
            }

            nlu_selection_records.append(
                nlu_selection_record
            )

            # ====================================================
            # 3. NLU GOAL-STATE GENERATION
            # ====================================================

            nlu_generation_record = {
                "example_id": f"NLU_GEN_{base_id}",
                "benchmark": "nlu_goal_state_generation",
                "modality": "language_only",
                "task_id": task_id,
                "label": label,
                "level": level,
                "goal": goal,
                "instruction": instruction,
                "main_nlu_demand": nlu_demand,
                "prompt": NLU_GENERATION_PROMPT,
                "reference_answer": generation_target,
            }

            nlu_generation_records.append(
                nlu_generation_record
            )

    # ============================================================
    # Validation
    # ============================================================

    assert len(vlu_records) == 50
    assert len(nlu_selection_records) == 50
    assert len(nlu_generation_records) == 50

    all_ids = (
        [x["example_id"] for x in vlu_records]
        + [x["example_id"] for x in nlu_selection_records]
        + [x["example_id"] for x in nlu_generation_records]
    )

    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("Duplicate example IDs found")

    # ============================================================
    # Unified benchmark
    # ============================================================

    benchmark = {
        "benchmark_name": "VLA NLU VLU Benchmark",
        "version": "1.0",
        "random_seed": GLOBAL_SEED,
        "num_tasks": 10,
        "language_levels": [
            "L1",
            "L2",
            "L3",
            "L4",
            "L5",
        ],
        "level_definitions": variants_data[
            "level_definitions"
        ],
        "evaluation_tracks": {
            "vlu_goal_state_selection": {
                "modality": "vision_language",
                "num_examples": len(vlu_records),
                "output_type": "multiple_choice",
                "chance_accuracy": 0.20,
            },
            "nlu_goal_state_selection": {
                "modality": "language_only",
                "num_examples": len(nlu_selection_records),
                "output_type": "multiple_choice",
                "chance_accuracy": 0.20,
            },
            "nlu_goal_state_generation": {
                "modality": "language_only",
                "num_examples": len(nlu_generation_records),
                "output_type": "free_text",
            },
        },
        "summary": {
            "vlu_examples": len(vlu_records),
            "nlu_selection_examples": len(
                nlu_selection_records
            ),
            "nlu_generation_examples": len(
                nlu_generation_records
            ),
            "total_examples": (
                len(vlu_records)
                + len(nlu_selection_records)
                + len(nlu_generation_records)
            ),
        },
        "vlu_goal_state_selection": vlu_records,
        "nlu_goal_state_selection": nlu_selection_records,
        "nlu_goal_state_generation": nlu_generation_records,
    }

    benchmark_path = OUT_DIR / "benchmark.json"

    with benchmark_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            benchmark,
            f,
            ensure_ascii=False,
            indent=2,
        )

    write_jsonl(
        OUT_DIR / "vlu_selection.jsonl",
        vlu_records,
    )

    write_jsonl(
        OUT_DIR / "nlu_selection.jsonl",
        nlu_selection_records,
    )

    write_jsonl(
        OUT_DIR / "nlu_generation.jsonl",
        nlu_generation_records,
    )

    # ============================================================
    # Print summary
    # ============================================================

    print()
    print("=" * 72)
    print("VLA NLU VLU BENCHMARK BUILT")
    print("=" * 72)

    print(
        f"VLU image selection     : {len(vlu_records)}"
    )

    print(
        f"NLU textual selection   : {len(nlu_selection_records)}"
    )

    print(
        f"NLU goal generation     : {len(nlu_generation_records)}"
    )

    print(
        f"TOTAL                    : "
        f"{len(vlu_records) + len(nlu_selection_records) + len(nlu_generation_records)}"
    )

    print()
    print(f"Output: {OUT_DIR}")
    print()

    print("Files:")
    print("  benchmark.json")
    print("  vlu_selection.jsonl")
    print("  nlu_selection.jsonl")
    print("  nlu_generation.jsonl")

    print()
    print("Chance accuracy for 5-way selection = 20%")

    print()
    print("BENCHMARK BUILD PASSED")


if __name__ == "__main__":
    main()
