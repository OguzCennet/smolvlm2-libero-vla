from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

from datasets import load_dataset

from task_config import TASKS, TASK_SLUGS


PROGRESS_FRACTIONS = [0.40, 0.70]


def main():
    print("Loading LIBERO-Goal dataset...")

    ds = load_dataset(
        "lerobot/libero_goal_image",
        split="train",
    )

    # ------------------------------------------------------------
    # Group dataset rows by task and episode.
    # ------------------------------------------------------------
    grouped = defaultdict(lambda: defaultdict(list))

    for ex in ds:
        task_id = int(ex["task_index"])
        episode_id = int(ex["episode_index"])
        grouped[task_id][episode_id].append(ex)

    # ------------------------------------------------------------
    # Output directory
    # ------------------------------------------------------------
    out_root = Path("data/task_images")
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = {}

    # ------------------------------------------------------------
    # Process all 10 tasks
    # ------------------------------------------------------------
    for task_id in sorted(TASKS):

        if task_id not in grouped:
            raise RuntimeError(
                f"No episodes found for task_id={task_id}"
            )

        # For now use the first episode available for this task.
        episode_ids = sorted(grouped[task_id].keys())
        episode_id = episode_ids[0]

        frames = grouped[task_id][episode_id]

        # Put frames in chronological order.
        frames.sort(
            key=lambda ex: int(ex["frame_index"])
        )

        n = len(frames)

        if n < 4:
            raise RuntimeError(
                f"Task {task_id}, episode {episode_id} "
                f"has only {n} frames."
            )

        # --------------------------------------------------------
        # Determine positions.
        # --------------------------------------------------------
        start_pos = 0

        progress_1_pos = round(
            (n - 1) * PROGRESS_FRACTIONS[0]
        )

        progress_2_pos = round(
            (n - 1) * PROGRESS_FRACTIONS[1]
        )

        final_pos = n - 1

        selected = {
            "start": frames[start_pos],
            "in_progress_1": frames[progress_1_pos],
            "in_progress_2": frames[progress_2_pos],
            "final": frames[final_pos],
        }

        # --------------------------------------------------------
        # Task metadata
        # --------------------------------------------------------
        label = TASKS[task_id]["label"]
        instruction = TASKS[task_id]["instruction"]
        slug = TASK_SLUGS[task_id]

        task_dir = out_root / f"{label}_{slug}"
        task_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest[str(task_id)] = {
            "label": label,
            "instruction": instruction,
            "episode_index": episode_id,
            "num_frames": n,
            "images": {},
        }

        print()
        print("=" * 90)
        print(f"{label}: {instruction}")
        print(f"task_id       : {task_id}")
        print(f"episode_index : {episode_id}")
        print(f"num_frames    : {n}")

        # --------------------------------------------------------
        # Save images.
        # --------------------------------------------------------
        for role, ex in selected.items():

            frame_idx = int(ex["frame_index"])
            timestamp = float(ex["timestamp"])

            image = ex[
                "observation.images.image"
            ].convert("RGB")

            filename = (
                f"{role}_frame_{frame_idx:03d}.png"
            )

            out_path = task_dir / filename

            image.save(out_path)

            manifest[str(task_id)]["images"][role] = {
                "frame_index": frame_idx,
                "timestamp": timestamp,
                "path": str(out_path),
            }

            print(
                f"{role:15s} "
                f"frame={frame_idx:3d} "
                f"time={timestamp:6.2f}s "
                f"-> {out_path}"
            )

    # ------------------------------------------------------------
    # Save manifest
    # ------------------------------------------------------------
    manifest_path = out_root / "manifest.json"

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2,
        )

    print()
    print("=" * 90)
    print(f"Saved images to : {out_root}")
    print(f"Saved manifest  : {manifest_path}")


if __name__ == "__main__":
    main()
