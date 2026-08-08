from pathlib import Path

from datasets import load_dataset


CANDIDATES = {
    "C1_start_I1": {
        "task_id": 0,
        "episode_index": 0,
        "frame_index": 0,
    },
    "C2_progress_I1_hold_bowl": {
        "task_id": 0,
        "episode_index": 0,
        "frame_index": 70,
    },
    "C3_progress_I8_hold_bowl": {
        "task_id": 7,
        "episode_index": 13,
        "frame_index": 70,
    },
    "C4_wrong_I8_bowl_on_stove": {
        "task_id": 7,
        "episode_index": 13,
        "frame_index": 102,
    },
    "C5_correct_I1_bowl_on_plate": {
        "task_id": 0,
        "episode_index": 0,
        "frame_index": 111,
    },
}


def main():
    ds = load_dataset(
        "lerobot/libero_goal_image",
        split="train",
    )

    out_dir = Path("data/images/I1_bowl_on_plate")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, spec in CANDIDATES.items():
        matches = [
            ex
            for ex in ds
            if int(ex["task_index"]) == spec["task_id"]
            and int(ex["episode_index"]) == spec["episode_index"]
            and int(ex["frame_index"]) == spec["frame_index"]
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"{name}: expected exactly one matching frame, "
                f"found {len(matches)}"
            )

        ex = matches[0]

        image = ex["observation.images.image"].convert("RGB")

        out_path = out_dir / f"{name}.png"
        image.save(out_path)

        print(
            f"{name}: "
            f"task={spec['task_id']} "
            f"episode={spec['episode_index']} "
            f"frame={spec['frame_index']} "
            f"-> {out_path}"
        )


if __name__ == "__main__":
    main()
