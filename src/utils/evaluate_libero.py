#!/usr/bin/env python3
"""
Standalone LIBERO-Goal evaluator extracted from starter.py.

The official evaluation logic is preserved in `LiberoEval`. Your model must be
wrapped as a callable with this interface:

    def policy(obs: dict, instruction: str) -> np.ndarray:
        # Return one action with shape (7,) and values in [-1, 1].
        ...

The observation dictionary contains:
    - agentview_image
    - robot0_eye_in_hand_image
    - robot0_proprio-state

The evaluator already rotates both camera images to match
`lerobot/libero_goal_image`. Do not rotate or flip them again.

Examples
--------
Random-policy smoke test:

    python evaluate_libero.py \
        --n-episodes 2 \
        --task-ids 0,1

Evaluate a trained policy exposed by a Python module:

    python evaluate_libero.py \
        --policy-module src.eval_policy \
        --policy-factory build_policy \
        --policy-kwargs '{"checkpoint_dir":"outputs/checkpoint_epoch_10","device":"cuda"}' \
        --n-episodes 5 \
        --instruction-mode correct \
        --output results/libero_goal_correct.json

The policy module must contain a factory such as:

    def build_policy(checkpoint_dir: str, device: str = "cuda"):
        model = ...
        processor = ...

        def policy(obs, instruction):
            action = ...
            return action

        return policy
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# These variables must be set before importing LIBERO / MuJoCo.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


Policy = Callable[[dict, str], np.ndarray]
InstructionFn = Callable[[int, Sequence[str]], str]


class LiberoEval:
    """Closed-loop evaluation on a LIBERO suite.

    This is the evaluation harness supplied in starter.py.

    Camera images are rotated by 180 degrees before the policy sees them so
    that their orientation matches the frames in `lerobot/libero_goal_image`.
    Do not rotate or flip the images inside the policy.
    """

    def __init__(
        self,
        suite: str = "libero_goal",
        img_size: int = 224,
        max_steps: int = 300,
        settle_steps: int = 10,
    ) -> None:
        self.suite = benchmark.get_benchmark_dict()[suite]()
        self.img_size = img_size
        self.max_steps = max_steps
        self.settle_steps = settle_steps
        self.instructions = [
            self.suite.get_task(i).language
            for i in range(self.suite.n_tasks)
        ]

    def _make_env(self, task_id: int) -> OffScreenRenderEnv:
        task = self.suite.get_task(task_id)
        bddl = os.path.join(
            get_libero_path("bddl_files"),
            task.problem_folder,
            task.bddl_file,
        )
        return OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=self.img_size,
            camera_widths=self.img_size,
        )

    @staticmethod
    def _orient(obs: dict) -> dict:
        """Match the dataset's human-upright image orientation."""
        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            obs[key] = obs[key][::-1, ::-1].copy()
        return obs

    def rollout_task(
        self,
        policy: Policy,
        task_id: int,
        n_episodes: int = 5,
        instruction: Optional[str] = None,
        seed: int = 0,
    ) -> list[bool]:
        """Run closed-loop episodes for one task.

        Parameters
        ----------
        policy:
            Callable receiving `(obs, instruction)` and returning one 7D action.
        task_id:
            LIBERO task index.
        n_episodes:
            Number of initial states / rollouts.
        instruction:
            Text given to the policy. When None, the correct task instruction
            is used.
        seed:
            Base environment seed.
        """
        instr = self.instructions[task_id] if instruction is None else instruction
        init_states = self.suite.get_task_init_states(task_id)
        env = self._make_env(task_id)
        successes: list[bool] = []

        try:
            for episode in range(n_episodes):
                env.reset()
                env.seed(seed + episode)

                obs = self._orient(
                    env.set_init_state(init_states[episode % len(init_states)])
                )

                # Let objects settle after reset.
                for _ in range(self.settle_steps):
                    obs, _, _, _ = env.step(np.zeros(7))
                obs = self._orient(obs)

                # Use check_success(), not `done`, because `done` may also
                # indicate that the robosuite horizon was reached.
                success = False
                for _ in range(self.max_steps):
                    action = np.asarray(
                        policy(obs, instr),
                        dtype=np.float64,
                    ).reshape(7)

                    if not np.all(np.isfinite(action)):
                        raise ValueError(
                            f"Policy returned a non-finite action: {action}"
                        )

                    obs, _, _, _ = env.step(action)
                    obs = self._orient(obs)

                    if env.check_success():
                        success = True
                        break

                successes.append(success)
        finally:
            env.close()

        return successes

    def evaluate(
        self,
        policy: Policy,
        n_episodes: int = 5,
        task_ids: Optional[Sequence[int]] = None,
        instruction_fn: Optional[InstructionFn] = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a policy over selected LIBERO tasks.

        `instruction_fn(task_id, instructions)` can override the instruction:

            None
                Use each task's correct instruction.

            lambda task_id, instructions:
                instructions[(task_id + 1) % len(instructions)]
                Feed a mismatched instruction.

            lambda task_id, instructions: ""
                Feed an empty instruction.
        """
        selected_task_ids = (
            list(range(self.suite.n_tasks))
            if task_ids is None
            else list(task_ids)
        )

        per_task: dict[int, float] = {}
        start_time = time.time()

        for task_id in selected_task_ids:
            instr = (
                None
                if instruction_fn is None
                else instruction_fn(task_id, self.instructions)
            )

            successes = self.rollout_task(
                policy=policy,
                task_id=task_id,
                n_episodes=n_episodes,
                instruction=instr,
            )

            success_rate = float(np.mean(successes))
            per_task[task_id] = success_rate

            if verbose:
                suffix = (
                    ""
                    if instr is None
                    else "  <- fed: " + repr(instr[:30])
                )
                print(
                    f"  [{task_id}] {success_rate:5.0%}  "
                    f"{self.instructions[task_id][:44]:44s}"
                    f"{suffix}"
                )

        overall = float(np.mean(list(per_task.values())))

        if verbose:
            elapsed = time.time() - start_time
            print(f"  overall: {overall:.1%}   ({elapsed:.0f}s)")

        return {
            "overall": overall,
            "per_task": per_task,
        }


def make_instruction_fn(mode: str) -> Optional[InstructionFn]:
    """Construct the instruction condition used for Task 2."""
    if mode == "correct":
        return None

    if mode == "mismatched":
        return lambda task_id, instructions: instructions[
            (task_id + 1) % len(instructions)
        ]

    if mode == "empty":
        return lambda task_id, instructions: ""

    raise ValueError(f"Unknown instruction mode: {mode}")


def parse_task_ids(value: Optional[str]) -> Optional[list[int]]:
    """Parse a comma-separated task list such as `0,1,4`."""
    if value is None or value.strip().lower() == "all":
        return None

    task_ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not task_ids:
        raise argparse.ArgumentTypeError("No valid task IDs were provided.")

    invalid = [task_id for task_id in task_ids if not 0 <= task_id <= 9]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"LIBERO-Goal task IDs must be between 0 and 9: {invalid}"
        )

    return task_ids


def load_policy(
    module_name: Optional[str],
    factory_name: str,
    policy_kwargs_json: str,
) -> Policy:
    """Load a policy factory, or return a random policy for a smoke test."""
    if module_name is None:
        rng = np.random.default_rng(0)

        def random_policy(obs: dict, instruction: str) -> np.ndarray:
            del obs, instruction
            return rng.uniform(-1.0, 1.0, size=7)

        print(
            "No --policy-module was provided. "
            "Running the random-policy sanity check."
        )
        return random_policy

    try:
        kwargs = json.loads(policy_kwargs_json)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "--policy-kwargs must be a valid JSON object."
        ) from exc

    if not isinstance(kwargs, dict):
        raise ValueError("--policy-kwargs must decode to a JSON object.")

    module = importlib.import_module(module_name)

    if not hasattr(module, factory_name):
        raise AttributeError(
            f"Module {module_name!r} has no factory {factory_name!r}."
        )

    factory = getattr(module, factory_name)
    policy = factory(**kwargs)

    if not callable(policy):
        raise TypeError(
            f"{module_name}.{factory_name}(...) did not return a callable policy."
        )

    return policy


def save_results(
    output_path: str,
    evaluator: LiberoEval,
    instruction_mode: str,
    n_episodes: int,
    task_ids: Optional[Sequence[int]],
    results: dict[str, Any],
) -> None:
    """Save evaluation metadata and success rates as JSON."""
    selected_task_ids = (
        list(range(evaluator.suite.n_tasks))
        if task_ids is None
        else list(task_ids)
    )

    payload = {
        "suite": "libero_goal",
        "instruction_mode": instruction_mode,
        "n_episodes_per_task": n_episodes,
        "task_ids": selected_task_ids,
        "instructions": {
            str(task_id): evaluator.instructions[task_id]
            for task_id in selected_task_ids
        },
        "results": {
            "overall": results["overall"],
            "per_task": {
                str(task_id): rate
                for task_id, rate in results["per_task"].items()
            },
        },
    }

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved results to {path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Closed-loop evaluation on LIBERO-Goal."
    )
    parser.add_argument(
        "--policy-module",
        default=None,
        help=(
            "Import path of a module containing the policy factory. "
            "When omitted, a random-policy smoke test is run."
        ),
    )
    parser.add_argument(
        "--policy-factory",
        default="build_policy",
        help="Name of the factory function inside --policy-module.",
    )
    parser.add_argument(
        "--policy-kwargs",
        default="{}",
        help=(
            "JSON object passed to the policy factory, for example "
            '\'{"checkpoint_dir":"outputs/epoch_10","device":"cuda"}\'.'
        ),
    )
    parser.add_argument(
        "--suite",
        default="libero_goal",
        help="LIBERO benchmark suite. The assignment uses libero_goal.",
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument("--n-episodes", type=int, default=5)
    parser.add_argument(
        "--task-ids",
        default="all",
        help="Comma-separated task IDs, for example 0,1,2, or 'all'.",
    )
    parser.add_argument(
        "--instruction-mode",
        choices=("correct", "mismatched", "empty"),
        default="correct",
        help="Instruction condition for the Task 2 ablation.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON file in which to save the results.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-task console output.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    task_ids = parse_task_ids(args.task_ids)

    evaluator = LiberoEval(
        suite=args.suite,
        img_size=args.img_size,
        max_steps=args.max_steps,
        settle_steps=args.settle_steps,
    )

    print(f"{evaluator.suite.n_tasks} tasks:")
    for task_id, instruction in enumerate(evaluator.instructions):
        print(f"  [{task_id}] {instruction}")

    policy = load_policy(
        module_name=args.policy_module,
        factory_name=args.policy_factory,
        policy_kwargs_json=args.policy_kwargs,
    )
    instruction_fn = make_instruction_fn(args.instruction_mode)

    print(
        "\nEvaluation configuration:"
        f"\n  suite: {args.suite}"
        f"\n  episodes per task: {args.n_episodes}"
        f"\n  task IDs: {'all' if task_ids is None else task_ids}"
        f"\n  instruction mode: {args.instruction_mode}"
    )

    results = evaluator.evaluate(
        policy=policy,
        n_episodes=args.n_episodes,
        task_ids=task_ids,
        instruction_fn=instruction_fn,
        verbose=not args.quiet,
    )

    if args.output is not None:
        save_results(
            output_path=args.output,
            evaluator=evaluator,
            instruction_mode=args.instruction_mode,
            n_episodes=args.n_episodes,
            task_ids=task_ids,
            results=results,
        )


if __name__ == "__main__":
    main()
