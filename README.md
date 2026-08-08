# Turning SmolVLM2 into a Robot Policy

This repository contains the implementation and experiments for adapting
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` into a discrete-action
Vision-Language-Action (VLA) policy on **LIBERO-Goal**.

The project addresses three questions:

1. Can SmolVLM2 learn a 7-D robot action policy through discrete action tokens?
2. How strongly does the learned policy depend on the language instruction?
3. How does VLA adaptation affect the backbone's instruction-understanding ability?

---

## Method

At each timestep, the policy receives:

- current external-camera image,
- current wrist-camera image,
- current 8-D proprioceptive state,
- task instruction.

The policy autoregressively predicts exactly seven action tokens:

```text
dx, dy, dz, drx, dry, drz, gripper
```

The six continuous action dimensions correspond to:

```text
translation:  dx, dy, dz
rotation:     drx, dry, drz
```

followed by the binary gripper action.

### Action discretization

The six continuous dimensions are discretized using per-dimension
1st/99th-percentile bounds estimated from the training actions.

A shared vocabulary of 256 action tokens is used:

```text
<ACT_000> ... <ACT_255>
```

The position of the token determines which action dimension it represents.

The gripper dimension is discretized to its binary state.

Only the seven target action-token positions contribute to the causal-LM
training loss. Prompt, image, and other text positions are masked from the
loss.

### Adaptation

The SmolVLM2 backbone is adapted using LoRA on:

```text
q_proj
k_proj
v_proj
o_proj
```

The action-token input embedding rows and output-head rows are also trainable.

The final configuration uses:

| Parameter | Value |
|---|---:|
| Epochs | 4 |
| Micro-batch size | 8 |
| Gradient accumulation | 2 |
| Effective batch size | 16 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.0 |
| LoRA learning rate | 2e-4 |
| Action-token learning rate | 1e-3 |
| Max gradient norm | 1.0 |
| Seed | 42 |
| Precision | bfloat16 |

---

## Dataset

Experiments use:

```text
lerobot/libero_goal_image
```

with the 10-task **LIBERO-Goal** benchmark.

The fixed episode split used in the experiments is included in:

```text
data/splits/train_episodes.json
data/splits/validation_episodes.json
```

Split statistics:

| Split | Episodes | Frames |
|---|---:|---:|
| Train | 398 | 48,175 |
| Validation | 30 | 3,867 |

The image dataset itself is not committed to this repository.

---

# Results

## Task 1: Turning the VLM into a robot policy

The selected epoch-4 checkpoint achieves the best continuous-space error
among the four training epochs.

| Metric | Epoch 4 |
|---|---:|
| 6-D MAE | **8.87%** |
| Translation MAE | **14.20%** |
| Rotation MAE | **3.54%** |
| RMSE | **15.98%** |
| Gripper accuracy | **96.28%** |

The best autoregressive token accuracy observed during training was:

```text
35.34%
```

Strict exact-match accuracy over all seven predicted action tokens was
approximately:

```text
0.03%
```

### Closed-loop LIBERO-Goal evaluation

The final epoch-4 policy was evaluated with the provided LIBERO evaluator
using:

```text
10 tasks × 5 rollouts = 50 episodes
```

Result:

```text
0 / 50 successful rollouts
0% closed-loop success
```

The offline results show that the model learns non-trivial one-step action
structure, but this does not translate into successful closed-loop control.

This gap is consistent with a distribution-shift problem: offline validation
evaluates predictions at expert-visited states, whereas closed-loop execution
moves the robot into states induced by its own previous prediction errors.

---

## Task 2: Does the policy depend on the instruction?

Instruction dependence is evaluated with paired counterfactual interventions.

For each validation example, the following are held fixed:

```text
images
proprioceptive state
checkpoint
target action
decoding procedure
```

Only the instruction is changed.

Three primary conditions are compared:

1. correct instruction,
2. incorrect action semantics while retaining the same object/target context,
3. no instruction.

### Prediction performance

| Instruction condition | Token Acc. | 6-D MAE | Translation MAE | Rotation MAE | Gripper Acc. |
|---|---:|---:|---:|---:|---:|
| Correct | 33.19% | 12.03% | 19.97% | 4.09% | 92.79% |
| Wrong action | 33.39% | 11.97% | 19.90% | 4.04% | 92.79% |
| No instruction | 33.50% | 12.44% | 20.66% | 4.22% | 93.74% |

### Direct intervention effect

Relative to the correct-instruction prediction:

| Intervention | Samples changing ≥1 token | Mean token-change rate | 6-D action shift |
|---|---:|---:|---:|
| Wrong action semantics | 47.53% | 11.46% | 2.52% |
| No instruction | 67.49% | 18.40% | 4.73% |

The policy is therefore **measurably language-sensitive**: changing or
removing the instruction often changes its output.

However, correct instructions provide only limited improvement in immediate
action agreement. The policy can therefore be described as:

> language-sensitive but only weakly language-dependent under the
> immediate-action imitation objective.

The intervention effects are strongest in the translational action
dimensions.

---

## Task 3: What happens to language understanding after VLA adaptation?

A controlled goal-state selection benchmark is used to compare the pristine
SmolVLM2 backbone with the final epoch-4 VLA.

The benchmark contains:

```text
10 tasks × 5 linguistic variants = 50 examples
```

The five levels are:

- **L1:** direct instruction,
- **L2:** paraphrase,
- **L3:** reference/anaphora,
- **L4:** compositional language and longer-distance dependencies,
- **L5:** indirect goal inference and relational reasoning.

Each example contains five candidate final-state interpretations, with one
correct answer.

Candidate compatibility is scored using the model's `yes`/`no` probabilities.

---

### Text-only NLU

| Model | Overall | L1 | L2 | L3 | L4 | L5 |
|---|---:|---:|---:|---:|---:|---:|
| Base SmolVLM2 | **60%** | 80% | 90% | 50% | 40% | 40% |
| Final VLA | **30%** | 20% | 40% | 40% | 20% | 30% |
| Change | **-30 pp** | -60 pp | -50 pp | -10 pp | -20 pp | -10 pp |

The strongest degradation occurs for the linguistically simplest cases:
direct instructions and paraphrases.

The result indicates substantial **functional interference** with the
backbone's semantic decision behavior after VLA adaptation.

This does not imply that the original pretrained knowledge has been
irreversibly erased. The pretrained weights remain frozen under LoRA, but the
active adapter changes the model's effective computation and therefore its
behavior.

---

### Vision-language understanding

| Model | Overall | L1 | L2 | L3 | L4 | L5 |
|---|---:|---:|---:|---:|---:|---:|
| Base SmolVLM2 | **22%** | 40% | 20% | 30% | 10% | 10% |
| Final VLA | **16%** | 30% | 20% | 10% | 10% | 10% |
| Change | **-6 pp** | -10 pp | 0 pp | -20 pp | 0 pp | 0 pp |

Because five-way chance accuracy is 20% and the Base model already performs
close to this level, the VLU comparison is treated as a **floor-limited
secondary diagnostic**.

The text-only NLU comparison provides the stronger evidence for semantic
degradation.

---

## Attention-based diagnostic

A supplementary attention analysis examines how information routing changes
after VLA adaptation.

### Text-only NLU

Late-layer length-normalized instruction attention is higher for the VLA
than for the Base model at every linguistic level.

| Level | Base | VLA |
|---|---:|---:|
| L1 | 0.456 | 0.532 |
| L2 | 0.419 | 0.496 |
| L3 | 0.361 | 0.418 |
| L4 | 0.319 | 0.375 |
| L5 | 0.315 | 0.367 |

Thus, the NLU degradation cannot be explained by the model simply ignoring
the instruction. The model still allocates substantial attention to the
instruction while producing worse semantic decisions.

This is consistent with altered semantic integration or readout rather than
simple instruction neglect.

### Multimodal VLU

The relative late-layer instruction share decreases after VLA adaptation:

| Level | Base | VLA |
|---|---:|---:|
| L1 | 0.276 | 0.170 |
| L2 | 0.316 | 0.185 |
| L3 | 0.412 | 0.225 |
| L4 | 0.470 | 0.255 |
| L5 | 0.467 | 0.318 |

Absolute attention to instruction tokens does not simply disappear.
Instead, attention to visual tokens increases substantially more, shifting
the relative modality balance toward visual evidence.

Together, the NLU and VLU analyses suggest that VLA adaptation reorganizes
information routing in a task-dependent manner rather than uniformly
suppressing language processing.

Attention is treated here as a **descriptive diagnostic**, not as causal
evidence.

---

# Repository structure

```text
.
├── checkpoints/
│   └── final_vla_epoch04/
│
├── configs/
│   └── action_tokenizer_stats.json
│
├── data/
│   ├── libero_language_interventions_final.json
│   └── splits/
│       ├── train_episodes.json
│       └── validation_episodes.json
│
├── report/
│   └── figures/
│
├── results/
│   ├── task1/
│   ├── task2/
│   └── task3/
│
├── scripts/
│   ├── train.sh
│   ├── eval_task1.sh
│   ├── eval_task2.sh
│   ├── eval_task3.sh
│   └── eval_closed_loop.sh
│
├── src/
│   ├── correct_target/
│   ├── correct_target_with_st/
│   ├── inference/
│   ├── nlu_task/
│   └── utils/
│
├── .gitignore
├── README.md
└── requirements.txt
```

`results/` contains the frozen outputs corresponding to the reported
experiments.

Fresh reproduction runs write to:

```text
outputs/
```

which is intentionally ignored by Git.

---

# Installation

Python 3.10 was used for the experiments.

Create an environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The relevant simulator packages are:

```text
hf_libero==0.1.4
robosuite==1.4.0
```

`hf_libero` provides the Python module imported as:

```python
import libero
```

The SmolVLM2 backbone is downloaded automatically from Hugging Face when
first used.

---

# Dataset setup

The local dataset is expected at:

```text
data/libero_goal_image
```

Alternatively, training and offline Task-1 evaluation accept:

```bash
export DATASET_ROOT=/path/to/libero_goal_image
```

The fixed train/validation episode manifests are already included in this
repository.

---

# Training

Run:

```bash
bash scripts/train.sh
```

The default command reproduces the final four-epoch configuration.

Training outputs are written to:

```text
outputs/final_vla/
```

The exact submitted epoch-4 checkpoint is already included under:

```text
checkpoints/final_vla_epoch04/
```

---

# Task 1 offline evaluation

After training:

```bash
bash scripts/eval_task1.sh
```

This computes continuous-space errors from the autoregressive validation
predictions.

Frozen Task-1 results used in the report are available under:

```text
results/task1/
```

---

# Closed-loop LIBERO-Goal evaluation

Evaluate the included final checkpoint with:

```bash
bash scripts/eval_closed_loop.sh
```

The default evaluation uses:

```text
10 LIBERO-Goal tasks
5 episodes per task
50 total rollouts
```

For a short smoke test:

```bash
N_EPISODES=1 TASK_IDS=0 bash scripts/eval_closed_loop.sh
```

The evaluator uses headless EGL rendering:

```text
MUJOCO_GL=egl
PYOPENGL_PLATFORM=egl
```

A functioning MuJoCo/EGL runtime is therefore required for closed-loop
evaluation.

---

# Task 2 evaluation

Run the instruction intervention experiment with:

```bash
bash scripts/eval_task2.sh
```

The fixed intervention definitions are stored in:

```text
data/libero_language_interventions_final.json
```

Frozen reported results are stored under:

```text
results/task2/
```

---

# Task 3 evaluation

Run the final-VLA NLU and VLU behavioral evaluations with:

```bash
bash scripts/eval_task3.sh
```

To additionally rerun the attention analysis and regenerate its figures:

```bash
RUN_ATTENTION=1 bash scripts/eval_task3.sh
```

Frozen Base and final-VLA predictions are retained under:

```text
results/task3/
```

---

# Checkpoint integrity

The included epoch-4 adapter is byte-for-byte identical to the checkpoint
used for the final Task-1, Task-2, and Task-3 experiments.

Adapter SHA-256:

```text
1c8e868b48a20c5e36737bc22417cd794d7d3adfc0fa9d4d4c4435739c553aea
```

The action-tokenizer statistics are included both with the checkpoint and in:

```text
configs/action_tokenizer_stats.json
```

---

# Reproducibility notes

- Random seed: **42**
- Precision: **bfloat16**
- Final policy: **epoch 4**
- Same final VLA checkpoint used across Tasks 1, 2, and 3
- Fixed episode split included in the repository
- Fixed Task-2 language interventions included
- Fixed Task-3 benchmark and frozen predictions included
- `results/` stores submitted reference outputs
- `outputs/` is reserved for newly generated runs
- Task-3 behavioral results use the standard evaluation passes
- Eager-attention forward passes are used only for descriptive attention
  extraction because low-margin semantic predictions can be numerically
  sensitive to the attention backend

---

## Summary

The experiments show that SmolVLM2 can be adapted into a discrete
autoregressive action predictor with meaningful one-step control accuracy,
but successful closed-loop robotic control remains substantially harder.

The final policy remains sensitive to changes in the language instruction,
although correct language has limited influence on immediate imitation
accuracy.

At the same time, activating the VLA adapter substantially degrades the
backbone's text-only semantic goal-state discrimination, while the attention
analysis suggests a more complex reorganization of language and visual
information routing rather than simple instruction suppression.