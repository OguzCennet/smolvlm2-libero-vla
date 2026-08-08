from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]

RESULT_DIR = REPO_ROOT / "outputs/task3/attention_nlu"

FIG_DIR = (
    RESULT_DIR
    / "figures"
)

FIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LAYER_PATH = RESULT_DIR / "layer_attention.csv"
SUMMARY_PATH = RESULT_DIR / "example_summary.csv"

BASE_FROZEN_PATH = REPO_ROOT / "results/task3/base_nlu_predictions.jsonl"

VLA_FROZEN_PATH = REPO_ROOT / "results/task3/nlu_predictions.jsonl"

LEVELS = ["L1", "L2", "L3", "L4", "L5"]
MODELS = ["base", "vla"]


# ============================================================
# Load
# ============================================================

layers = pd.read_csv(LAYER_PATH)
summary = pd.read_csv(SUMMARY_PATH)

# Only the gold candidate is used for Base-vs-VLA
# representation comparisons.
gold = layers[
    layers["is_gold"] == 1
].copy()


# ============================================================
# Density-normalized instruction share
# ============================================================

denom = (
    gold["instruction_density"]
    + gold["candidate_density"]
)

gold["density_instruction_share"] = np.where(
    denom > 0,
    gold["instruction_density"] / denom,
    np.nan,
)


# ============================================================
# Figure 1
# Raw instruction vs candidate attention by layer
# ============================================================

layer_mean = (
    gold
    .groupby(
        ["model", "layer"],
        as_index=False,
    )
    .agg(
        instruction_mass=(
            "instruction_mass",
            "mean",
        ),
        candidate_mass=(
            "candidate_mass",
            "mean",
        ),
    )
)

fig, ax = plt.subplots(
    figsize=(8.5, 4.8)
)

for model in MODELS:

    d = layer_mean[
        layer_mean["model"] == model
    ]

    ax.plot(
        d["layer"],
        d["instruction_mass"],
        marker="o",
        markersize=3,
        linewidth=1.8,
        label=f"{model.upper()} — Instruction",
    )

    ax.plot(
        d["layer"],
        d["candidate_mass"],
        marker="s",
        markersize=3,
        linestyle="--",
        linewidth=1.8,
        label=f"{model.upper()} — Candidate",
    )

ax.set_xlabel("Transformer layer")
ax.set_ylabel("Decision-position attention mass")

ax.set_title(
    "Instruction and candidate attention across transformer layers"
)

ax.grid(alpha=0.25)

ax.legend(
    frameon=False,
    ncol=2,
)

fig.tight_layout()

fig.savefig(
    FIG_DIR / "01_layerwise_instruction_candidate_attention.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR / "01_layerwise_instruction_candidate_attention.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 2
# Density-normalized instruction/candidate balance
# ============================================================

balance = (
    gold
    .groupby(
        ["model", "layer"],
        as_index=False,
    )
    ["density_instruction_share"]
    .mean()
)

fig, ax = plt.subplots(
    figsize=(8.0, 4.5)
)

for model in MODELS:

    d = balance[
        balance["model"] == model
    ]

    ax.plot(
        d["layer"],
        d["density_instruction_share"],
        marker="o",
        markersize=3,
        linewidth=2,
        label=model.upper(),
    )

ax.axhline(
    0.5,
    linestyle=":",
    linewidth=1.2,
)

ax.set_xlabel("Transformer layer")

ax.set_ylabel(
    r"Normalized instruction share "
    r"$R_{\mathrm{instr}}^{\mathrm{density}}$"
)

ax.set_ylim(0, 1)

ax.set_title(
    "Layer-wise instruction–candidate attention balance"
)

ax.grid(alpha=0.25)
ax.legend(frameon=False)

fig.tight_layout()

fig.savefig(
    FIG_DIR / "02_layerwise_normalized_instruction_share.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR / "02_layerwise_normalized_instruction_share.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 3
# L1--L5 normalized late-layer instruction share
# ============================================================

# analyze_nlu_attention_all.py divides 32 layers:
# early  0--9
# middle 10--20
# late   21--31

late = gold[
    gold["layer"] >= 21
].copy()

complexity = (
    late
    .groupby(
        ["model", "level"],
        as_index=False,
    )
    ["density_instruction_share"]
    .mean()
)

fig, ax = plt.subplots(
    figsize=(7.3, 4.5)
)

for model in MODELS:

    d = (
        complexity[
            complexity["model"] == model
        ]
        .set_index("level")
        .loc[LEVELS]
        .reset_index()
    )

    ax.plot(
        LEVELS,
        d["density_instruction_share"],
        marker="o",
        markersize=6,
        linewidth=2,
        label=model.upper(),
    )

ax.axhline(
    0.5,
    linestyle=":",
    linewidth=1.0,
)

ax.set_xlabel("Linguistic complexity")

ax.set_ylabel(
    r"Late-layer normalized instruction share "
    r"$R_{\mathrm{instr}}^{\mathrm{density}}$"
)

ax.set_ylim(0, 1)

ax.set_title(
    "Instruction–candidate attention across linguistic complexity"
)

ax.grid(alpha=0.25)
ax.legend(frameon=False)

fig.tight_layout()

fig.savefig(
    FIG_DIR / "03_complexity_normalized_instruction_share.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR / "03_complexity_normalized_instruction_share.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 4
# Base and VLA L1--L5 × layer heatmaps
# ============================================================

heatmaps = {}

for model in MODELS:

    table = (
        gold[
            gold["model"] == model
        ]
        .groupby(
            ["level", "layer"]
        )
        ["density_instruction_share"]
        .mean()
        .unstack("layer")
        .loc[LEVELS]
    )

    heatmaps[model] = table

    fig, ax = plt.subplots(
        figsize=(10.0, 3.4)
    )

    im = ax.imshow(
        table.values,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )

    ax.set_yticks(
        range(len(LEVELS))
    )

    ax.set_yticklabels(
        LEVELS
    )

    available_layers = (
        table.columns.tolist()
    )

    tick_positions = list(
        range(
            0,
            len(available_layers),
            2,
        )
    )

    ax.set_xticks(
        tick_positions
    )

    ax.set_xticklabels(
        [
            available_layers[i]
            for i in tick_positions
        ]
    )

    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Linguistic complexity")

    ax.set_title(
        f"{model.upper()} normalized instruction-attention heatmap"
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
    )

    cbar.set_label(
        r"$R_{\mathrm{instr}}^{\mathrm{density}}$"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR
        / f"04_{model}_complexity_layer_heatmap.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        FIG_DIR
        / f"04_{model}_complexity_layer_heatmap.png",
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Figure 5
# VLA - Base heatmap
# ============================================================

delta = (
    heatmaps["vla"]
    - heatmaps["base"]
)

limit = max(
    abs(float(delta.values.min())),
    abs(float(delta.values.max())),
)

norm = TwoSlopeNorm(
    vmin=-limit,
    vcenter=0,
    vmax=limit,
)

fig, ax = plt.subplots(
    figsize=(10.0, 3.4)
)

im = ax.imshow(
    delta.values,
    aspect="auto",
    interpolation="nearest",
    norm=norm,
)

ax.set_yticks(
    range(len(LEVELS))
)

ax.set_yticklabels(
    LEVELS
)

available_layers = (
    delta.columns.tolist()
)

tick_positions = list(
    range(
        0,
        len(available_layers),
        2,
    )
)

ax.set_xticks(
    tick_positions
)

ax.set_xticklabels(
    [
        available_layers[i]
        for i in tick_positions
    ]
)

ax.set_xlabel("Transformer layer")
ax.set_ylabel("Linguistic complexity")

ax.set_title(
    "Change in normalized instruction attention after VLA fine-tuning"
)

cbar = fig.colorbar(
    im,
    ax=ax,
)

cbar.set_label(
    r"$\Delta R_{\mathrm{instr}}^{\mathrm{density}}$ "
    r"(VLA $-$ Base)"
)

fig.tight_layout()

fig.savefig(
    FIG_DIR
    / "05_vla_minus_base_normalized_instruction_heatmap.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR
    / "05_vla_minus_base_normalized_instruction_heatmap.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Frozen behavioral predictions
# ============================================================

def load_jsonl(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def top_tie(x):
    """
    Detect exact top-score ties if candidate scores are stored.
    """
    candidates = x.get(
        "candidate_scores",
        []
    )

    scores = []

    for c in candidates:

        if "yes_minus_no" in c:
            scores.append(
                float(c["yes_minus_no"])
            )

        elif "score" in c:
            scores.append(
                float(c["score"])
            )

    if not scores:
        return False

    top = max(scores)

    return (
        sum(
            score == top
            for score in scores
        )
        > 1
    )


# ============================================================
# Figure 6
# Frozen Base -> VLA transitions
# ============================================================

if (
    BASE_FROZEN_PATH.exists()
    and VLA_FROZEN_PATH.exists()
):

    base_frozen = load_jsonl(
        BASE_FROZEN_PATH
    )

    vla_frozen = load_jsonl(
        VLA_FROZEN_PATH
    )

    frozen_base = {
        (x["label"], x["level"]): x
        for x in base_frozen
    }

    frozen_vla = {
        (x["label"], x["level"]): x
        for x in vla_frozen
    }

    base_attention = (
        summary[
            summary["model"] == "base"
        ]
        .set_index(
            ["label", "level"]
        )
    )

    vla_attention = (
        summary[
            summary["model"] == "vla"
        ]
        .set_index(
            ["label", "level"]
        )
    )

    rows = []

    common_keys = sorted(
        set(frozen_base)
        & set(frozen_vla)
    )

    for key in common_keys:

        bpred = frozen_base[key]
        vpred = frozen_vla[key]

        if top_tie(bpred):
            transition = "BaseTie_to_VLA"

        elif (
            bpred["correct"]
            and vpred["correct"]
        ):
            transition = "BaseCorrect_VLACorrect"

        elif (
            bpred["correct"]
            and not vpred["correct"]
        ):
            transition = "BaseCorrect_VLAWrong"

        elif (
            not bpred["correct"]
            and vpred["correct"]
        ):
            transition = "BaseWrong_VLACorrect"

        else:
            transition = "BaseWrong_VLAWrong"

        b = base_attention.loc[key]
        v = vla_attention.loc[key]

        b_density_share = (
            b["gold_late_instruction_density"]
            /
            (
                b["gold_late_instruction_density"]
                + b["gold_late_candidate_density"]
            )
        )

        v_density_share = (
            v["gold_late_instruction_density"]
            /
            (
                v["gold_late_instruction_density"]
                + v["gold_late_candidate_density"]
            )
        )

        rows.append(
            {
                "transition":
                    transition,

                "delta_instruction_density":
                    (
                        v[
                            "gold_late_instruction_density"
                        ]
                        -
                        b[
                            "gold_late_instruction_density"
                        ]
                    ),

                "delta_candidate_density":
                    (
                        v[
                            "gold_late_candidate_density"
                        ]
                        -
                        b[
                            "gold_late_candidate_density"
                        ]
                    ),

                "delta_density_share":
                    (
                        v_density_share
                        - b_density_share
                    ),
            }
        )

    transitions = pd.DataFrame(
        rows
    )

    order = [
        "BaseCorrect_VLACorrect",
        "BaseCorrect_VLAWrong",
        "BaseWrong_VLACorrect",
        "BaseWrong_VLAWrong",
        "BaseTie_to_VLA",
    ]

    transition_mean = (
        transitions
        .groupby(
            "transition",
            as_index=False,
        )
        .agg(
            delta_instruction_density=(
                "delta_instruction_density",
                "mean",
            ),
            delta_candidate_density=(
                "delta_candidate_density",
                "mean",
            ),
            delta_density_share=(
                "delta_density_share",
                "mean",
            ),
            n=(
                "transition",
                "size",
            ),
        )
    )

    transition_mean[
        "transition"
    ] = pd.Categorical(
        transition_mean["transition"],
        categories=order,
        ordered=True,
    )

    transition_mean = (
        transition_mean
        .sort_values("transition")
        .dropna(
            subset=["transition"]
        )
    )

    x = np.arange(
        len(transition_mean)
    )

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(9.5, 4.8)
    )

    ax.bar(
        x - width,
        transition_mean[
            "delta_instruction_density"
        ],
        width,
        label=r"$\Delta$ instruction density",
    )

    ax.bar(
        x,
        transition_mean[
            "delta_candidate_density"
        ],
        width,
        label=r"$\Delta$ candidate density",
    )

    ax.bar(
        x + width,
        transition_mean[
            "delta_density_share"
        ],
        width,
        label=r"$\Delta$ normalized instruction share",
    )

    labels = []

    for _, row in (
        transition_mean.iterrows()
    ):

        labels.append(
            f"{row['transition']}\n"
            f"(n={int(row['n'])})"
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=10,
        ha="right",
    )

    ax.axhline(
        0,
        linewidth=1,
    )

    ax.set_ylabel("VLA − Base")

    ax.set_title(
        "NLU attention redistribution by frozen behavioral transition"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.legend(
        frameon=False,
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR
        / "06_frozen_behavior_transition_attention_change.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        FIG_DIR
        / "06_frozen_behavior_transition_attention_change.png",
        bbox_inches="tight",
    )

    plt.close(fig)

    print()
    print("Frozen transition counts:")
    print(
        transitions[
            "transition"
        ]
        .value_counts()
    )

else:
    print()
    print(
        "Frozen NLU prediction files were not found; "
        "transition plot skipped."
    )


# ============================================================
# Numerical summary
# ============================================================

print()
print("=" * 80)
print(
    "LATE-LAYER NORMALIZED INSTRUCTION SHARE"
)
print("=" * 80)

print(
    complexity.to_string(
        index=False
    )
)

print()
print("Figures:")
print(FIG_DIR)

for path in sorted(
    FIG_DIR.glob("*.pdf")
):
    print(" ", path.name)
