from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]

RESULT_DIR = REPO_ROOT / "outputs/task3/attention_vlu"

FIG_DIR = (
    RESULT_DIR
    / "figures"
)

FIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LAYERS_PATH = (
    RESULT_DIR
    / "all_layers.csv"
)

PAIRED_PATH = (
    RESULT_DIR
    / "base_vla_paired.csv"
)

SUMMARY_PATH = (
    RESULT_DIR
    / "all_summary.csv"
)


# ============================================================
# Load
# ============================================================

layers = pd.read_csv(
    LAYERS_PATH
)

paired = pd.read_csv(
    PAIRED_PATH
)

summary = pd.read_csv(
    SUMMARY_PATH
)

LEVELS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
]

MODELS = [
    "base",
    "vla",
]


# ============================================================
# Global plotting setup
# ============================================================

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


# ============================================================
# Figure 1
# Layer-wise instruction and image attention
# ============================================================

gold = layers[
    layers["source"] == "gold"
].copy()

layer_mean = (
    gold
    .groupby(
        [
            "model",
            "layer",
        ],
        as_index=False,
    )
    .agg(
        text_mass=(
            "text_mass",
            "mean",
        ),
        image_mass=(
            "image_mass",
            "mean",
        ),
    )
)


fig, ax = plt.subplots(
    figsize=(8.5, 4.8)
)

for model in MODELS:

    d = layer_mean[
        layer_mean["model"]
        == model
    ]

    ax.plot(
        d["layer"],
        d["text_mass"],
        marker="o",
        markersize=3,
        linewidth=1.8,
        label=(
            f"{model.upper()} — Instruction"
        ),
    )

    ax.plot(
        d["layer"],
        d["image_mass"],
        marker="s",
        markersize=3,
        linewidth=1.8,
        linestyle="--",
        label=(
            f"{model.upper()} — Image"
        ),
    )


ax.set_xlabel(
    "Transformer layer"
)

ax.set_ylabel(
    "Decision-position attention mass"
)

ax.set_title(
    "Instruction and image attention across transformer layers"
)

ax.set_xticks(
    range(
        int(layer_mean["layer"].min()),
        int(layer_mean["layer"].max()) + 1,
        2,
    )
)

ax.grid(
    alpha=0.25
)

ax.legend(
    frameon=False,
    ncol=2,
)

fig.tight_layout()

fig.savefig(
    FIG_DIR
    / "01_layerwise_text_image_attention.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR
    / "01_layerwise_text_image_attention.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 2
# Modality balance across layers
#
# R_text = A_text / (A_text + A_image)
# ============================================================

share_mean = (
    gold
    .groupby(
        [
            "model",
            "layer",
        ],
        as_index=False,
    )
    ["text_mass_share"]
    .mean()
)


fig, ax = plt.subplots(
    figsize=(8.0, 4.5)
)

for model in MODELS:

    d = share_mean[
        share_mean["model"]
        == model
    ]

    ax.plot(
        d["layer"],
        d["text_mass_share"],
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

ax.set_xlabel(
    "Transformer layer"
)

ax.set_ylabel(
    r"Instruction share $R_{\mathrm{text}}$"
)

ax.set_ylim(
    0,
    1,
)

ax.set_title(
    "Instruction–image modality balance"
)

ax.grid(
    alpha=0.25
)

ax.legend(
    frameon=False
)

fig.tight_layout()

fig.savefig(
    FIG_DIR
    / "02_layerwise_instruction_share.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR
    / "02_layerwise_instruction_share.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 3
# Linguistic complexity L1--L5
#
# Use late-layer gold-image attention.
# ============================================================

complexity = (
    summary
    .groupby(
        [
            "model",
            "level",
        ],
        as_index=False,
    )
    .agg(
        late_text=(
            "gold_late_text_mass",
            "mean",
        ),
        late_image=(
            "gold_late_image_mass",
            "mean",
        ),
        late_text_share=(
            "gold_late_text_mass_share",
            "mean",
        ),
    )
)


fig, ax = plt.subplots(
    figsize=(7.3, 4.5)
)

for model in MODELS:

    d = (
        complexity[
            complexity["model"]
            == model
        ]
        .set_index("level")
        .loc[LEVELS]
        .reset_index()
    )

    ax.plot(
        LEVELS,
        d["late_text_share"],
        marker="o",
        markersize=6,
        linewidth=2,
        label=model.upper(),
    )


ax.set_xlabel(
    "Linguistic complexity"
)

ax.set_ylabel(
    r"Late-layer instruction share $R_{\mathrm{text}}$"
)

ax.set_ylim(
    0,
    0.8,
)

ax.set_title(
    "Instruction reliance increases with linguistic complexity"
)

ax.grid(
    alpha=0.25
)

ax.legend(
    frameon=False
)

fig.tight_layout()

fig.savefig(
    FIG_DIR
    / "03_complexity_instruction_share.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR
    / "03_complexity_instruction_share.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 4
# Direct Base -> VLA late-layer changes
# by behavioral transition
# ============================================================

transition_order = [
    "BaseCorrect_VLAWrong",
    "BaseWrong_VLACorrect",
    "BaseWrong_VLAWrong",
    "BaseTie_to_VLA",
]

transition_labels = {
    "BaseCorrect_VLAWrong":
        r"Base $\checkmark$ $\rightarrow$ VLA $\times$",

    "BaseWrong_VLACorrect":
        r"Base $\times$ $\rightarrow$ VLA $\checkmark$",

    "BaseWrong_VLAWrong":
        r"Base $\times$ $\rightarrow$ VLA $\times$",

    "BaseTie_to_VLA":
        "Base tie",
}


transition_mean = (
    paired
    .groupby(
        "transition",
        as_index=False,
    )
    .agg(
        delta_text=(
            "delta_late_text_mass",
            "mean",
        ),
        delta_image=(
            "delta_late_image_mass",
            "mean",
        ),
        delta_share=(
            "delta_late_text_mass_share",
            "mean",
        ),
        n=(
            "label",
            "count",
        ),
    )
)


transition_mean = (
    transition_mean
    .set_index("transition")
    .loc[
        [
            x
            for x in transition_order
            if x in transition_mean[
                "transition"
            ].values
        ]
    ]
    .reset_index()
)


x = np.arange(
    len(transition_mean)
)

width = 0.25


fig, ax = plt.subplots(
    figsize=(9.0, 4.8)
)

ax.bar(
    x - width,
    transition_mean[
        "delta_text"
    ],
    width,
    label=r"$\Delta$ Instruction attention",
)

ax.bar(
    x,
    transition_mean[
        "delta_image"
    ],
    width,
    label=r"$\Delta$ Image attention",
)

ax.bar(
    x + width,
    transition_mean[
        "delta_share"
    ],
    width,
    label=r"$\Delta$ Instruction share",
)


labels = []

for _, row in (
    transition_mean.iterrows()
):

    name = transition_labels[
        row["transition"]
    ]

    labels.append(
        f"{name}\n(n={int(row['n'])})"
    )


ax.set_xticks(
    x
)

ax.set_xticklabels(
    labels
)

ax.axhline(
    0,
    linewidth=1,
)

ax.set_ylabel(
    "VLA − Base"
)

ax.set_title(
    "Attention redistribution by behavioral transition"
)

ax.grid(
    axis="y",
    alpha=0.25
)

ax.legend(
    frameon=False,
    ncol=3,
)

fig.tight_layout()

fig.savefig(
    FIG_DIR
    / "04_behavior_transition_attention_change.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR
    / "04_behavior_transition_attention_change.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 5
# L1--L5 × layer heatmap:
# instruction share for each model
# ============================================================

for model in MODELS:

    d = gold[
        gold["model"]
        == model
    ]

    table = (
        d
        .groupby(
            [
                "level",
                "layer",
            ]
        )
        ["text_mass_share"]
        .mean()
        .unstack("layer")
        .loc[LEVELS]
    )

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
        range(
            len(LEVELS)
        )
    )

    ax.set_yticklabels(
        LEVELS
    )

    layers_available = (
        table.columns.tolist()
    )

    tick_positions = list(
        range(
            0,
            len(layers_available),
            2,
        )
    )

    ax.set_xticks(
        tick_positions
    )

    ax.set_xticklabels(
        [
            layers_available[i]
            for i in tick_positions
        ]
    )

    ax.set_xlabel(
        "Transformer layer"
    )

    ax.set_ylabel(
        "Linguistic complexity"
    )

    ax.set_title(
        f"{model.upper()} instruction-share heatmap"
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
    )

    cbar.set_label(
        r"Instruction share $R_{\mathrm{text}}$"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR
        / f"05_{model}_complexity_layer_heatmap.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        FIG_DIR
        / f"05_{model}_complexity_layer_heatmap.png",
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Figure 6
# Difference heatmap: VLA - Base
# ============================================================

heatmaps = {}

for model in MODELS:

    heatmaps[model] = (
        gold[
            gold["model"]
            == model
        ]
        .groupby(
            [
                "level",
                "layer",
            ]
        )
        ["text_mass_share"]
        .mean()
        .unstack("layer")
        .loc[LEVELS]
    )


delta = (
    heatmaps["vla"]
    - heatmaps["base"]
)


limit = max(
    abs(
        float(
            delta.values.min()
        )
    ),
    abs(
        float(
            delta.values.max()
        )
    ),
)


fig, ax = plt.subplots(
    figsize=(10.0, 3.4)
)

im = ax.imshow(
    delta.values,
    aspect="auto",
    interpolation="nearest",
    vmin=-limit,
    vmax=limit,
    cmap="coolwarm",
)

ax.set_yticks(
    range(
        len(LEVELS)
    )
)

ax.set_yticklabels(
    LEVELS
)

layers_available = (
    delta.columns.tolist()
)

tick_positions = list(
    range(
        0,
        len(layers_available),
        2,
    )
)

ax.set_xticks(
    tick_positions
)

ax.set_xticklabels(
    [
        layers_available[i]
        for i in tick_positions
    ]
)

ax.set_xlabel(
    "Transformer layer"
)

ax.set_ylabel(
    "Linguistic complexity"
)

ax.set_title(
    r"Change in instruction share after VLA fine-tuning"
)

cbar = fig.colorbar(
    im,
    ax=ax,
)

cbar.set_label(
    r"$\Delta R_{\mathrm{text}}$ (VLA $-$ Base)"
)

fig.tight_layout()

fig.savefig(
    FIG_DIR
    / "06_vla_minus_base_instruction_share_heatmap.pdf",
    bbox_inches="tight",
)

fig.savefig(
    FIG_DIR
    / "06_vla_minus_base_instruction_share_heatmap.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Print numerical complexity table
# ============================================================

print()
print("=" * 90)
print("LATE-LAYER COMPLEXITY SUMMARY")
print("=" * 90)

print(
    complexity.to_string(
        index=False
    )
)

print()
print(
    "Figures written to:"
)

print(
    FIG_DIR
)

for path in sorted(
    FIG_DIR.glob("*.pdf")
):
    print(
        " ",
        path.name,
    )
