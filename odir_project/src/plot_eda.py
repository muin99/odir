"""
Dataset-description figures (Figures 1-5 of the paper): class imbalance,
label co-occurrence / multi-label cardinality, demographics, raw-vs-
preprocessed sample images, and the patient-leakage audit that motivates our
patient-level split protocol.

Run: python3 src/plot_eda.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS_DIR, FIG_DIR, LABEL_COLS, LABEL_NAMES, IMG_CACHE_DIR, RAW_TRAIN_IMG_DIR
from viz_style import set_pub_style, style_ax, CAT_COLORS, CAT_ORDER, SEQ_BLUE_CMAP, TEXT_SECONDARY, TEXT_PRIMARY

set_pub_style()
df = pd.read_csv(os.path.join(RESULTS_DIR, "patient_splits.csv"))


def fig1_class_distribution():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    counts = [df[c].sum() for c in CAT_ORDER]
    bars = ax.bar(CAT_ORDER, counts, color=[CAT_COLORS[c] for c in CAT_ORDER], width=0.62, zorder=3)
    for b, cnt in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, cnt + 15, str(cnt), ha="center", va="bottom",
                fontsize=9, color=TEXT_PRIMARY)
    ax.set_ylabel("Number of patients (of 3,500)")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_title("Fig. 1 — Class distribution shows severe imbalance\n"
                  "(Normal:Hypertensive-retinopathy ratio ≈ 11.1:1)", fontsize=10)
    style_ax(ax)
    plt.setp(ax.get_xticklabels(), fontsize=11)
    ratio = df["N"].sum() / df["H"].sum()
    ax.annotate(f"imbalance ratio N:H = {ratio:.1f}:1", xy=(0.98, 0.94), xycoords="axes fraction",
                ha="right", fontsize=8.5, color=TEXT_SECONDARY, style="italic")
    legend_txt = "  ·  ".join(f"{c}={LABEL_NAMES[c]}" for c in CAT_ORDER)
    fig.text(0.5, -0.02, legend_txt, ha="center", va="top", fontsize=7.3, color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_class_distribution.png"), bbox_inches="tight")
    plt.close(fig)


def fig2_cooccurrence():
    mat = df[CAT_ORDER].T.values.astype(float) @ df[CAT_ORDER].values.astype(float)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(mat, cmap=SEQ_BLUE_CMAP)
    ax.set_xticks(range(8)); ax.set_xticklabels(CAT_ORDER)
    ax.set_yticks(range(8)); ax.set_yticklabels(CAT_ORDER)
    for i in range(8):
        for j in range(8):
            v = int(mat[i, j])
            if v == 0:
                continue
            frac = v / mat.max()
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7.5,
                     color="white" if frac > 0.5 else TEXT_PRIMARY)
    ax.set_title("Fig. 2 — Label co-occurrence matrix\n(diagonal = class prevalence; off-diagonal = comorbidity)",
                  fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("# patients", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_cooccurrence_heatmap.png"))
    plt.close(fig)


def fig3_cardinality_and_demographics():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))

    card = df[CAT_ORDER].sum(axis=1).value_counts().sort_index()
    axes[0].bar(card.index.astype(str), card.values, color="#2a78d6", width=0.55, zorder=3)
    for i, v in zip(card.index, card.values):
        axes[0].text(i - 1, v + 20, str(v), ha="center", fontsize=8)
    axes[0].set_xlabel("# co-occurring diseases per patient")
    axes[0].set_ylabel("# patients")
    axes[0].set_title("(a) Label cardinality", fontsize=10)
    style_ax(axes[0])

    axes[1].hist(df["age"], bins=20, color="#1baf7a", zorder=3, edgecolor="white", linewidth=0.4)
    axes[1].set_xlabel("Patient age (years)")
    axes[1].set_ylabel("# patients")
    axes[1].set_title("(b) Age distribution", fontsize=10)
    style_ax(axes[1])

    sex_disease = df.groupby("sex")[CAT_ORDER].sum().T
    x = np.arange(8)
    w = 0.38
    axes[2].bar(x - w/2, sex_disease.get("Male", pd.Series(0, index=CAT_ORDER)), width=w,
                label="Male", color="#2a78d6", zorder=3)
    axes[2].bar(x + w/2, sex_disease.get("Female", pd.Series(0, index=CAT_ORDER)), width=w,
                label="Female", color="#e87ba4", zorder=3)
    axes[2].set_xticks(x); axes[2].set_xticklabels(CAT_ORDER)
    axes[2].set_ylabel("# patients")
    axes[2].set_title("(c) Disease counts by sex", fontsize=10)
    axes[2].legend(fontsize=8, loc="upper right")
    style_ax(axes[2])

    fig.suptitle("Fig. 3 — Multi-label structure and patient demographics", fontsize=10.5, y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_cardinality_demographics.png"), bbox_inches="tight")
    plt.close(fig)


def fig4_sample_grid():
    """Raw vs. CLAHE-preprocessed sample fundus images, one per class."""
    examples = {}
    for c in CAT_ORDER:
        sub = df[(df[c] == 1) & (df[CAT_ORDER].sum(axis=1) == 1)]
        if len(sub) == 0:
            sub = df[df[c] == 1]
        row = sub.iloc[0]
        examples[c] = row["Right-Fundus"] if os.path.exists(os.path.join(IMG_CACHE_DIR, row["Right-Fundus"])) else row["Left-Fundus"]

    fig, axes = plt.subplots(2, 8, figsize=(16, 4.6), gridspec_kw={"wspace": 0.06, "hspace": 0.12})
    for j, c in enumerate(CAT_ORDER):
        fname = examples[c]
        raw_path = os.path.join(RAW_TRAIN_IMG_DIR, fname)
        prep_path = os.path.join(IMG_CACHE_DIR, fname)
        if os.path.exists(raw_path):
            im = Image.open(raw_path)
            axes[0, j].imshow(im, aspect="equal")
        axes[0, j].set_title(c, fontsize=13, fontweight="bold")
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        for spine in axes[0, j].spines.values():
            spine.set_visible(False)
        if os.path.exists(prep_path):
            axes[1, j].imshow(Image.open(prep_path), aspect="equal")
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
        for spine in axes[1, j].spines.values():
            spine.set_visible(False)

    axes[0, 0].text(-0.22, 0.5, "raw", rotation=90, fontsize=10, color=TEXT_SECONDARY,
                     va="center", ha="center", transform=axes[0, 0].transAxes)
    axes[1, 0].text(-0.22, 0.5, "crop+CLAHE", rotation=90, fontsize=10, color=TEXT_SECONDARY,
                     va="center", ha="center", transform=axes[1, 0].transAxes)

    legend_txt = "   ".join(f"{c}={LABEL_NAMES[c]}" for c in CAT_ORDER)
    fig.text(0.5, 0.005, legend_txt, ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    fig.suptitle("Fig. 4 — One example fundus image per class: raw (top) vs. our preprocessing (bottom)",
                 fontsize=11, y=1.02)
    fig.tight_layout(rect=[0.02, 0.05, 1, 0.96])
    fig.savefig(os.path.join(FIG_DIR, "fig4_sample_images.png"), bbox_inches="tight")
    plt.close(fig)


def fig5_leakage_audit():
    n_cross = (df["split_leaky_left"] != df["split_leaky_right"]).sum()
    n_total = len(df)
    pct = 100 * n_cross / n_total

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    vals = [n_total - n_cross, n_cross]
    labels = ["Both eyes in\nsame fold", "Eyes split across\ntrain/val/test\n(identity leakage)"]
    colors = ["#2a78d6", "#e34948"]
    bars = ax.bar(labels, vals, color=colors, width=0.55, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 60, f"{v}\n({100*v/n_total:.1f}%)",
                 ha="center", fontsize=9)
    ax.set_ylabel("# patients (of 3,500)")
    ax.set_ylim(0, max(vals) * 1.28)
    ax.set_title(f"Fig. 5 — Naive image-level splitting leaks patient identity\n"
                 f"across folds for {pct:.1f}% of patients", fontsize=10)
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_leakage_audit.png"))
    plt.close(fig)
    return pct


if __name__ == "__main__":
    fig1_class_distribution()
    fig2_cooccurrence()
    fig3_cardinality_and_demographics()
    fig4_sample_grid()
    pct = fig5_leakage_audit()
    print(f"EDA figures written to {FIG_DIR}")
    print(f"Leakage audit: {pct:.1f}% of patients have their two eyes split across folds under naive image-level splitting.")
