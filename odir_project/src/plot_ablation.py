"""
Figures 6, 10, 11: training dynamics, the loss/architecture ablation, and the
patient-level-vs-leaky split sensitivity study. Run only after train.py has
been run for every configuration listed in RUNS / LEAKAGE_RUNS below.

Run: python3 src/plot_ablation.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS_DIR, FIG_DIR
from viz_style import set_pub_style, style_ax, TEXT_SECONDARY, TEXT_PRIMARY

set_pub_style()

# run_name -> display label, in a fixed, meaningful order (weakest -> proposed)
RUNS = [
    ("monocular_bce", "Monocular\n(baseline)", "#52514e"),
    ("bilateral_concat_bce", "Bilateral\nConcat", "#86b6ef"),
    ("bicaxnet_bce", "BiCA-XNet\n+BCE", "#6da7ec"),
    ("bicaxnet_focal", "BiCA-XNet\n+Focal", "#eda100"),
    ("bicaxnet_cbfocal", "BiCA-XNet\n+CB-Focal", "#eb6834"),
    ("bicaxnet_asl", "BiCA-XNet\n+ASL", "#1baf7a"),
    ("bicaxnet_asl_ceas", "BiCA-XNet+ASL\n+CEAS (proposed)", "#2a78d6"),
]

LEAKAGE_RUNS = [
    ("monocular_bce", "Patient-level split\n(leakage-free, ours)", "#2a78d6"),
    ("monocular_bce_leaky", "Naive image-level split\n(common practice)", "#e34948"),
]


def load_history(run_name):
    p = os.path.join(RESULTS_DIR, f"{run_name}_history.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def load_test_metrics(run_name):
    p = os.path.join(RESULTS_DIR, f"{run_name}_test_metrics.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def fig6_training_curves():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    metrics = [("val_odir_score", "Validation ODIR score"),
               ("val_macro_f1", "Validation macro-F1"),
               ("train_loss", "Training loss")]
    any_data = False
    for ax, (col, title) in zip(axes, metrics):
        for run_name, label, color in RUNS:
            h = load_history(run_name)
            if h is None or col not in h:
                continue
            any_data = True
            ax.plot(h["epoch"], h[col], color=color, linewidth=1.8, label=label.replace("\n", " "))
        ax.set_xlabel("Epoch")
        ax.set_title(title, fontsize=10)
        style_ax(ax)
    if not any_data:
        print("fig6: no history files found yet, skipping")
        plt.close(fig)
        return
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle("Fig. 6 — Training dynamics across model/loss configurations", fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_training_curves.png"), bbox_inches="tight")
    plt.close(fig)


def fig10_ablation_bars():
    rows = []
    for run_name, label, color in RUNS:
        m = load_test_metrics(run_name)
        if m is None:
            continue
        rows.append({
            "run": run_name, "label": label.replace("\n", " "), "color": color,
            "ODIR score": m["official"]["odir_final_score"],
            "Macro-F1 (tuned thr.)": m["tuned_macro_f1"],
            "mAP (macro)": m["summary"]["mAP_macro"],
            "Cohen's kappa": m["official"]["kappa"],
        })
    if not rows:
        print("fig10: no test_metrics files found yet, skipping")
        return
    d = pd.DataFrame(rows)
    metric_cols = ["ODIR score", "Macro-F1 (tuned thr.)", "mAP (macro)", "Cohen's kappa"]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, col in zip(axes, metric_cols):
        bars = ax.bar(d["label"], d[col], color=d["color"], width=0.6, zorder=3)
        for b, v in zip(bars, d[col]):
            ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5, rotation=0)
        ax.set_title(col, fontsize=10)
        ax.set_ylim(0, min(1.0, d[col].max() * 1.25))
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=7.5)
        style_ax(ax)
    fig.suptitle("Fig. 10 — Ablation: architecture and loss-function choices on the held-out test set",
                 fontsize=11, y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig10_ablation_bars.png"), bbox_inches="tight")
    plt.close(fig)

    d.drop(columns=["color"]).to_csv(os.path.join(RESULTS_DIR, "ablation_summary_table.csv"), index=False)
    print(d.drop(columns=["color"]).to_string(index=False))


def fig11_leakage_sensitivity():
    rows = []
    for run_name, label, color in LEAKAGE_RUNS:
        m = load_test_metrics(run_name)
        if m is None:
            continue
        rows.append({"label": label, "color": color,
                      "ODIR score": m["official"]["odir_final_score"],
                      "AUC": m["official"]["auc"],
                      "F1": m["official"]["f1"],
                      "Kappa": m["official"]["kappa"]})
    if len(rows) < 2:
        print("fig11: need both patient-split and leaky-split runs, skipping")
        return
    d = pd.DataFrame(rows)
    metrics = ["ODIR score", "AUC", "F1", "Kappa"]

    fig, ax = plt.subplots(figsize=(7, 4.6))
    x = np.arange(len(metrics))
    w = 0.35
    for i, (_, row) in enumerate(d.iterrows()):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w, color=row["color"], label=row["label"], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Fig. 11 — Evaluation-protocol sensitivity: identical model,\n"
                 "patient-level vs. naive image-level (leaky) split", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig11_leakage_sensitivity.png"))
    plt.close(fig)

    inflation = d.iloc[1]["ODIR score"] - d.iloc[0]["ODIR score"] if d.iloc[0]["label"].startswith("Patient") else None


if __name__ == "__main__":
    fig6_training_curves()
    fig10_ablation_bars()
    fig11_leakage_sensitivity()
    print(f"Ablation figures written to {FIG_DIR}")
