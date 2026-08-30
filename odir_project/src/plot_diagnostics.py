"""
Figures 7, 8, 9, 12: per-class ROC curves, per-class Precision-Recall curves,
per-class confusion matrices, and a t-SNE map of the learned patient
embeddings -- all for the final proposed model (BiCA-XNet + ASL + CEAS) on
the held-out (patient-level, leakage-free) test set.

Run: python3 src/plot_diagnostics.py --run_name bicaxnet_asl_ceas
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, confusion_matrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS_DIR, FIG_DIR, CKPT_DIR, LABEL_COLS, LABEL_NAMES, DEVICE
from viz_style import set_pub_style, style_ax, CAT_COLORS, CAT_ORDER, SEQ_BLUE_CMAP, TEXT_SECONDARY, TEXT_PRIMARY
from dataset import ODIRBilateralDataset
from models import build_model
from eval_utils import best_threshold_per_class

set_pub_style()


def fig7_roc_curves(y, s, out_name="fig7_roc_curves.png"):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    for i, c in enumerate(CAT_ORDER):
        ax = axes[i // 4, i % 4]
        yt, ys = y[:, i], s[:, i]
        if yt.sum() == 0 or yt.sum() == len(yt):
            ax.axis("off")
            continue
        fpr, tpr, _ = roc_curve(yt, ys)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=CAT_COLORS[c], linewidth=2, zorder=3)
        ax.plot([0, 1], [0, 1], color=TEXT_SECONDARY, linewidth=1, linestyle="--", zorder=2)
        ax.fill_between(fpr, tpr, alpha=0.08, color=CAT_COLORS[c], zorder=1)
        ax.set_title(f"{c}: {LABEL_NAMES[c]}\nAUC = {roc_auc:.3f}  (n+={int(yt.sum())})", fontsize=9)
        ax.set_xlabel("False positive rate", fontsize=8)
        ax.set_ylabel("True positive rate", fontsize=8)
        ax.tick_params(labelsize=7)
        style_ax(ax)
    fig.suptitle("Fig. 7 — Per-class ROC curves, proposed model, held-out test set", fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close(fig)


def fig8_pr_curves(y, s, out_name="fig8_pr_curves.png"):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    for i, c in enumerate(CAT_ORDER):
        ax = axes[i // 4, i % 4]
        yt, ys = y[:, i], s[:, i]
        if yt.sum() == 0:
            ax.axis("off")
            continue
        prec, rec, _ = precision_recall_curve(yt, ys)
        ap = average_precision_score(yt, ys)
        base_rate = yt.mean()
        ax.plot(rec, prec, color=CAT_COLORS[c], linewidth=2, zorder=3)
        ax.axhline(base_rate, color=TEXT_SECONDARY, linewidth=1, linestyle="--", zorder=2,
                    label=f"chance ({base_rate:.2f})")
        ax.fill_between(rec, prec, alpha=0.08, color=CAT_COLORS[c], zorder=1)
        ax.set_title(f"{c}: {LABEL_NAMES[c]}\nAP = {ap:.3f}  (n+={int(yt.sum())})", fontsize=9)
        ax.set_xlabel("Recall", fontsize=8)
        ax.set_ylabel("Precision", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, loc="lower left")
        style_ax(ax)
    fig.suptitle("Fig. 8 — Per-class Precision-Recall curves, proposed model, held-out test set\n"
                 "(chance line = class prevalence; the right comparison under class imbalance)",
                 fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close(fig)


def fig9_confusion_matrices(y, s, thresholds, out_name="fig9_confusion_matrices.png"):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for i, c in enumerate(CAT_ORDER):
        ax = axes[i // 4, i % 4]
        yp = (s[:, i] >= thresholds[i]).astype(int)
        cm = confusion_matrix(y[:, i], yp, labels=[0, 1])
        im = ax.imshow(cm, cmap=SEQ_BLUE_CMAP)
        for r in range(2):
            for cc in range(2):
                frac = cm[r, cc] / max(cm.max(), 1)
                ax.text(cc, r, str(cm[r, cc]), ha="center", va="center", fontsize=11,
                         color="white" if frac > 0.5 else TEXT_PRIMARY)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0", "True 1"], fontsize=8)
        prec = cm[1, 1] / max(cm[1, 1] + cm[0, 1], 1)
        rec = cm[1, 1] / max(cm[1, 1] + cm[1, 0], 1)
        ax.set_title(f"{c}: {LABEL_NAMES[c]}\nP={prec:.2f} R={rec:.2f} thr={thresholds[i]:.2f}", fontsize=8.6)
    fig.suptitle("Fig. 9 — Per-class confusion matrices at validation-tuned thresholds\n(held-out test set)",
                 fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def compute_embeddings(model, loader):
    model.eval()
    embeds, labels = [], []
    for xl, xr, y, pid in loader:
        xl, xr = xl.to(DEVICE), xr.to(DEVICE)
        _, z = model(xl, xr, return_embed=True)
        embeds.append(z.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(embeds), np.concatenate(labels)


def fig12_tsne(run_name):
    ckpt_path = os.path.join(CKPT_DIR, f"{run_name}_best.pt")
    if not os.path.exists(ckpt_path):
        print("fig12: checkpoint not found, skipping")
        return
    df = pd.read_csv(os.path.join(RESULTS_DIR, "patient_splits.csv"))
    test_df = df[df["split_patient"] == "test"].reset_index(drop=True)
    ds = ODIRBilateralDataset(test_df, train=False)
    ld = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_model("bicaxnet").to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))

    z, y = compute_embeddings(model, ld)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca")
    z2 = tsne.fit_transform(z)

    primary = np.where(y.sum(axis=1) == 1, y.argmax(axis=1), -1)  # -1 = multi-label patient

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, c in enumerate(CAT_ORDER):
        mask = primary == i
        if mask.sum() == 0:
            continue
        ax.scatter(z2[mask, 0], z2[mask, 1], s=16, color=CAT_COLORS[c], label=c, alpha=0.75, linewidths=0)
    multi = primary == -1
    ax.scatter(z2[multi, 0], z2[multi, 1], s=22, facecolors="none", edgecolors=TEXT_PRIMARY,
                linewidths=0.8, label="multi-label", alpha=0.8)
    ax.set_title("Fig. 12 — t-SNE of learned patient embeddings (proposed model)\nheld-out test set",
                 fontsize=10.5)
    ax.legend(fontsize=7.5, loc="upper right", ncol=2)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig12_tsne_embeddings.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="bicaxnet_asl_ceas")
    args = ap.parse_args()

    pred_path = os.path.join(RESULTS_DIR, f"{args.run_name}_test_preds.npz")
    val_path = os.path.join(RESULTS_DIR, f"{args.run_name}_val_preds.npz")
    if not os.path.exists(pred_path):
        print(f"predictions for {args.run_name} not found, skipping diagnostics")
        return
    d = np.load(pred_path)
    y, s = d["y"], d["s"]
    dv = np.load(val_path)
    thresholds = best_threshold_per_class(dv["y"], dv["s"])

    fig7_roc_curves(y, s)
    fig8_pr_curves(y, s)
    fig9_confusion_matrices(y, s, thresholds)
    fig12_tsne(args.run_name)
    print(f"Diagnostic figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
