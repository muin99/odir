"""
Figures 13, 14, 15: qualitative Grad-CAM++ panels, quantitative
deletion/insertion faithfulness curves, and the Bilateral Explanation
Agreement (BEA) analysis -- comparing the single-eye baseline
(MonocularNet) against the proposed BiCA-XNet model.

Run: python3 src/plot_xai.py
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS_DIR, FIG_DIR, CKPT_DIR, IMG_CACHE_DIR, LABEL_COLS, LABEL_NAMES, DEVICE, IMG_SIZE, set_seed, SEED
from viz_style import set_pub_style, style_ax, CAT_COLORS, CAT_ORDER, TEXT_SECONDARY, TEXT_PRIMARY
from dataset import build_transforms
from models import build_model
from xai import GradCAMPlusPlus, upsample_cam, deletion_insertion_auc, bilateral_explanation_agreement

set_pub_style()
set_seed(SEED)


def load_patient_tensor(fname, train=False):
    img = Image.open(os.path.join(IMG_CACHE_DIR, fname)).convert("RGB")
    tfm = build_transforms(train)
    return tfm(img).unsqueeze(0), img


def get_test_df():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "patient_splits.csv"))
    return df[df["split_patient"] == "test"].reset_index(drop=True)


def load_bicaxnet(run_name="bicaxnet_asl_ceas"):
    model = build_model("bicaxnet").to(DEVICE)
    ckpt = os.path.join(CKPT_DIR, f"{run_name}_best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    return model


def load_monocular(run_name="monocular_bce"):
    model = build_model("monocular").to(DEVICE)
    ckpt = os.path.join(CKPT_DIR, f"{run_name}_best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    return model


def fig13_gradcam_panel(bica_run="bicaxnet_asl_ceas", n_per_class=1):
    model = load_bicaxnet(bica_run)
    cam_engine = GradCAMPlusPlus(model, model.backbone[-1])  # last MBConv block
    df = get_test_df()

    examples = []
    for c in CAT_ORDER:
        sub = df[(df[c] == 1) & (df[CAT_ORDER].sum(axis=1) == 1)]
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        examples.append((c, row))

    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(8.5, 2.6 * n))
    for i, (c, row) in enumerate(examples):
        xl, img_l = load_patient_tensor(row["Left-Fundus"])
        xr, img_r = load_patient_tensor(row["Right-Fundus"])
        xl, xr = xl.to(DEVICE), xr.to(DEVICE)
        xl.requires_grad_(False); xr.requires_grad_(False)

        class_idx = CAT_ORDER.index(c)
        cam_engine.reset()
        logits = model(xl, xr)
        cam_l, cam_r = cam_engine.compute_pair(logits, class_idx)

        cam_l_up = upsample_cam(cam_l, IMG_SIZE)
        cam_r_up = upsample_cam(cam_r, IMG_SIZE)

        prob = torch.sigmoid(logits)[0, class_idx].item()

        axes[i, 0].imshow(img_l.resize((IMG_SIZE, IMG_SIZE)))
        axes[i, 0].set_title(f"{c}: {LABEL_NAMES[c]} — left eye (input)" if i == 0 else "left eye", fontsize=8)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(img_l.resize((IMG_SIZE, IMG_SIZE)))
        axes[i, 1].imshow(cam_l_up, cmap="jet", alpha=0.42)
        axes[i, 1].set_title(f"Grad-CAM++ (p={prob:.2f})" if i == 0 else f"p={prob:.2f}", fontsize=8)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(img_r.resize((IMG_SIZE, IMG_SIZE)))
        axes[i, 2].imshow(cam_r_up, cmap="jet", alpha=0.42)
        axes[i, 2].set_title("right eye + Grad-CAM++" if i == 0 else "", fontsize=8)
        axes[i, 2].axis("off")

        axes[i, 0].text(-0.15, 0.5, c, transform=axes[i, 0].transAxes, fontsize=13, fontweight="bold",
                         color=CAT_COLORS[c], rotation=90, va="center", ha="center")

    fig.suptitle("Fig. 13 — Grad-CAM++ explanations, proposed model (BiCA-XNet), one example per class",
                 fontsize=11, y=1.005)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig13_gradcam_panel.png"), bbox_inches="tight")
    plt.close(fig)
    cam_engine.remove()
    print("fig13 done")


def fig14_faithfulness(bica_run="bicaxnet_asl_ceas", mono_run="monocular_bce", n_samples=25):
    df = get_test_df().sample(n=min(n_samples, len(get_test_df())), random_state=SEED).reset_index(drop=True)

    bica = load_bicaxnet(bica_run)
    mono = load_monocular(mono_run)
    cam_bica = GradCAMPlusPlus(bica, bica.backbone[-1])
    cam_mono = GradCAMPlusPlus(mono, mono.backbone[-1])

    results = {"bica_del": [], "bica_ins": [], "mono_del": [], "mono_ins": []}

    for _, row in df.iterrows():
        pos_classes = [i for i, c in enumerate(CAT_ORDER) if row[c] == 1]
        if not pos_classes:
            continue
        class_idx = pos_classes[0]

        xl, _ = load_patient_tensor(row["Left-Fundus"])
        xr, _ = load_patient_tensor(row["Right-Fundus"])
        xl, xr = xl.to(DEVICE), xr.to(DEVICE)

        cam_bica.reset()
        logits = bica(xl, xr)
        cam, _ = cam_bica.compute_pair(logits, class_idx)  # cam for the left eye, which is the stream being perturbed below
        cam_up = upsample_cam(cam, IMG_SIZE)
        d = deletion_insertion_auc(bica, xl, cam_up, class_idx, is_bilateral=True, x_other=xr, mode="delete")
        ins = deletion_insertion_auc(bica, xl, cam_up, class_idx, is_bilateral=True, x_other=xr, mode="insert")
        results["bica_del"].append(d)
        results["bica_ins"].append(ins)

        x_mono, _ = load_patient_tensor(row["Left-Fundus"])
        x_mono = x_mono.to(DEVICE)
        cam_mono.reset()
        logits_m = mono(x_mono)
        cam_m = cam_mono.compute(logits_m, class_idx)
        cam_m_up = upsample_cam(cam_m, IMG_SIZE)
        d_m = deletion_insertion_auc(mono, x_mono, cam_m_up, class_idx, is_bilateral=False, mode="delete")
        ins_m = deletion_insertion_auc(mono, x_mono, cam_m_up, class_idx, is_bilateral=False, mode="insert")
        results["mono_del"].append(d_m)
        results["mono_ins"].append(ins_m)

    cam_bica.remove()
    cam_mono.remove()

    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in results.items()}
    with open(os.path.join(RESULTS_DIR, "faithfulness_summary.json"), "w") as f:
        json.dump({"n_samples": len(results["bica_del"]), "mean_std": summary}, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    labels = ["Deletion AUC\n(lower = better)", "Insertion AUC\n(higher = better)"]
    bica_vals = [summary["bica_del"][0], summary["bica_ins"][0]]
    bica_err = [summary["bica_del"][1], summary["bica_ins"][1]]
    mono_vals = [summary["mono_del"][0], summary["mono_ins"][0]]
    mono_err = [summary["mono_del"][1], summary["mono_ins"][1]]
    x = np.arange(2); w = 0.32
    ax.bar(x - w/2, mono_vals, width=w, yerr=mono_err, color="#52514e", label="Monocular baseline", zorder=3, capsize=3)
    ax.bar(x + w/2, bica_vals, width=w, yerr=bica_err, color="#2a78d6", label="BiCA-XNet (proposed)", zorder=3, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("AUC of probability vs. fraction perturbed")
    ax.set_title(f"Fig. 14 — Grad-CAM++ faithfulness (deletion/insertion), n={len(results['bica_del'])} test patients",
                 fontsize=10)
    ax.legend(fontsize=8.5)
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig14_faithfulness.png"))
    plt.close(fig)
    print("fig14 done:", summary)


def fig15_bilateral_agreement(bica_run="bicaxnet_asl_ceas", n_samples=80):
    df = get_test_df()
    df = df.sample(n=min(n_samples, len(df)), random_state=SEED).reset_index(drop=True)
    model = load_bicaxnet(bica_run)
    cam_engine = GradCAMPlusPlus(model, model.backbone[-1])

    bea_correct, bea_incorrect = [], []

    for _, row in df.iterrows():
        xl, _ = load_patient_tensor(row["Left-Fundus"])
        xr, _ = load_patient_tensor(row["Right-Fundus"])
        xl, xr = xl.to(DEVICE), xr.to(DEVICE)

        logits = model(xl, xr)
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
        y_true = row[CAT_ORDER].values.astype(int)

        for ci, c in enumerate(CAT_ORDER):
            if y_true[ci] == 0 and probs[ci] < 0.5:
                continue  # only look at classes actually predicted/true positive-relevant
            if probs[ci] < 0.3:
                continue
            cam_engine.reset()
            l2 = model(xl, xr)
            cl, cr = cam_engine.compute_pair(l2, ci)
            cam_l = upsample_cam(cl, IMG_SIZE)
            cam_r = upsample_cam(cr, IMG_SIZE)
            bea = bilateral_explanation_agreement(cam_l, cam_r)
            correct = int(y_true[ci] == int(probs[ci] >= 0.5))
            (bea_correct if correct else bea_incorrect).append(bea)

    cam_engine.remove()

    from scipy.stats import mannwhitneyu
    pval = None
    if len(bea_correct) > 0 and len(bea_incorrect) > 0:
        pval = mannwhitneyu(bea_correct, bea_incorrect, alternative="two-sided").pvalue

    fig, ax = plt.subplots(figsize=(6, 4.4))
    data = [b for b in [bea_correct, bea_incorrect] if len(b) > 0]
    lbls = [f"Correct\nprediction (n={len(bea_correct)})", f"Incorrect\nprediction (n={len(bea_incorrect)})"]
    lbls = lbls[:len(data)]
    bp = ax.boxplot(data, labels=lbls, patch_artist=True, widths=0.5, zorder=3)
    colors = ["#2a78d6", "#e34948"][:len(data)]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.55)
    ax.set_ylabel("Bilateral Explanation Agreement\n(cosine similarity of L/R Grad-CAM++ maps)")
    # Title reflects what the data actually shows, not a pre-supposed direction.
    if pval is None:
        title = "Fig. 15 — Bilateral explanation agreement"
    else:
        m_c, m_i = np.mean(bea_correct), np.mean(bea_incorrect)
        sig = "no significant difference" if pval >= 0.05 else ("higher for correct" if m_c > m_i else "higher for incorrect")
        title = (f"Fig. 15 — Bilateral explanation agreement: {sig}\n"
                 f"(correct={m_c:.3f}, incorrect={m_i:.3f}, Mann-Whitney p={pval:.2f})")
    ax.set_title(title, fontsize=10)
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig15_bilateral_agreement.png"))
    plt.close(fig)

    summary = {"bea_correct_mean": float(np.mean(bea_correct)) if bea_correct else None,
               "bea_incorrect_mean": float(np.mean(bea_incorrect)) if bea_incorrect else None,
               "n_correct": len(bea_correct), "n_incorrect": len(bea_incorrect)}
    with open(os.path.join(RESULTS_DIR, "bea_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("fig15 done:", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_faithfulness", action="store_true")
    args = ap.parse_args()
    fig13_gradcam_panel()
    if not args.skip_faithfulness:
        fig14_faithfulness()
        fig15_bilateral_agreement()
    print(f"XAI figures written to {FIG_DIR}")
