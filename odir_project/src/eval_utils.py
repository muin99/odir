"""
Evaluation metrics.

`odir_official_score` reproduces the official ODIR-2019 Grand Challenge
scoring protocol used by essentially every paper we compare against
(DKCNet, BFENet, DMS-Net, EfficientNet+ML-Decoder, ...): flatten predictions
and targets across all (sample, class) pairs, then compute
  - AUC   on the flattened continuous scores,
  - F1    on the flattened scores thresholded at 0.5,
  - Kappa (Cohen's kappa) on the flattened scores thresholded at 0.5,
and report their mean as the single "ODIR final score". We report this
alongside more diagnostic, imbalance-aware metrics (per-class AUC/AP, macro-F1,
mAP) because the flattened/micro-averaged official score is dominated by
frequent classes and can look deceptively high while rare classes are
predicted poorly -- exactly the class-imbalance blind spot this paper
targets.
"""
import numpy as np
from sklearn.metrics import (roc_auc_score, f1_score, cohen_kappa_score,
                              average_precision_score, precision_score,
                              recall_score, confusion_matrix)

from config import LABEL_COLS


def odir_official_score(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    yt = y_true.flatten()
    ys = y_score.flatten()
    yp = (ys >= threshold).astype(int)
    auc = roc_auc_score(yt, ys)
    f1 = f1_score(yt, yp)
    kappa = cohen_kappa_score(yt, yp)
    final = (auc + f1 + kappa) / 3.0
    return {"auc": auc, "f1": f1, "kappa": kappa, "odir_final_score": final}


def per_class_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    out = {}
    for i, c in enumerate(LABEL_COLS):
        yt = y_true[:, i]
        ys = y_score[:, i]
        yp = (ys >= threshold).astype(int)
        row = {}
        if yt.sum() > 0 and yt.sum() < len(yt):
            row["auc"] = roc_auc_score(yt, ys)
        else:
            row["auc"] = float("nan")
        row["ap"] = average_precision_score(yt, ys) if yt.sum() > 0 else float("nan")
        row["f1"] = f1_score(yt, yp, zero_division=0)
        row["precision"] = precision_score(yt, yp, zero_division=0)
        row["recall"] = recall_score(yt, yp, zero_division=0)
        row["support"] = int(yt.sum())
        out[c] = row
    return out


def macro_micro_summary(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    yp = (y_score >= threshold).astype(int)
    return {
        "macro_f1": f1_score(y_true, yp, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, yp, average="micro", zero_division=0),
        "weighted_f1": f1_score(y_true, yp, average="weighted", zero_division=0),
        "mAP_macro": np.nanmean([average_precision_score(y_true[:, i], y_score[:, i])
                                   if y_true[:, i].sum() > 0 else np.nan
                                   for i in range(y_true.shape[1])]),
        "mean_auc_macro": np.nanmean([
            roc_auc_score(y_true[:, i], y_score[:, i])
            if 0 < y_true[:, i].sum() < len(y_true) else np.nan
            for i in range(y_true.shape[1])
        ]),
    }


def full_report(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    report = {}
    report["official"] = odir_official_score(y_true, y_score, threshold)
    report["summary"] = macro_micro_summary(y_true, y_score, threshold)
    report["per_class"] = per_class_metrics(y_true, y_score, threshold)
    return report


def best_threshold_per_class(y_true: np.ndarray, y_score: np.ndarray, grid=None) -> np.ndarray:
    """Sweep thresholds on a validation set to maximise per-class F1 (used
    instead of a blanket 0.5 cut, standard practice for imbalanced
    multi-label problems)."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)
    n_classes = y_true.shape[1]
    best = np.full(n_classes, 0.5)
    for i in range(n_classes):
        yt = y_true[:, i]
        if yt.sum() == 0:
            continue
        best_f1, best_t = -1, 0.5
        for t in grid:
            f1 = f1_score(yt, (y_score[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        best[i] = best_t
    return best
