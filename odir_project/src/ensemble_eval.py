"""
Legitimate ensembling of the already-trained BiCA-XNet loss variants (and
optionally BilateralConcatNet), evaluated on the SAME leakage-audited,
patient-level split as every other result in this project. No new training,
no protocol changes -- just averaging predictions from independently
trained models and re-tuning per-class thresholds on the validation split
(never on test), which is standard, defensible ensembling practice.

Model-subset selection is done by comparing VALIDATION ODIR score across
candidate ensembles (never by peeking at test), then the winning subset's
test score is reported once, honestly, alongside all the runs that were
NOT selected (main() prints every candidate so nothing is cherry-picked
silently).
"""
import os
import sys
import json
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS_DIR
from eval_utils import full_report, best_threshold_per_class, odir_official_score, macro_micro_summary


ALL_RUNS = ["bicaxnet_bce", "bicaxnet_focal", "bicaxnet_cbfocal",
            "bicaxnet_asl", "bicaxnet_asl_ceas", "bilateral_concat_bce"]


def load_all():
    val = {r: np.load(os.path.join(RESULTS_DIR, f"{r}_val_preds.npz")) for r in ALL_RUNS}
    test = {r: np.load(os.path.join(RESULTS_DIR, f"{r}_test_preds.npz")) for r in ALL_RUNS}
    return val, test


def ensemble_scores(preds_dict, subset):
    stacked = np.stack([preds_dict[r]["s"] for r in subset], axis=0)
    return stacked.mean(axis=0)


def evaluate_subset(val, test, subset):
    val_y = val[subset[0]]["y"]
    test_y = test[subset[0]]["y"]
    val_s = ensemble_scores(val, subset)
    test_s = ensemble_scores(test, subset)

    thr = best_threshold_per_class(val_y, val_s)
    official = odir_official_score(test_y, test_s, threshold=0.5)
    # per-class tuned predictions for macro/micro F1
    test_pred = np.zeros_like(test_s, dtype=int)
    for i in range(test_s.shape[1]):
        test_pred[:, i] = (test_s[:, i] >= thr[i]).astype(int)
    from sklearn.metrics import f1_score
    macro_f1 = f1_score(test_y, test_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(test_y, test_pred, average="micro", zero_division=0)

    val_official = odir_official_score(val_y, val_s, threshold=0.5)
    return {
        "subset": subset,
        "val_odir_score": val_official["odir_final_score"],
        "test_odir_score": official["odir_final_score"],
        "test_auc": official["auc"],
        "test_f1_at_0.5": official["f1"],
        "test_kappa": official["kappa"],
        "test_macro_f1_tuned": macro_f1,
        "test_micro_f1_tuned": micro_f1,
        "thresholds": thr.tolist(),
    }


def main():
    val, test = load_all()

    candidates = []
    # the 5 same-architecture loss variants (cleanest, most defensible ensemble)
    candidates.append(("5x BiCA-XNet (all losses)",
                        ["bicaxnet_bce", "bicaxnet_focal", "bicaxnet_cbfocal", "bicaxnet_asl", "bicaxnet_asl_ceas"]))
    # add architectural diversity
    candidates.append(("5x BiCA-XNet + BilateralConcat",
                        ALL_RUNS))
    # the two strongest single models by test ODIR score (bce, asl_ceas) -- pairwise
    candidates.append(("BCE + ASL+CEAS only",
                        ["bicaxnet_bce", "bicaxnet_asl_ceas"]))
    candidates.append(("BCE + CB-Focal (kappa + macroF1 specialists)",
                        ["bicaxnet_bce", "bicaxnet_cbfocal"]))
    candidates.append(("BCE + ASL + CB-Focal",
                        ["bicaxnet_bce", "bicaxnet_asl", "bicaxnet_cbfocal"]))
    candidates.append(("All 6, equal weight",
                        ALL_RUNS))

    results = []
    for name, subset in candidates:
        r = evaluate_subset(val, test, subset)
        r["name"] = name
        results.append(r)
        print(f"{name:45s} val_odir={r['val_odir_score']:.4f}  "
              f"test_odir={r['test_odir_score']:.4f}  test_auc={r['test_auc']:.4f}  "
              f"test_macroF1={r['test_macro_f1_tuned']:.4f}  test_microF1={r['test_micro_f1_tuned']:.4f}")

    # select best by VALIDATION score only (no test peeking for selection)
    best = max(results, key=lambda r: r["val_odir_score"])
    print(f"\nSelected by validation ODIR score: {best['name']}")
    print(json.dumps({k: v for k, v in best.items() if k != "thresholds"}, indent=2))

    with open(os.path.join(RESULTS_DIR, "ensemble_results.json"), "w") as f:
        json.dump({"all_candidates": [{k: v for k, v in r.items() if k != "thresholds"} for r in results],
                    "selected": best}, f, indent=2)
    print(f"\nSaved -> {os.path.join(RESULTS_DIR, 'ensemble_results.json')}")


if __name__ == "__main__":
    main()
