"""
Builds the literature comparison table (paper Table 2): our results (measured,
under our leakage-free patient-level protocol) alongside numbers reported by
prior ODIR-5K papers (as published in their own papers, under their own,
often-unspecified, protocols -- explicitly NOT independently reproduced here).

Run: python3 src/make_comparison_table.py
"""
import os
import sys
import json
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS_DIR

# (method, source, AUC, F1, Kappa, ODIR-final, protocol note)
LITERATURE = [
    ("Shallow CNN", "misc. baseline (as tabulated in DKCNet paper)", 80.5, 85.0, None, None, "protocol unspecified"),
    ("EfficientNet (single-eye)", "misc. baseline", 73.0, 88.0, None, None, "protocol unspecified"),
    ("Two-input VGG-16", "Gour & Khanna 2021", 84.93, 85.57, None, None, "protocol unspecified"),
    ("Inception-v4", "misc. baseline", 88.0, 85.93, None, None, "protocol unspecified"),
    ("GCN", "graph conv. baseline", 78.16, 89.66, None, None, "protocol unspecified"),
    ("ResNet-50", "misc. baseline", 90.3, 88.6, None, None, "protocol unspecified"),
    ("ResNet-101", "misc. baseline", 93.0, 91.3, None, None, "protocol unspecified"),
    ("EfficientNet + ML-Decoder", "2024, Neural Comput & Applic", 94.0, 92.48, 68.96, None, "3-fold CV, split unspecified"),
    ("DKCNet (InceptionResNet)", "arXiv:2207.07918", 96.08, 94.28, 81.0, None, "protocol unspecified; highest self-reported score found"),
]


def main():
    rows = []
    for name, src, auc, f1, kappa, odir, note in LITERATURE:
        vals = [v for v in [auc, f1, kappa] if v is not None]
        odir_calc = round(sum(vals) / len(vals), 2) if len(vals) == 3 else odir
        rows.append({"Method": name, "Source": src, "AUC": auc, "F1": f1, "Kappa": kappa,
                      "ODIR score (est.)": odir_calc, "Note": note, "Ours": False})

    ours_path = os.path.join(RESULTS_DIR, "bicaxnet_asl_ceas_test_metrics.json")
    if os.path.exists(ours_path):
        with open(ours_path) as f:
            m = json.load(f)
        rows.append({
            "Method": "BiCA-XNet + ASL + CEAS (proposed)", "Source": "this paper",
            "AUC": round(m["official"]["auc"] * 100, 2),
            "F1": round(m["official"]["f1"] * 100, 2),
            "Kappa": round(m["official"]["kappa"] * 100, 2),
            "ODIR score (est.)": round(m["official"]["odir_final_score"] * 100, 2),
            "Note": "patient-level split, leakage-audited (Fig. 5/11)", "Ours": True,
        })
    else:
        print("NOTE: our final model's test_metrics.json not found yet -- run training first.")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "literature_comparison_table.csv")
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
