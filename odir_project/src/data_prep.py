"""
Build the patient-level ODIR-5K dataframe and produce two kinds of splits:

1. `patient` split (our recommended, leakage-free protocol): split at the
   PATIENT level using multi-label iterative stratification, so both eyes of
   a given patient always fall in the same fold. This is the scientifically
   correct protocol because the two eyes of one person are highly correlated
   (shared genetics, shared systemic disease, shared imaging session) -- if a
   left eye lands in train and the right eye of the SAME patient lands in
   test, the model can partly "recognise the patient" rather than the
   disease, inflating test metrics.

2. `leaky` split: the two eye-images of a patient are pooled into one bag of
   7000 images and split at the IMAGE level (as the vast majority of public
   ODIR-5K notebooks/Kaggle kernels do). We deliberately reproduce this
   common mistake so we can quantify, empirically, how much it inflates
   reported performance (see Fig. "leakage_sensitivity"). This is one of the
   paper's contributions: a reproducibility / evaluation-protocol audit.

Run: python3 src/data_prep.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import RAW_XLSX, LABEL_COLS, RESULTS_DIR, SEED, set_seed

set_seed(SEED)


def build_patient_df() -> pd.DataFrame:
    df = pd.read_excel(RAW_XLSX)
    df = df.rename(columns={"Patient Age": "age", "Patient Sex": "sex"})
    df["patient_id"] = df["ID"].astype(int)
    for c in LABEL_COLS:
        df[c] = df[c].astype(int)
    df["n_labels"] = df[LABEL_COLS].sum(axis=1)
    # sanity: every patient must have at least one positive label
    assert (df["n_labels"] >= 1).all(), "found a patient with no label at all"
    return df[["patient_id", "age", "sex", "Left-Fundus", "Right-Fundus",
               "Left-Diagnostic Keywords", "Right-Diagnostic Keywords",
               "n_labels", *LABEL_COLS]]


def patient_level_stratified_split(df: pd.DataFrame, seed: int = SEED):
    """70/10/20 train/val/test, multi-label iterative stratification at the
    PATIENT level (leakage-free: both eyes of a patient stay together)."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    X = df["patient_id"].values.reshape(-1, 1)
    Y = df[LABEL_COLS].values

    msss1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    trainval_idx, test_idx = next(msss1.split(X, Y))

    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    Y_trainval = df_trainval[LABEL_COLS].values
    X_trainval = df_trainval["patient_id"].values.reshape(-1, 1)

    # 10% of the ORIGINAL set as val -> 0.125 of trainval (0.125*0.8=0.10)
    msss2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=seed)
    train_idx, val_idx = next(msss2.split(X_trainval, Y_trainval))

    train_ids = set(df_trainval.iloc[train_idx]["patient_id"])
    val_ids = set(df_trainval.iloc[val_idx]["patient_id"])
    test_ids = set(df.iloc[test_idx]["patient_id"])

    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)

    split = pd.Series("train", index=df["patient_id"])
    split.loc[list(val_ids)] = "val"
    split.loc[list(test_ids)] = "test"
    return split.reindex(df["patient_id"]).values


def leaky_image_level_split(df: pd.DataFrame, seed: int = SEED):
    """Reproduces the common (incorrect) practice: explode to one row per eye
    image and split those 7000 rows at random (stratified by that single
    image's own label vector), ignoring patient identity. Two images from the
    same patient can therefore land in different folds. Returns a dict
    patient_id -> {'left': split_name, 'right': split_name} which may differ
    per eye."""
    rng = np.random.RandomState(seed)
    rows = []
    for _, r in df.iterrows():
        for side in ["Left", "Right"]:
            rows.append({"patient_id": r["patient_id"], "side": side.lower(),
                         **{c: r[c] for c in LABEL_COLS}})
    img_df = pd.DataFrame(rows)
    n = len(img_df)
    idx = rng.permutation(n)
    n_test = int(0.20 * n)
    n_val = int(0.10 * n)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]
    assign = np.array(["train"] * n, dtype=object)
    assign[val_idx] = "val"
    assign[test_idx] = "test"
    img_df["split"] = assign
    pivot = img_df.pivot(index="patient_id", columns="side", values="split")
    return pivot.reindex(df["patient_id"]).to_dict(orient="index")


def main():
    df = build_patient_df()
    print(f"Patients: {len(df)}")
    print(df[LABEL_COLS].sum().to_string())

    df["split_patient"] = patient_level_stratified_split(df)
    leaky = leaky_image_level_split(df)
    df["split_leaky_left"] = df["patient_id"].map(lambda pid: leaky[pid]["left"])
    df["split_leaky_right"] = df["patient_id"].map(lambda pid: leaky[pid]["right"])

    n_cross = ((df["split_leaky_left"] != df["split_leaky_right"])).sum()
    print(f"\nPatients whose two eyes land in DIFFERENT folds under the naive "
          f"image-level split: {n_cross} / {len(df)} ({100*n_cross/len(df):.1f}%)")

    for name in ["split_patient"]:
        print(f"\n--- {name} distribution ---")
        print(df[name].value_counts())
        for split_name in ["train", "val", "test"]:
            sub = df[df[name] == split_name]
            print(f"  {split_name}: n={len(sub)}, per-class pos:",
                  {c: int(sub[c].sum()) for c in LABEL_COLS})

    out_path = os.path.join(RESULTS_DIR, "patient_splits.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
