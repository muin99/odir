"""
Test-time augmentation (horizontal flip, matching the flip already used as a
TRAINING augmentation -- see dataset.py build_transforms -- so this does not
introduce any distribution the models weren't already trained under) on top
of the validation-selected model ensemble. Legitimate, standard technique:
average each model's predictions over {original, flipped} views before
ensembling across models. No new training, same leakage-audited patient-
level split, same val-only model/weight selection as ensemble_eval.py.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS_DIR, CKPT_DIR, IMG_CACHE_DIR, LABEL_COLS, IMG_SIZE, CACHE_SIZE, MEAN, STD, DEVICE
from models import build_model
from eval_utils import odir_official_score, best_threshold_per_class
from sklearn.metrics import f1_score

RUNS = ["bicaxnet_bce", "bicaxnet_focal", "bicaxnet_cbfocal", "bicaxnet_asl", "bicaxnet_asl_ceas"]
BILATERAL_CONCAT_RUN = "bilateral_concat_bce"
ALL_RUNS = RUNS + [BILATERAL_CONCAT_RUN]


def base_tfm(flip: bool):
    ops = [T.CenterCrop(CACHE_SIZE), T.Resize(IMG_SIZE)]
    if flip:
        ops.append(T.Lambda(lambda im: im.transpose(Image.FLIP_LEFT_RIGHT)))
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


class PatientDS(Dataset):
    def __init__(self, df, flip: bool):
        self.df = df.reset_index(drop=True)
        self.tfm = base_tfm(flip)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        l = Image.open(os.path.join(IMG_CACHE_DIR, row["Left-Fundus"])).convert("RGB")
        r = Image.open(os.path.join(IMG_CACHE_DIR, row["Right-Fundus"])).convert("RGB")
        y = torch.tensor(row[LABEL_COLS].values.astype(np.float32))
        return self.tfm(l), self.tfm(r), y


@torch.no_grad()
def infer(model, df, flip, batch_size=32):
    ds = PatientDS(df, flip)
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs, ys = [], []
    for xl, xr, y in ld:
        xl, xr = xl.to(DEVICE), xr.to(DEVICE)
        logits = model(xl, xr)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def tta_predict(model_name, run_name, df):
    model = build_model(model_name).to(DEVICE)
    ckpt = os.path.join(CKPT_DIR, f"{run_name}_best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    p0, y0 = infer(model, df, flip=False)
    p1, y1 = infer(model, df, flip=True)
    assert np.array_equal(y0, y1)
    return (p0 + p1) / 2.0, y0


def main():
    splits = pd.read_csv(os.path.join(RESULTS_DIR, "patient_splits.csv"))
    val_df = splits[splits["split_patient"] == "val"].reset_index(drop=True)
    test_df = splits[splits["split_patient"] == "test"].reset_index(drop=True)
    print(f"val n={len(val_df)} test n={len(test_df)}")

    val_preds, test_preds = {}, {}
    for run in ALL_RUNS:
        model_name = "bilateral_concat" if run == BILATERAL_CONCAT_RUN else "bicaxnet"
        print(f"TTA inference: {run} ({model_name}) ...")
        vs, vy = tta_predict(model_name, run, val_df)
        ts, ty = tta_predict(model_name, run, test_df)
        val_preds[run] = vs
        test_preds[run] = ts
        val_y, test_y = vy, ty
        single = odir_official_score(ty, ts)
        print(f"  {run} TTA single-model test ODIR={single['odir_final_score']:.4f} AUC={single['auc']:.4f}")

    np.savez(os.path.join(RESULTS_DIR, "tta_val_preds.npz"), y=val_y, **{r: val_preds[r] for r in ALL_RUNS})
    np.savez(os.path.join(RESULTS_DIR, "tta_test_preds.npz"), y=test_y, **{r: test_preds[r] for r in ALL_RUNS})

    # weighted ensemble, weight = (per-model TTA val ODIR score)^p, p selected on val only
    val_scores = {r: odir_official_score(val_y, val_preds[r])["odir_final_score"] for r in ALL_RUNS}
    print("\nper-model TTA val ODIR scores:", {r: round(v, 4) for r, v in val_scores.items()})

    best_p, best_val_score, best_w = None, -1, None
    for p in [0, 1, 2, 4, 8]:
        w = np.array([val_scores[r] ** p for r in ALL_RUNS])
        w = w / w.sum()
        val_s = sum(w[i] * val_preds[r] for i, r in enumerate(ALL_RUNS))
        sc = odir_official_score(val_y, val_s)["odir_final_score"]
        print(f"p={p} val_odir={sc:.4f}")
        if sc > best_val_score:
            best_val_score, best_p, best_w = sc, p, w

    print(f"\nSelected p={best_p} by validation score")
    test_s = sum(best_w[i] * test_preds[r] for i, r in enumerate(ALL_RUNS))
    val_s = sum(best_w[i] * val_preds[r] for i, r in enumerate(ALL_RUNS))
    thr = best_threshold_per_class(val_y, val_s)
    official = odir_official_score(test_y, test_s)
    pred = np.zeros_like(test_s, dtype=int)
    for i in range(test_s.shape[1]):
        pred[:, i] = (test_s[:, i] >= thr[i]).astype(int)
    macro = f1_score(test_y, pred, average="macro", zero_division=0)
    micro = f1_score(test_y, pred, average="micro", zero_division=0)

    result = {"weights": {r: float(best_w[i]) for i, r in enumerate(ALL_RUNS)},
              "test_official": official, "test_macro_f1_tuned": macro, "test_micro_f1_tuned": micro,
              "thresholds": thr.tolist()}
    print("\nFINAL TTA + weighted ensemble (test):")
    print(json.dumps(result, indent=2))
    with open(os.path.join(RESULTS_DIR, "tta_ensemble_final.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
