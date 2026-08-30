"""
Generic training driver for every model/loss/split configuration used in the
ablation study. One call = one experiment; results are written to
results/<run_name>_{history.csv,test_metrics.json,val_preds.npz,test_preds.npz}
and the best checkpoint to checkpoints/<run_name>_best.pt.

Example:
  python3 src/train.py --run_name bicaxnet_asl_ceas --model bicaxnet \
      --loss asl --ceas_lambda 1.0 --split_col split_patient --epochs 35
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from config import (RESULTS_DIR, CKPT_DIR, LOG_DIR, LABEL_COLS, DEVICE, SEED,
                     set_seed)
from dataset import ODIRBilateralDataset, ODIRMonocularDataset
from models import build_model
from losses import build_loss, ceas_regularizer
from eval_utils import full_report, best_threshold_per_class


def get_dataframes(split_col: str):
    df = pd.read_csv(os.path.join(RESULTS_DIR, "patient_splits.csv"))
    if split_col == "split_patient":
        train_df = df[df["split_patient"] == "train"].reset_index(drop=True)
        val_df = df[df["split_patient"] == "val"].reset_index(drop=True)
        test_df = df[df["split_patient"] == "test"].reset_index(drop=True)
        return train_df, val_df, test_df
    elif split_col == "split_leaky":
        # image-level split: build per-eye rows tagged with their own split
        rows = []
        for _, r in df.iterrows():
            rows.append({**r.to_dict(), "fname": r["Left-Fundus"], "split": r["split_leaky_left"]})
            rows.append({**r.to_dict(), "fname": r["Right-Fundus"], "split": r["split_leaky_right"]})
        img_df = pd.DataFrame(rows)
        train_df = img_df[img_df["split"] == "train"].reset_index(drop=True)
        val_df = img_df[img_df["split"] == "val"].reset_index(drop=True)
        test_df = img_df[img_df["split"] == "test"].reset_index(drop=True)
        return train_df, val_df, test_df
    raise ValueError(split_col)


def make_balanced_sampler(train_df):
    """Class-balanced WeightedRandomSampler over the TRAINING split only.

    Computed strictly from train_df's own label distribution (never val/test
    -- this is what keeps it leakage-free, unlike oversampling applied
    before a train/test split). Each training patient's draw weight is the
    sum of inverse-frequency over their positive classes, so a patient
    positive for a rare class (e.g. "H", ~72/2440 training patients) is
    sampled several times more often per epoch than one positive only for
    common classes. Because sampling is WITH replacement and every draw
    still goes through the same random-crop/flip/rotation/color-jitter
    training augmentation, repeated draws of the same patient produce
    different augmented views rather than exact duplicate images."""
    y = train_df[LABEL_COLS].values.astype(np.float32)
    freq = y.sum(axis=0).clip(min=1)
    inv_freq = 1.0 / freq
    weights = (y * inv_freq[None, :]).sum(axis=1)
    weights = np.clip(weights, weights[weights > 0].min() if (weights > 0).any() else 1.0, None)
    from torch.utils.data import WeightedRandomSampler
    return WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double),
                                  num_samples=len(train_df), replacement=True)


def make_loaders(model_name, split_col, batch_size, workers=4, balanced_sampling=False):
    train_df, val_df, test_df = get_dataframes(split_col)
    bilateral = model_name in ("bilateral_concat", "bicaxnet", "bicaxnet_dkc") and split_col == "split_patient"

    if split_col == "split_leaky":
        # leaky split is inherently per-image; use the monocular dataset/model
        train_ds = ODIRMonocularDatasetFromRows(train_df, train=True)
        val_ds = ODIRMonocularDatasetFromRows(val_df, train=False)
        test_ds = ODIRMonocularDatasetFromRows(test_df, train=False)
    elif bilateral:
        train_ds = ODIRBilateralDataset(train_df, train=True)
        val_ds = ODIRBilateralDataset(val_df, train=False)
        test_ds = ODIRBilateralDataset(test_df, train=False)
    else:
        train_ds = ODIRMonocularDataset(train_df, side="both", train=True)
        val_ds = ODIRMonocularDataset(val_df, side="both", train=False)
        test_ds = ODIRMonocularDataset(test_df, side="both", train=False)

    if balanced_sampling:
        sampler = make_balanced_sampler(train_df)
        train_ld = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=workers, drop_last=True)
    else:
        train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    test_ld = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    return train_ld, val_ld, test_ld, train_df


from torch.utils.data import Dataset
from PIL import Image
from config import IMG_CACHE_DIR
from dataset import build_transforms


class ODIRMonocularDatasetFromRows(Dataset):
    """Like ODIRMonocularDataset but built from an already-exploded
    (one-row-per-eye) dataframe carrying a 'fname' column -- used for the
    leaky image-level split."""

    def __init__(self, df, train):
        self.df = df.reset_index(drop=True)
        self.tfm = build_transforms(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(os.path.join(IMG_CACHE_DIR, row["fname"])).convert("RGB")
        img = self.tfm(img)
        label = torch.tensor(row[LABEL_COLS].values.astype(np.float32))
        return img, label, int(row["patient_id"])


def forward_batch(model, model_name, batch, ceas_lambda):
    """Returns (logits, ceas_loss_tensor_or_0)."""
    if model_name in ("bicaxnet", "bicaxnet_dkc") and len(batch) == 4:
        xl, xr, y, pid = batch
        xl, xr, y = xl.to(DEVICE), xr.to(DEVICE), y.to(DEVICE)
        logits, w_l2r, w_r2l, _ = model(xl, xr, return_maps=True)
        ceas = ceas_regularizer(w_l2r, w_r2l) if ceas_lambda > 0 else torch.tensor(0.0, device=DEVICE)
        return logits, y, ceas
    elif model_name == "bilateral_concat" and len(batch) == 4:
        xl, xr, y, pid = batch
        xl, xr, y = xl.to(DEVICE), xr.to(DEVICE), y.to(DEVICE)
        logits = model(xl, xr)
        return logits, y, torch.tensor(0.0, device=DEVICE)
    else:
        x, y, pid = batch
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        return logits, y, torch.tensor(0.0, device=DEVICE)


@torch.no_grad()
def run_eval(model, model_name, loader, ceas_lambda):
    model.eval()
    all_logits, all_y = [], []
    for batch in loader:
        logits, y, _ = forward_batch(model, model_name, batch, ceas_lambda)
        all_logits.append(torch.sigmoid(logits).cpu().numpy())
        all_y.append(y.cpu().numpy())
    return np.concatenate(all_y), np.concatenate(all_logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--model", required=True, choices=["monocular", "bilateral_concat", "bicaxnet", "bicaxnet_dkc"])
    ap.add_argument("--loss", required=True, choices=["bce", "focal", "cb_focal", "asl"])
    ap.add_argument("--ceas_lambda", type=float, default=0.0)
    ap.add_argument("--split_col", default="split_patient", choices=["split_patient", "split_leaky"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--balanced_sampling", action="store_true",
                     help="class-balanced WeightedRandomSampler over the training split only (see make_balanced_sampler)")
    args = ap.parse_args()

    set_seed(SEED)
    print(f"[{args.run_name}] device={DEVICE} model={args.model} loss={args.loss} "
          f"ceas_lambda={args.ceas_lambda} split={args.split_col} balanced_sampling={args.balanced_sampling}")

    train_ld, val_ld, test_ld, train_df = make_loaders(args.model, args.split_col, args.batch_size, args.workers,
                                                        balanced_sampling=args.balanced_sampling)

    pos_counts = [int(train_df[c].sum()) for c in LABEL_COLS]
    n_total = len(train_df)
    loss_fn = build_loss(args.loss, class_pos_counts=pos_counts, n_total=n_total)
    if hasattr(loss_fn, "to"):
        loss_fn = loss_fn.to(DEVICE)

    model = build_model(args.model).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score, best_epoch, patience_left = -1, -1, args.patience
    history = []
    ckpt_path = os.path.join(CKPT_DIR, f"{args.run_name}_best.pt")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, running_ceas = 0.0, 0.0
        for batch in train_ld:
            opt.zero_grad()
            logits, y, ceas = forward_batch(model, args.model, batch, args.ceas_lambda)
            task_loss = loss_fn(logits, y)
            loss = task_loss + args.ceas_lambda * ceas
            loss.backward()
            opt.step()
            running_loss += task_loss.item() * y.size(0)
            running_ceas += float(ceas) * y.size(0)
        sched.step()
        n_train = len(train_ld.dataset)
        train_loss = running_loss / n_train
        train_ceas = running_ceas / n_train

        y_val, s_val = run_eval(model, args.model, val_ld, args.ceas_lambda)
        rep = full_report(y_val, s_val)
        val_score = rep["official"]["odir_final_score"]
        val_macro_f1 = rep["summary"]["macro_f1"]

        elapsed = time.time() - t0
        print(f"  epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.4f} "
              f"ceas={train_ceas:.5f} val_odir_score={val_score:.4f} "
              f"val_macroF1={val_macro_f1:.4f} val_auc={rep['official']['auc']:.4f} "
              f"[{elapsed:.0f}s]")

        history.append({"epoch": epoch, "train_loss": train_loss, "train_ceas": train_ceas,
                         "val_odir_score": val_score, "val_macro_f1": val_macro_f1,
                         "val_auc": rep["official"]["auc"], "val_f1": rep["official"]["f1"],
                         "val_kappa": rep["official"]["kappa"], "val_mAP": rep["summary"]["mAP_macro"]})

        if val_score > best_score:
            best_score, best_epoch = val_score, epoch
            patience_left = args.patience
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"  early stopping at epoch {epoch} (best={best_epoch})")
                break

    pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, f"{args.run_name}_history.csv"), index=False)

    # reload best checkpoint, evaluate on val (for threshold tuning) and test
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    y_val, s_val = run_eval(model, args.model, val_ld, args.ceas_lambda)
    y_test, s_test = run_eval(model, args.model, test_ld, args.ceas_lambda)

    thresholds = best_threshold_per_class(y_val, s_val)
    report_default = full_report(y_test, s_test, threshold=0.5)
    yp_tuned = (s_test >= thresholds[None, :]).astype(int)

    from sklearn.metrics import f1_score
    report_default["tuned_thresholds"] = thresholds.tolist()
    report_default["tuned_macro_f1"] = f1_score(y_test, yp_tuned, average="macro", zero_division=0)
    report_default["tuned_micro_f1"] = f1_score(y_test, yp_tuned, average="micro", zero_division=0)
    report_default["best_epoch"] = best_epoch
    report_default["n_train"] = len(train_df)
    report_default["n_params"] = sum(p.numel() for p in model.parameters())
    report_default["train_time_sec"] = time.time() - t0

    with open(os.path.join(RESULTS_DIR, f"{args.run_name}_test_metrics.json"), "w") as f:
        json.dump(report_default, f, indent=2, default=float)

    np.savez(os.path.join(RESULTS_DIR, f"{args.run_name}_val_preds.npz"), y=y_val, s=s_val)
    np.savez(os.path.join(RESULTS_DIR, f"{args.run_name}_test_preds.npz"), y=y_test, s=s_test)

    print(f"[{args.run_name}] DONE. best_epoch={best_epoch} "
          f"test_odir_score={report_default['official']['odir_final_score']:.4f} "
          f"test_macroF1(0.5)={report_default['summary']['macro_f1']:.4f} "
          f"test_macroF1(tuned)={report_default['tuned_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
