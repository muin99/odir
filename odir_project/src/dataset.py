"""
PyTorch Dataset classes for ODIR-5K.

Two dataset flavours are provided because the paper runs both:
  - `ODIRBilateralDataset`: returns (left_img, right_img, label) for one
    PATIENT -- required by every bilateral / dual-stream model.
  - `ODIRMonocularDataset`: returns (img, label) for one EYE, used only for
    the single-eye baseline and for the naive "leaky" split ablation, both of
    which mirror how most prior Kaggle-style notebooks treat this dataset.
"""
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(__file__))
from config import IMG_CACHE_DIR, LABEL_COLS, IMG_SIZE, CACHE_SIZE, MEAN, STD


def build_transforms(train: bool):
    if train:
        return T.Compose([
            T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    else:
        return T.Compose([
            T.CenterCrop(CACHE_SIZE),
            T.Resize(IMG_SIZE),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])


class ODIRBilateralDataset(Dataset):
    """One sample = one patient = (left eye image, right eye image, 8-dim multi-hot label)."""

    def __init__(self, df: pd.DataFrame, train: bool, img_dir: str = IMG_CACHE_DIR):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.tfm = build_transforms(train)

    def __len__(self):
        return len(self.df)

    def _load(self, fname):
        img = Image.open(os.path.join(self.img_dir, fname)).convert("RGB")
        return self.tfm(img)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        left = self._load(row["Left-Fundus"])
        right = self._load(row["Right-Fundus"])
        label = torch.tensor(row[LABEL_COLS].values.astype(np.float32))
        return left, right, label, int(row["patient_id"])


class ODIRMonocularDataset(Dataset):
    """One sample = one EYE image + the patient-level 8-dim label (used for
    the single-eye baseline and the leaky-split ablation)."""

    def __init__(self, df: pd.DataFrame, side: str, train: bool, img_dir: str = IMG_CACHE_DIR):
        assert side in ("left", "right", "both")
        self.img_dir = img_dir
        self.tfm = build_transforms(train)
        rows = []
        col = {"left": "Left-Fundus", "right": "Right-Fundus"}
        if side == "both":
            for s in ["left", "right"]:
                sub = df[[col[s], *LABEL_COLS, "patient_id"]].copy()
                sub = sub.rename(columns={col[s]: "fname"})
                rows.append(sub)
            self.df = pd.concat(rows, ignore_index=True)
        else:
            sub = df[[col[side], *LABEL_COLS, "patient_id"]].copy()
            self.df = sub.rename(columns={col[side]: "fname"})

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(os.path.join(self.img_dir, row["fname"])).convert("RGB")
        img = self.tfm(img)
        label = torch.tensor(row[LABEL_COLS].values.astype(np.float32))
        return img, label, int(row["patient_id"])
