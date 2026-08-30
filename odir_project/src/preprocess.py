"""
Fundus image preprocessing pipeline, cached once to disk so every training
run reads small, ready-to-use images instead of re-decoding multi-megabyte
JPEGs from the raw Kaggle mirror on every epoch.

Steps (standard, clinically-motivated fundus preprocessing, e.g. Graham 2015
"Kaggle diabetic retinopathy" pipeline):
  1. Auto-crop the black square/rectangular letterboxing around the circular
     fundus disc (raw ODIR images have inconsistent borders/resolutions).
  2. Pad to square around the fundus circle (preserve aspect, avoid warping
     the retina into an ellipse).
  3. Resize to CACHE_SIZE x CACHE_SIZE.
  4. CLAHE (Contrast-Limited Adaptive Histogram Equalization) on the L
     channel in LAB space -- boosts visibility of the vasculature,
     hemorrhages, and exudates that both the classifier and Grad-CAM rely on.

Run: python3 src/preprocess.py
"""
import os
import sys
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from config import RAW_TRAIN_IMG_DIR, IMG_CACHE_DIR, CACHE_SIZE, RESULTS_DIR


def crop_to_fundus(img: np.ndarray, thresh: int = 10) -> np.ndarray:
    """Crop away black borders around the circular fundus image."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > thresh
    if mask.sum() < 0.02 * mask.size:
        return img  # degenerate (near-all-black) image, skip cropping
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = img[rmin:rmax + 1, cmin:cmax + 1]
    if cropped.size == 0:
        return img
    return cropped


def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def apply_clahe(img: np.ndarray, clip_limit: float = 2.5, tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)


def preprocess_one(path_in: str, path_out: str, size: int = CACHE_SIZE):
    img = cv2.imread(path_in, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = crop_to_fundus(img)
    img = pad_to_square(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = apply_clahe(img)
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path_out, out, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "patient_splits.csv"))
    filenames = pd.concat([df["Left-Fundus"], df["Right-Fundus"]]).unique().tolist()
    print(f"Preprocessing {len(filenames)} images -> {IMG_CACHE_DIR} @ {CACHE_SIZE}px")

    n_done, n_skip, n_fail = 0, 0, 0
    for fname in tqdm(filenames):
        out_path = os.path.join(IMG_CACHE_DIR, fname)
        if os.path.exists(out_path):
            n_skip += 1
            continue
        in_path = os.path.join(RAW_TRAIN_IMG_DIR, fname)
        try:
            preprocess_one(in_path, out_path)
            n_done += 1
        except Exception as e:
            n_fail += 1
            print(f"FAILED {fname}: {e}")
    print(f"done={n_done} skipped(existing)={n_skip} failed={n_fail}")


if __name__ == "__main__":
    main()
