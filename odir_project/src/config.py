"""
Shared configuration and constants for the ODIR-5K multi-label ocular disease
classification project.

Project: Bilateral Cross-Attention Network (BiCA-XNet) for multi-label ocular
disease classification with class-imbalance-aware loss and faithfulness-
evaluated explainability, on the ODIR-5K dataset.
"""
import os
import random
import numpy as np
import torch

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
RAW_DATA_DIR = "/Users/onukrom/.cache/kagglehub/datasets/andrewmvd/ocular-disease-recognition-odir5k/versions/2"
RAW_TRAIN_IMG_DIR = os.path.join(RAW_DATA_DIR, "ODIR-5K", "ODIR-5K", "Training Images")
RAW_TEST_IMG_DIR = os.path.join(RAW_DATA_DIR, "ODIR-5K", "ODIR-5K", "Testing Images")
RAW_XLSX = os.path.join(RAW_DATA_DIR, "ODIR-5K", "ODIR-5K", "data.xlsx")

PROJECT_DIR = "/Users/onukrom/Downloads/naeemML/odir_project"
CACHE_DIR = os.path.join(PROJECT_DIR, "cache")
IMG_CACHE_DIR = os.path.join(CACHE_DIR, "img224")
CKPT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
LOG_DIR = os.path.join(PROJECT_DIR, "logs")
SPLITS_CSV = os.path.join(RESULTS_DIR, "patient_splits.csv")

for d in [CACHE_DIR, IMG_CACHE_DIR, CKPT_DIR, RESULTS_DIR, FIG_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------------------
# Label space (official ODIR-5K 8-class taxonomy)
# ----------------------------------------------------------------------------
LABEL_COLS = ["N", "D", "G", "C", "A", "H", "M", "O"]
LABEL_NAMES = {
    "N": "Normal",
    "D": "Diabetic Retinopathy",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "Age-related Macular Degeneration",
    "H": "Hypertensive Retinopathy",
    "M": "Pathological Myopia",
    "O": "Other abnormalities",
}
NUM_CLASSES = len(LABEL_COLS)

# ----------------------------------------------------------------------------
# Image / training constants
# ----------------------------------------------------------------------------
IMG_SIZE = 176  # chosen for MPS (Apple Silicon) compute budget -- see models.py backbone note
CACHE_SIZE = 256  # cached image resolution before random-crop augmentation
MEAN = [0.485, 0.456, 0.406]  # ImageNet stats (backbones are ImageNet-pretrained)
STD = [0.229, 0.224, 0.225]

SEED = 42
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else (
    torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
