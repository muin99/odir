# BiCA-XNet: Bilateral Cross-Attention Network for Multi-Label Ocular Disease Classification on ODIR-5K

Research pipeline for: *Multi-Label Ocular Disease Classification with
Class-Imbalance Handling and Explainable AI on ODIR-5K*.

## Pipeline order

```bash
python3 src/data_prep.py        # patient-level dataframe + leakage-free split + leaky split
python3 src/preprocess.py       # crop + CLAHE, cached to cache/img224/
python3 src/plot_eda.py         # Figures 1-5 (dataset description, leakage audit)

bash run_experiments.sh         # trains all 8 configurations (ablation + leakage study)

python3 src/plot_ablation.py                              # Figures 6, 10, 11
python3 src/plot_diagnostics.py --run_name bicaxnet_asl_ceas   # Figures 7, 8, 9, 12
python3 src/plot_xai.py                                   # Figures 13, 14, 15
python3 src/make_comparison_table.py                       # Table 2 (vs. literature)
```

## Project structure
- `src/config.py` — paths, label taxonomy, device selection (MPS/CUDA/CPU).
- `src/data_prep.py` — builds patient-level dataframe from `data.xlsx`; produces the
  leakage-free patient-level split AND the naive image-level ("leaky") split used
  for the reproducibility audit (Fig. 5).
- `src/preprocess.py` — fundus crop + CLAHE, cached once to `cache/img224/`.
- `src/dataset.py` — `ODIRBilateralDataset` (one sample = one patient, both eyes)
  and `ODIRMonocularDataset` (one sample = one eye).
- `src/models.py` — `MonocularNet`, `BilateralConcatNet`, `BiCAXNet` (proposed).
- `src/losses.py` — BCE / Focal / Class-Balanced Focal / Asymmetric Loss, plus the
  novel CEAS (Cross-Eye Attention Symmetry) regularizer.
- `src/train.py` — generic training driver (any model x loss x split config).
- `src/eval_utils.py` — official ODIR score (flattened AUC/F1/kappa), per-class
  metrics, validation-tuned per-class thresholds.
- `src/xai.py` — Grad-CAM++ (with a correctness fix for shared-backbone bilateral
  models, see comments), deletion/insertion faithfulness, Bilateral Explanation
  Agreement (BEA).
- `src/viz_style.py` — shared, colorblind-validated (dataviz skill) plotting style.
- `src/plot_eda.py`, `plot_ablation.py`, `plot_diagnostics.py`, `plot_xai.py` —
  all figures.
- `paper_draft.md` — IMRaD paper draft; numeric sections filled in after training.
- `references.md` — literature review notes and comparison-table sources.

## Data
Raw ODIR-5K (Kaggle `andrewmvd/ocular-disease-recognition-odir5k`) is NOT copied
into this repo; `config.py` points directly at the kagglehub cache. Only the
3,500 labeled patients (`ODIR-5K/data.xlsx` + `Training Images/`) are used --
the 1,000 unlabeled "Testing Images" are the original challenge's held-out
server-evaluated set and have no public ground truth, so they are excluded from
all experiments here.

## Compute
Runs on Apple Silicon via PyTorch's MPS backend (no discrete GPU in this
environment). All backbones are EfficientNet-B0 (ImageNet-pretrained) chosen for
accuracy/compute trade-off under this constraint.
