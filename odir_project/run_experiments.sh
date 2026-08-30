#!/bin/bash
# Full ablation study. Run sequentially (small dataset -> single-GPU/MPS
# contention isn't worth parallelizing); each run's stdout goes to its own
# unbuffered log file under logs/ so progress can be tailed live.
set -e
cd "$(dirname "$0")"
mkdir -p logs

run() {
  name=$1; shift
  echo "=== starting $name ==="
  python3 -u src/train.py --run_name "$name" --workers 4 "$@" 2>&1 | tee "logs/${name}.log"
  echo "=== finished $name ==="
}

# --- architecture / loss ablation (all on the leakage-free patient split) ---
# Epoch/patience/batch settings tuned for this project's compute budget
# (Apple Silicon MPS, ResNet18 backbone -- see models.py make_backbone() note).
run monocular_bce            --model monocular         --loss bce --epochs 18 --patience 5 --batch_size 32
run bilateral_concat_bce     --model bilateral_concat   --loss bce --epochs 18 --patience 5 --batch_size 24
run bicaxnet_bce             --model bicaxnet           --loss bce --epochs 18 --patience 5 --batch_size 24
run bicaxnet_focal           --model bicaxnet           --loss focal --epochs 18 --patience 5 --batch_size 24
run bicaxnet_cbfocal         --model bicaxnet           --loss cb_focal --epochs 18 --patience 5 --batch_size 24
run bicaxnet_asl             --model bicaxnet           --loss asl --epochs 18 --patience 5 --batch_size 24
run bicaxnet_asl_ceas        --model bicaxnet           --loss asl --ceas_lambda 1.0 --epochs 18 --patience 5 --batch_size 24

# --- leakage sensitivity study (same architecture+loss, naive image-level split) ---
run monocular_bce_leaky      --model monocular          --loss bce --split_col split_leaky --epochs 18 --patience 5 --batch_size 32

echo "ALL RUNS COMPLETE"
