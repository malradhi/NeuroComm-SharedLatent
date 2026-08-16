#!/usr/bin/env bash
set -euo pipefail

# Assumes the three processed split manifests already exist.
python scripts/fit_signal_normalization.py --manifest data/manifests/zuco_split.csv --mode channel
python scripts/fit_signal_normalization.py --manifest data/manifests/visual_split.csv --mode channel
python scripts/fit_signal_normalization.py --manifest data/manifests/swpd_fold0.csv --mode subject-channel
python scripts/fit_mel_normalization.py --manifest data/manifests/swpd_fold0.csv \
  --output data/processed/normalization/swpd_mel_stats.npz

python scripts/cache_labse.py --manifests \
  data/manifests/zuco_split.csv data/manifests/visual_split.csv data/manifests/swpd_fold0.csv

for seed in 13 42 2026; do
  python scripts/train_stage1.py --config configs/full.yaml --seed "$seed"
  python scripts/train_diffusion.py --config configs/full.yaml \
    --checkpoint "runs/full/seed${seed}/best_stage1.pt" --seed "$seed"
done

# Explicit evaluation for seed 13; repeat/aggregate across all predefined seeds.
python scripts/evaluate_text.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt --dataset zuco
python scripts/evaluate_grounding.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt
python scripts/probe_visual.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt
python scripts/evaluate_latent.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt
python scripts/evaluate_cross_modal.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt
python scripts/evaluate_acoustic.py --config configs/full.yaml \
  --stage1 runs/full/seed13/best_stage1.pt \
  --diffusion runs/full/seed13/best_diffusion.pt
python scripts/evaluate_diffusion_controls.py --config configs/full.yaml \
  --stage1 runs/full/seed13/best_stage1.pt \
  --diffusion runs/full/seed13/best_diffusion.pt
