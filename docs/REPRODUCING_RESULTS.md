# Reproducing the paper

## 1. Obtain and export the public data

Follow `docs/DATASET_NOTES.md` and convert each dataset to `docs/DATA_FORMAT.md`.

## 2. Generate leakage-safe splits

Create the exact split manifests used in the paper, then archive them unchanged. The repository supports sentence-disjoint and LOSO ZuCo, stimulus/block-aware visual EEG preparation, and trial-, word-, and subject-disjoint SWPD protocols.

## 3. Fit training-only normalization

```bash
python scripts/fit_signal_normalization.py --manifest data/manifests/zuco_split.csv \
  --mode channel
python scripts/fit_signal_normalization.py --manifest data/manifests/visual_split.csv \
  --mode channel
python scripts/fit_signal_normalization.py --manifest data/manifests/swpd_fold0.csv \
  --mode subject-channel
python scripts/fit_mel_normalization.py --manifest data/manifests/swpd_fold0.csv \
  --output data/processed/normalization/swpd_mel_stats.npz
```

Validation and test samples never contribute fitted normalization statistics.

## 4. Cache frozen LaBSE targets

```bash
python scripts/cache_labse.py --manifests \
  data/manifests/zuco_split.csv \
  data/manifests/visual_split.csv \
  data/manifests/swpd_fold0.csv
```

## 5. Stage 1

Train the shared semantic/acoustic representation for seeds 13, 42 and 2026. Train the separate-encoder and shared-without-alignment conditions with their corresponding YAML files.

## 6. Stage 2

Freeze the Stage-1 representation path and train the diffusion refiner. The refiner receives training-normalized reference/coarse log-Mel features; evaluation converts samples back to the original log-Mel scale before Mel-L1/Pearson calculations.

## 7. Evaluation

Archive trial-level outputs, not just aggregate numbers:

- free-running semantic generation and text metrics;
- neural grounding controls;
- frozen visual-semantic linear probe with validation-only hyperparameter selection;
- latent CKA, mixed semantic-anchor retrieval, true/shuffled cosine and cross-modal semantic-neighborhood analysis;
- Mel-L1/Pearson and reconstructed-waveform STOI/eSTOI;
- optional fixed Whisper word accuracy/CER after setting the **exact checkpoint**;
- correct-neural, Mel-only and shuffled-neural diffusion controls;
- word-disjoint/LOSO robustness when reported.

## 8. Statistics

Use `scripts/run_statistics.py` on paired trial outputs. Seed-level predictions must first be averaged within participant. The script performs two-sided Wilcoxon signed-rank tests, Holm correction, absolute rank-biserial effect magnitude, and hierarchical bootstrap confidence intervals.

The comparator files must represent the **final matched comparator stated in the manuscript**. Never reuse statistics computed against an older baseline after changing the table comparator.

## 9. What to archive with the release

- exact manifests and split hashes;
- annotation/caption provenance file;
- `pip freeze` / environment lock;
- YAML configurations;
- checkpoint SHA256 hashes;
- per-trial predictions and participant-level aggregates where redistribution is permitted;
- commands used for every table/figure;
- the exact fixed Hugging Face model revisions/checkpoints.

## Local structural validation

`python scripts/smoke_end_to_end.py` runs the complete repository plumbing on synthetic data without downloading participant data or LLM weights. It is a **software test only** and its numbers must never be cited as scientific results.
