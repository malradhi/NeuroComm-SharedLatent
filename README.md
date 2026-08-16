# NeuroComm-SharedLatent

**Learning a Shared Latent Representation for Neural Text and Speech Decoding from Brain Signals**

This repository implements the paper's two-stage neural communication framework:

- modality-specific scalp-EEG and sEEG adapters;
- one physically weight-shared 6-block Conformer encoder;
- masked attention pooling and multilingual LaBSE semantic alignment;
- EEG-to-text conditioning of a frozen `mistralai/Mistral-7B-v0.1` model through an 8-token neural soft prefix;
- sEEG-to-80-bin log-Mel prediction with a 4-block Conformer decoder;
- neural-conditioned diffusion refinement (1000 cosine training steps, 50 deterministic DDIM inference steps);
- deterministic Mel inversion + Griffin--Lim waveform reconstruction;
- sentence-disjoint/LOSO/word-disjoint split utilities, grounding controls, latent-space evaluation, cross-modal neighborhood analysis, and participant-level statistics.


## Repository structure

```text
configs/                     paper-aligned YAML configurations
data/                        manifest examples (no copyrighted datasets)
docs/                        data format and reproduction guide
reproducibility/             manuscript/code mapping and release checklist
scripts/                     preprocessing, training, evaluation, statistics
src/neurocomm/               reusable Python package
tests/                       leakage and model-shape unit tests
```

## Recommended repository name

`NeuroComm-SharedLatent`

It is descriptive, searchable, and directly reflects the central contribution without overclaiming a clinical product.

## Installation

```bash
git clone https://github.com/<malradhi>/NeuroComm-SharedLatent.git
cd NeuroComm-SharedLatent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -U pip
pip install -e .
python -m nltk.downloader wordnet omw-1.4
```

For NVIDIA systems, install the PyTorch build appropriate for your CUDA driver before `pip install -e .` if needed.

Run the unit tests and the offline end-to-end structural smoke test:

```bash
pytest -q
python scripts/smoke_end_to_end.py
```

The synthetic smoke test exercises data preparation, leakage-safe splitting, training-only normalization, one Stage-1 optimization pass, checkpoint reload, Stage-2 diffusion, DDIM sampling, waveform inversion, grounding controls, latent analyses and statistics. Its synthetic metric values are **not paper results**.

## Data

The repository does **not** redistribute participant data. Download each dataset under its original terms and convert it to the canonical manifest format described in `docs/DATA_FORMAT.md`.

- **ZuCo 1.0/2.0**: use the public MATLAB/preprocessed releases and export complete sentence-level 105-channel EEG trials.
- **Visual-semantic EEG**: `scripts/prepare_visual_eeg.py` reads the original PyTorch `.pth` representation and an explicit split file; fixed textual descriptions are supplied separately through a CSV so the provenance is auditable.
- **SingleWordProductionDutch (SWPD)**: use the official iBIDS/NWB release and its feature-extraction scripts, then export HFA trials and synchronized audio to the canonical format.

No image is used as a model input at EEG-to-text inference.

## Canonical pipeline

### 1. Build leakage-safe manifests

```bash
python scripts/build_splits.py --manifest data/manifests/zuco_all.csv \
  --dataset zuco --output data/manifests/zuco_split.csv --seed 13

python scripts/build_splits.py --manifest data/manifests/swpd_all.csv \
  --dataset swpd --protocol trial10fold --output data/manifests/swpd_fold0.csv --fold 0
```

Optional stronger robustness protocols:

```bash
# unseen word identities
python scripts/build_splits.py --manifest data/manifests/swpd_all.csv \
  --dataset swpd --protocol word-disjoint --output data/manifests/swpd_word_disjoint.csv --fold 0

# subject-independent acoustic evaluation
python scripts/build_splits.py --manifest data/manifests/swpd_all.csv \
  --dataset swpd --protocol loso --held-out-subject sub-01 \
  --output data/manifests/swpd_loso_sub01.csv

# simultaneous participant + sentence disjoint ZuCo
python scripts/build_splits.py --manifest data/manifests/zuco_all.csv \
  --dataset zuco --protocol loso-sentence-disjoint --held-out-subject <SUBJECT> \
  --output data/manifests/zuco_loso_sentence_disjoint.csv
```

### 2. Fit training-only normalization

```bash
python scripts/fit_signal_normalization.py --manifest data/manifests/zuco_split.csv --mode channel
python scripts/fit_signal_normalization.py --manifest data/manifests/visual_split.csv --mode channel
python scripts/fit_signal_normalization.py --manifest data/manifests/swpd_fold0.csv --mode subject-channel
python scripts/fit_mel_normalization.py --manifest data/manifests/swpd_fold0.csv \
  --output data/processed/normalization/swpd_mel_stats.npz
```

These statistics are fitted from training rows/frames only. The diffusion model uses normalized Mel values internally and predictions are denormalized before paper-scale Mel metrics.

### 3. Cache frozen LaBSE anchors

```bash
python scripts/cache_labse.py --manifests \
  data/manifests/zuco_split.csv data/manifests/visual_split.csv data/manifests/swpd_fold0.csv
```

### 4. Stage 1: joint shared-representation training

```bash
python scripts/train_stage1.py --config configs/full.yaml --seed 13
python scripts/train_stage1.py --config configs/full.yaml --seed 42
python scripts/train_stage1.py --config configs/full.yaml --seed 2026
```

Ablations:

```bash
python scripts/train_stage1.py --config configs/shared_no_alignment.yaml --seed 13
python scripts/train_stage1.py --config configs/separate_encoders.yaml --seed 13
```

### 5. Stage 2: diffusion refinement

```bash
python scripts/train_diffusion.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt
```

### 6. Evaluate

```bash
python scripts/evaluate_text.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt --split test

python scripts/evaluate_grounding.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt

python scripts/evaluate_latent.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt

python scripts/evaluate_cross_modal.py --config configs/full.yaml \
  --checkpoint runs/full/seed13/best_stage1.pt

# decoder portability: fixed neural encoder + new DeepSeek-specific soft prefix only
python scripts/train_decoder_portability.py --config configs/full.yaml \
  --encoder-checkpoint runs/full/seed13/best_stage1.pt

python scripts/evaluate_acoustic.py --config configs/full.yaml \
  --stage1 runs/full/seed13/best_stage1.pt \
  --diffusion runs/full/seed13/best_diffusion.pt

python scripts/evaluate_diffusion_controls.py --config configs/full.yaml \
  --stage1 runs/full/seed13/best_stage1.pt \
  --diffusion runs/full/seed13/best_diffusion.pt
```

`evaluate_acoustic.py` always reports Mel-L1, Pearson, STOI and eSTOI. Whisper word accuracy/CER are enabled only after setting the **exact fixed Whisper checkpoint** in `configs/full.yaml` or with `--whisper-model`; the release deliberately does not guess this manuscript-specific detail.

### 7. Participant-level statistics

The statistics script expects trial-level paired outputs with columns
`participant,trial_id,proposed,comparator`:

```bash
python scripts/run_statistics.py \
  --semantic results/paired_bertscore.csv \
  --acoustic results/paired_mel_l1.csv \
  --latent results/paired_r1.csv \
  --out results/statistics.json
```

It performs two-sided Wilcoxon signed-rank testing, Holm correction, absolute rank-biserial effect size, and hierarchical bootstrap confidence intervals.


## Validation status of this release

The release has two separate validation levels:

1. **Automated unit tests** for shapes, leakage-safe splits, diffusion paths, Mel normalization, statistics and frozen-soft-prefix behavior using a fake causal LM.
2. **Offline end-to-end synthetic validation** through `scripts/smoke_end_to_end.py`, including the three dataset-preparation interfaces, split construction, training-only normalization, Stage 1, checkpoint save/reload, Stage 2, DDIM, waveform reconstruction, grounding controls, latent metrics, cross-modal neighborhood analysis and participant-level statistics.



## Citation

Please cite the associated paper. A `CITATION.cff` file is included and should be updated with the final DOI once available.

## License

Code: MIT License. Dataset licenses/terms remain those of the original dataset providers.
