# Canonical data format

All training/evaluation code consumes CSV manifests. Raw dataset conversion is deliberately separated from modeling so split identity and preprocessing provenance remain auditable.

## Required manifest columns

| column | meaning |
|---|---|
| `sample_id` | globally unique trial identifier |
| `dataset` | `zuco`, `visual`, or `swpd` |
| `modality` | `eeg` or `seeg` |
| `subject` | participant identifier |
| `signal_path` | `.npy` array shaped `[channels,time]` |
| `coords_path` | `.npy` channel coordinates `[channels,3]` |
| `target_text` | English sentence/caption or Dutch spoken-word transcript |
| `anchor_path` | cached normalized LaBSE vector (`.npy`, optional before caching) |
| `split` | `train`, `val`, `test` |

Optional columns: `corpus`, `paradigm`, `sentence_id`, `image_id`, `block_id`, `category`, `mel_path`, `audio_path`, `word_id`, `fold`.

For SWPD, `mel_path` stores `[time,80]` log-Mel targets and `audio_path` points to 16-kHz mono reference audio.

## Signal conventions

- EEG: float32 `[105,T]`, 500 Hz before the EEG adapter; low-pass 40 Hz and training-split z-scoring are applied before saving or with `scripts/standardize_manifest.py`.
- Visual EEG: float32 `[128,T]`, 1000 Hz, complete stimulus-locked trial.
- SWPD sEEG: float32 `[C,T]` HFA envelope at 100 Hz (70--170 Hz, 50-ms averaging, 10-ms hop).
- Coordinates are normalized per montage by the model adapter helper; store physical coordinates when available.

## Split integrity

`build_splits.py` implements sentence identity grouping for ZuCo, block/stimulus grouping for visual EEG, trial folds and optional word-disjoint folds for SWPD, and LOSO variants. Always commit the generated manifest used for a paper table.
