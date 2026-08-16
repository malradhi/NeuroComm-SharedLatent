# Manuscript-to-code alignment

| Manuscript component | Code |
|---|---|
| modality-specific temporal + spatial adapters | `models/adapters.py` |
| one shared 6-block Conformer | `models/shared_model.py`, `models/conformer.py` |
| masked attention pooling | `models/pooling.py` |
| LaBSE semantic anchors / InfoNCE | `models/alignment.py`, `scripts/cache_labse.py` |
| 8-token Mistral soft prefix | `models/text_decoder.py` |
| 4-block Conformer Mel decoder | `models/acoustic_decoder.py` |
| neural-conditioned residual U-Net diffusion | `models/diffusion.py` |
| deterministic DDIM 50-step sampling | `models/diffusion.py` |
| Griffin--Lim 64 iterations | `waveform.py` |
| joint Stage-1 optimization | `training.py`, `scripts/train_stage1.py` |
| Stage-2 diffusion training | `scripts/train_diffusion.py` |
| grounding controls | `controls.py`, `scripts/evaluate_grounding.py` |
| latent R@K/MRR/CKA/cosine | `metrics/latent.py`, `scripts/evaluate_latent.py` |
| EEG↔sEEG neighborhood preservation | `scripts/evaluate_cross_modal.py` |
| participant-level Wilcoxon/Holm/rank-biserial/bootstrap | `stats.py`, `scripts/run_statistics.py` |
