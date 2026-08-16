# Dataset implementation notes

The repository intentionally does **not** redistribute participant data. Keep the public datasets outside Git and record the exact source/version used in each experiment manifest.

## ZuCo 1.0 / 2.0

Official/public sources:

- ZuCo 1.0 OSF: `https://osf.io/q3zws/`
- ZuCo 2.0 OSF: `https://osf.io/2urht/`

The MATLAB releases expose participant/task structures rather than one universal flat trial table. `prepare_zuco.py` therefore consumes an explicit author export index instead of guessing a release-specific MATLAB field. Export complete artifact-cleaned **105-channel sentence-level arrays** and keep `target_text`, `sentence_id`, `subject`, `corpus`, and `paradigm` in the index.

`build_splits.py` groups normalized sentence text globally before assigning 80/10/10 sentence-independent partitions. Thus, duplicate sentences cannot leak through a different participant, corpus, or reading paradigm. The stronger `loso-sentence-disjoint` protocol removes the held-out participant and removes that participant's linguistic identities from the remaining training participants.

## Visual-semantic EEG

Official source code/data pointer:

- `https://github.com/perceivelab/eeg_visual_classification`
- dataset link published by the maintainers: `https://tinyurl.com/eeg-visual-classification`

The public release uses PyTorch `.pth` data and explicit block/image split files. `prepare_visual_eeg.py` consumes those files directly and requires a separate caption/description CSV (`image_id,caption`). This makes the provenance of the text supervision auditable rather than silently generating captions during preprocessing.

Before a paper run, verify that:

1. no `image_id` occurs in more than one split;
2. no acquisition block from one subject occurs in more than one split;
3. every included image has a non-empty, pre-defined textual description;
4. the exact EEG temporal crop/filter representation matches the experiment.

The image is never passed to the EEG-to-text model at inference.

## SingleWordProductionDutch (SWPD)

Official sources:

- dataset DOI / OSF: `https://doi.org/10.17605/OSF.IO/NRGX6`
- authors' extraction code: `https://github.com/neuralinterfacinglab/SingleWordProductionDutch`

SWPD is distributed in iBIDS/NWB form. The original project provides `extract_features.py` for neural traces, synchronized audio and event markers. To avoid guessing release-specific NWB paths, this repository uses that official loader for NWB/event alignment. If broadband synchronized trial arrays are exported, `scripts/extract_swpd_hfa.py` applies the paper-specific 70--170 Hz transform, 50-Hz-harmonic attenuation, Hilbert envelope, 50-ms averaging window and 10-ms hop. `prepare_swpd.py` then creates 80-bin log-Mel targets. `build_splits.py` supports the manuscript trial-fold protocol plus stronger `word-disjoint`, `loso`, and `loso-word-disjoint` protocols. Signal normalization is fitted from training data only. Diffusion Mel normalization is also fitted from training frames only and is inverted before reporting Mel-domain paper metrics.

## Archival recommendation

For a final reproducibility release, commit the exact **export scripts, split manifests, annotation/caption file, and SHA256 hashes** used to produce the submitted tables. Do not commit raw participant data when the dataset terms prohibit redistribution.
