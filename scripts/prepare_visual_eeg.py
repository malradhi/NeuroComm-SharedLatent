#!/usr/bin/env python
"""Convert the original perceivelab EEG .pth dataset to canonical per-trial arrays.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument('--dataset-pth', required=True)
p.add_argument('--splits-pth', required=True)
p.add_argument('--captions', required=True)
p.add_argument('--coords')
p.add_argument('--out-dir', default='data/processed/visual')
p.add_argument('--manifest', default='data/manifests/visual_split.csv')
p.add_argument('--split-num', type=int, default=0)
p.add_argument('--start', type=int, default=0)
p.add_argument('--stop', type=int, default=500)
a = p.parse_args()

loaded = torch.load(a.dataset_pth, map_location='cpu', weights_only=False)
split_obj = torch.load(a.splits_pth, map_location='cpu', weights_only=False)
split = split_obj['splits'][a.split_num]

# Fail fast if the supplied split definition itself reuses trial indices.
sets = {k: set(map(int, split[k])) for k in ('train', 'val', 'test')}
if (sets['train'] & sets['val']) or (sets['train'] & sets['test']) or (sets['val'] & sets['test']):
    raise ValueError('The supplied visual EEG split file contains overlapping trial indices.')

caps = pd.read_csv(a.captions)
if not {'image_id', 'caption'}.issubset(caps.columns):
    raise ValueError('Caption CSV must contain image_id and caption columns.')
if caps.image_id.astype(str).duplicated().any():
    raise ValueError('Caption CSV contains duplicate image_id entries.')
capmap = dict(zip(caps.image_id.astype(str), caps.caption.astype(str)))

out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
rows = []
idx2split = {i: s for s in ('train', 'val', 'test') for i in split[s]}
images = loaded.get('images', [])

for i, item in enumerate(loaded['dataset']):
    if i not in idx2split:
        continue
    eeg = item['eeg']
    eeg = eeg.detach().cpu().numpy() if torch.is_tensor(eeg) else np.asarray(eeg)
    if eeg.shape[0] != 128 and eeg.shape[1] == 128:
        eeg = eeg.T
    if eeg.shape[0] != 128:
        raise ValueError(f'visual-{i}: expected 128 channels, got {eeg.shape}')
    eeg = eeg[:, a.start:min(a.stop, eeg.shape[1])].astype(np.float32)
    sp = out / f'visual_{i:05d}.npy'
    np.save(sp, eeg)

    image_id = str(item.get('image', item.get('image_id', i)))
    if image_id.isdigit() and images and int(image_id) < len(images):
        image_id = str(images[int(image_id)])
    caption = capmap.get(image_id, '').strip()
    if not caption:
        raise ValueError(
            f'Missing fixed textual description for image_id={image_id!r}. '
            'Do not silently generate supervision during preprocessing.'
        )
    rows.append(dict(
        sample_id=f'visual-{i}', dataset='visual', modality='eeg',
        subject=item.get('subject', 'unknown'), signal_path=str(sp),
        coords_path=a.coords or '', target_text=caption, image_id=image_id,
        category=item.get('label', ''), block_id=item.get('block', ''),
        split=idx2split[i]
    ))

df = pd.DataFrame(rows)

# Stimulus identity must be split-disjoint if the same image is repeated across
# participants. This turns an accidental leakage into a hard error.
for col in ('image_id',):
    by = df.groupby(col).split.nunique()
    bad = by[by > 1]
    if len(bad):
        raise ValueError(f'{len(bad)} {col} identities occur in multiple splits.')

# Acquisition blocks are subject-specific. A physical subject+block unit may
# never cross partitions.
if 'block_id' in df and df.block_id.astype(str).ne('').all():
    block_group = df.subject.astype(str) + '::' + df.block_id.astype(str)
    by = pd.DataFrame({'g': block_group, 'split': df.split}).groupby('g').split.nunique()
    if (by > 1).any():
        raise ValueError('At least one subject-specific acquisition block crosses splits.')

Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.manifest, index=False)
print('wrote', a.manifest, len(rows))
