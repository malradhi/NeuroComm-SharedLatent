#!/usr/bin/env python
"""Fit per-Mel-bin normalization statistics from the training partition only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_mel(path):
    x = np.asarray(np.load(path), dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2-D Mel array, got {x.shape}: {path}")
    if x.shape[0] == 80 and x.shape[1] != 80:
        x = x.T
    return x


p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--output', default='data/processed/normalization/swpd_mel_stats.npz')
a = p.parse_args()

df = pd.read_csv(a.manifest)
if 'split' not in df:
    raise ValueError('Manifest must contain a split column.')
train = df[df.split.astype(str) == 'train']
if train.empty:
    raise ValueError('No training rows found; refusing to fit statistics.')
if 'mel_path' not in train or train.mel_path.isna().all():
    raise ValueError('Training manifest does not contain Mel paths.')

count = 0
sum_x = None
sum_x2 = None
for path in train.mel_path.dropna():
    x = load_mel(path)
    if sum_x is None:
        sum_x = np.zeros(x.shape[1], dtype=np.float64)
        sum_x2 = np.zeros(x.shape[1], dtype=np.float64)
    sum_x += x.sum(axis=0)
    sum_x2 += np.square(x).sum(axis=0)
    count += x.shape[0]

if count == 0:
    raise ValueError('No valid Mel frames found in training data.')
mean = sum_x / count
var = np.maximum(sum_x2 / count - mean ** 2, 1e-12)
std = np.sqrt(var)
out = Path(a.output)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, mean=mean.astype(np.float32), std=std.astype(np.float32), frame_count=count)
print(f'wrote {out} from {len(train)} training trials / {count} frames')
