#!/usr/bin/env python
"""Evaluate correct-neural, Mel-only and shuffled-neural diffusion controls."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from _common import ROOT
from neurocomm.config import load_config
from neurocomm.data import ManifestDataset, collate_manifest
from neurocomm.models import SharedNeuroModel, DiffusionRefiner
from neurocomm.training import load_weights, move_batch
from neurocomm.metrics.acoustic import mel_l1
from neurocomm.mel_normalization import load_mel_stats, normalize_mel, denormalize_mel
from neurocomm.utils import device_from_arg, seed_everything

p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--stage1', required=True)
p.add_argument('--diffusion', required=True)
p.add_argument('--split', default='test')
p.add_argument('--seed', type=int, default=13)
p.add_argument('--device')
p.add_argument('--out', default='results/diffusion_controls_trials.csv')
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(a.seed)
dev = device_from_arg(a.device)
model = SharedNeuroModel(cfg, False).to(dev)
load_weights(model, a.stage1, False)
model.eval()
[p.requires_grad_(False) for p in model.parameters()]

d = cfg['diffusion']
diff = DiffusionRefiner(
    cfg['model']['mel_bins'], d['base_width'], d['timestep_dim'],
    cfg['model']['d_model'], d['train_steps']
).to(dev)
diff.load_state_dict(torch.load(a.diffusion, map_location='cpu', weights_only=False)['model'])
diff.eval()
stats = load_mel_stats(cfg.get('data', {}).get('mel_stats_path'))

ds = ManifestDataset(cfg['data']['swpd_manifest'], a.split)
if len(ds) < 2:
    raise ValueError('Shuffled-neural control requires at least two test trials.')


def one(idx):
    return move_batch(collate_manifest([ds[idx]]), dev)


rows = []
for i in range(len(ds)):
    b = one(i)
    partner = one((i + 1) % len(ds))  # deterministic derangement for N > 1
    with torch.no_grad():
        h, m, _, _ = model.encode(b, 'seeg')
        coarse = model.acoustic(h, m)
        ref = b['mel']
        n = min(coarse.shape[1], ref.shape[1])
        coarse, ref, h, m = coarse[:, :n], ref[:, :n], h[:, :n], m[:, :n]
        hp, mp, _, _ = model.encode(partner, 'seeg')
        coarse_n = normalize_mel(coarse, stats)
        pred_correct = denormalize_mel(
            diff.ddim_sample(coarse_n, h, m, d['ddim_steps']), stats
        )
        # True Mel-only condition: cross-attention is skipped entirely, rather
        # than passing zero neural states through layers with learned biases.
        pred_mel_only = denormalize_mel(
            diff.ddim_sample(coarse_n, None, None, d['ddim_steps']), stats
        )
        pred_shuffled = denormalize_mel(
            diff.ddim_sample(coarse_n, hp, mp, d['ddim_steps']), stats
        )
    r = ref[0].cpu().numpy()
    rows.extend([
        {'sample_id': b['sample_id'][0], 'participant': b['subject'][0],
         'condition': 'coarse_mel+correct_neural', 'mel_l1': mel_l1(pred_correct[0].cpu().numpy(), r)},
        {'sample_id': b['sample_id'][0], 'participant': b['subject'][0],
         'condition': 'coarse_mel_only', 'mel_l1': mel_l1(pred_mel_only[0].cpu().numpy(), r)},
        {'sample_id': b['sample_id'][0], 'participant': b['subject'][0],
         'condition': 'coarse_mel+shuffled_neural', 'mel_l1': mel_l1(pred_shuffled[0].cpu().numpy(), r)},
    ])

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
part = df.groupby(['participant', 'condition']).mel_l1.mean().unstack('condition')
part.to_csv(out.with_name(out.stem + '_participants.csv'))
print(part.mean())
