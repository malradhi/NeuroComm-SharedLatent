#!/usr/bin/env python
"""Free-running EEG grounding controls with participant-preserving trial shuffle."""
import argparse
import json
import random
from pathlib import Path
import torch

from _common import *
from neurocomm.config import load_config
from neurocomm.data import ManifestDataset, collate_manifest
from neurocomm.models import SharedNeuroModel
from neurocomm.training import load_weights, move_batch
from neurocomm.controls import apply_control
from neurocomm.metrics.text import text_metrics
from neurocomm.utils import device_from_arg, seed_everything

p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--device')
p.add_argument('--seed', type=int, default=13)
p.add_argument('--block-size', type=int, default=None,
               help='Temporal permutation block length in input samples; defaults to config value.')
p.add_argument('--out', default='results/grounding_controls.json')
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(a.seed)
dev = device_from_arg(a.device)
model = SharedNeuroModel(cfg, True).to(dev)
load_weights(model, a.checkpoint, False)
model.eval()

block_size = a.block_size or cfg.get('evaluation', {}).get('temporal_block_samples', 50)
ds = ManifestDataset(cfg['data']['zuco_manifest'], 'test')

by_subject = {}
for i, r in ds.df.iterrows():
    by_subject.setdefault(str(r.subject), []).append(i)
partner = {}
rng = random.Random(a.seed)
for subject, ids in by_subject.items():
    if len(ids) < 2:
        raise ValueError(
            f'Participant {subject} has only one test trial; an incorrect '
            'participant-preserving trial shuffle cannot be constructed.'
        )
    order = ids[:]
    rng.shuffle(order)
    donors = order[1:] + order[:1]
    partner.update(dict(zip(order, donors)))


def decode_batch(b):
    b = move_batch(b, dev)
    with torch.no_grad():
        _, _, z, _ = model.encode(b, 'eeg')
        return model.text.generate_greedy(z, cfg['evaluation']['max_generation_tokens'])


results = {}
for kind in ['genuine', 'zero', 'noise', 'trial_shuffle', 'temporal_permutation']:
    pred, ref = [], []
    if kind == 'trial_shuffle':
        # One target trial + one donor signal at a time; donor and target share participant.
        for i in range(len(ds)):
            target = ds[i]
            donor = ds[partner[i]]
            b = collate_manifest([target])
            d = collate_manifest([donor])
            for key in ('signal', 'coords', 'channel_mask', 'time_mask'):
                b[key] = d[key]
            pred += decode_batch(b)
            ref.append(target['target_text'])
    else:
        dl = loader(cfg['data']['zuco_manifest'], 'test', cfg['data']['batch_size'], 0, False)
        for b in dl:
            b = move_batch(b, dev)
            b['signal'] = apply_control(
                b['signal'], kind, b['time_mask'], block_size=block_size
            )
            with torch.no_grad():
                _, _, z, _ = model.encode(b, 'eeg')
                pred += model.text.generate_greedy(z, cfg['evaluation']['max_generation_tokens'])
            ref += b['target_text']
    results[kind] = text_metrics(pred, ref, cfg['evaluation']['bertscore_model'])
    print(kind, results[kind])

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2))
