#!/usr/bin/env python
import argparse
from pathlib import Path
import numpy as np
import torch

from _common import *
from neurocomm.config import load_config
from neurocomm.models import SharedNeuroModel, DiffusionRefiner
from neurocomm.training import load_weights, move_batch
from neurocomm.utils import device_from_arg, seed_everything
from neurocomm.mel_normalization import load_mel_stats, normalize_mel

p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--seed', type=int, default=13)
p.add_argument('--device')
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(a.seed)
dev = device_from_arg(a.device)
mel_stats = load_mel_stats(cfg.get('data', {}).get('mel_stats_path'))

model = SharedNeuroModel(cfg, with_text_decoder=False).to(dev)
load_weights(model, a.checkpoint, False)
model.eval()
[p.requires_grad_(False) for p in model.parameters()]

d = cfg['diffusion']
diff = DiffusionRefiner(
    cfg['model']['mel_bins'], d['base_width'], d['timestep_dim'],
    cfg['model']['d_model'], d['train_steps']
).to(dev)
opt = torch.optim.AdamW(diff.parameters(), lr=cfg['training']['stage2_lr'])
tr = loader(cfg['data']['swpd_manifest'], 'train', cfg['data']['batch_size'], cfg['data']['num_workers'], True)
va = loader(cfg['data']['swpd_manifest'], 'val', cfg['data']['batch_size'], cfg['data']['num_workers'], False)
out = Path(a.checkpoint).parent / 'best_diffusion.pt'
best = 1e99
bad = 0


def epoch(dl, train):
    diff.train(train)
    vals = []
    for b in dl:
        b = move_batch(b, dev)
        with torch.no_grad():
            h, m, _, _ = model.encode(b, 'seeg')
            coarse = model.acoustic(h, m)
            n = min(coarse.shape[1], b['mel'].shape[1])
            coarse = coarse[:, :n]
            y = b['mel'][:, :n]
            h = h[:, :n]
            m = m[:, :n]
            # The diffusion process operates on training-normalized Mel values;
            # paper metrics remain on the original log-Mel scale after denormalization.
            coarse_n = normalize_mel(coarse, mel_stats)
            y_n = normalize_mel(y, mel_stats)
        with torch.set_grad_enabled(train):
            loss = diff.loss(y_n, coarse_n, h, m)
        if train:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diff.parameters(), cfg['training']['grad_clip'])
            opt.step()
        vals.append(float(loss))
    return float(np.mean(vals))


for ep in range(1, cfg['training']['max_epochs'] + 1):
    tl = epoch(tr, True)
    seed_everything(a.seed + 100000 + ep)
    vl = epoch(va, False)
    print(ep, tl, vl)
    if vl < best:
        best = vl
        bad = 0
        torch.save({
            'model': diff.state_dict(), 'config': cfg, 'epoch': ep,
            'best_val': best, 'mel_stats_path': cfg.get('data', {}).get('mel_stats_path')
        }, out)
    else:
        bad += 1
    if bad >= cfg['training']['patience']:
        break
