#!/usr/bin/env python
"""Frozen-representation 40-class linear probe with validation-only model selection."""
import argparse
from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from _common import *
from neurocomm.config import load_config
from neurocomm.models import SharedNeuroModel
from neurocomm.training import load_weights, move_batch
from neurocomm.utils import device_from_arg

p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--device')
p.add_argument('--c-grid', default='0.01,0.1,1,10,100')
p.add_argument('--out', default='results/visual_probe.json')
a = p.parse_args()

cfg = load_config(a.config)
dev = device_from_arg(a.device)
m = SharedNeuroModel(cfg, False).to(dev)
load_weights(m, a.checkpoint, False)
m.eval()


def emb(split):
    Z, y = [], []
    for b in loader(cfg['data']['visual_manifest'], split, cfg['data']['batch_size'], 0, False):
        b = move_batch(b, dev)
        _, _, z, _ = m.encode(b, 'eeg')
        Z.append(z.cpu().numpy())
        y.extend(b['category'])
    return np.concatenate(Z), np.asarray(y)


Xtr, ytr = emb('train')
Xv, yv = emb('val')
Xt, yt = emb('test')
cs = [float(x) for x in a.c_grid.split(',')]
val_scores = {}
best = None
for c in cs:
    clf = LogisticRegression(C=c, max_iter=5000).fit(Xtr, ytr)
    score = accuracy_score(yv, clf.predict(Xv))
    val_scores[c] = float(score)
    if best is None or score > best[0] or (score == best[0] and c < best[1]):
        best = (score, c)

# Hyperparameter selection uses validation only. The final probe is fitted on
# training examples only, exactly as described in the manuscript; validation
# is not merged into the fit before the single test evaluation.
clf = LogisticRegression(C=best[1], max_iter=5000).fit(Xtr, ytr)
test_acc = float(accuracy_score(yt, clf.predict(Xt)))
res = {'selected_C': best[1], 'validation_accuracy': best[0],
       'test_accuracy': test_acc, 'validation_grid': val_scores}
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
