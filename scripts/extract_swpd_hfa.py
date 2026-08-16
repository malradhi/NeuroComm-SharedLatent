#!/usr/bin/env python

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from neurocomm.preprocessing import hfa_envelope

p = argparse.ArgumentParser()
p.add_argument('--index', required=True)
p.add_argument('--out-index', default='data/manifests/swpd_hfa_index.csv')
p.add_argument('--out-dir', default='data/processed/swpd_hfa')
p.add_argument('--fs', type=float, default=1024.0)
p.add_argument('--low', type=float, default=70.0)
p.add_argument('--high', type=float, default=170.0)
p.add_argument('--line-freq', type=float, default=50.0)
p.add_argument('--window-ms', type=float, default=50.0)
p.add_argument('--hop-ms', type=float, default=10.0)
a = p.parse_args()

df = pd.read_csv(a.index)
required = {'sample_id', 'subject', 'signal_path', 'audio_path', 'target_text'}
missing = required - set(df.columns)
if missing:
    raise ValueError(f'Missing required columns: {sorted(missing)}')
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
rows = []
for _, r in df.iterrows():
    x = np.asarray(np.load(r.signal_path), dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f'{r.sample_id}: expected [channels,time], got {x.shape}')
    hfa = hfa_envelope(
        x, fs=a.fs, low=a.low, high=a.high, line_freq=a.line_freq,
        window_ms=a.window_ms, hop_ms=a.hop_ms,
    )
    hp = out / f"{str(r.sample_id).replace('/', '_')}_hfa.npy"
    np.save(hp, hfa)
    d = r.to_dict()
    d['signal_path'] = str(hp)
    rows.append(d)

out_index = Path(a.out_index)
out_index.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out_index, index=False)
print(f'wrote {out_index} with {len(rows)} HFA trials')
