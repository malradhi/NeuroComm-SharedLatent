#!/usr/bin/env python
"""Standardize sentence-level ZuCo exports.
Required: sample_id,subject,signal_path,target_text,sentence_id,corpus,paradigm; optional coords_path.
"""
import argparse,pandas as pd,numpy as np
from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from neurocomm.preprocessing import lowpass_zero_phase
p=argparse.ArgumentParser(); p.add_argument('--index',required=True); p.add_argument('--out-dir',default='data/processed/zuco'); p.add_argument('--manifest',default='data/manifests/zuco_all.csv'); a=p.parse_args(); df=pd.read_csv(a.index); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); rows=[]
for _,r in df.iterrows():
    x=np.load(r.signal_path).astype(np.float32); x=x if x.shape[0]==105 else x.T
    if x.shape[0]!=105: raise ValueError(f'{r.sample_id}: expected 105 scalp channels, got {x.shape}')
    x=lowpass_zero_phase(x,500,40); path=out/(str(r.sample_id).replace('/','_')+'.npy'); np.save(path,x); d=r.to_dict(); d.update(dataset='zuco',modality='eeg',signal_path=str(path)); rows.append(d)
pd.DataFrame(rows).to_csv(a.manifest,index=False); print('wrote',a.manifest,len(rows))
