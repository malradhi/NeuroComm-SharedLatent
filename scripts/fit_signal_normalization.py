#!/usr/bin/env python
"""Fit signal standardization statistics on training rows only.

The script updates a split manifest with ``signal_stats_path``.  The dataset
loader applies those statistics lazily, so validation/test samples never
contribute normalization statistics.

Modes
-----
channel:
    One per-channel mean/std shared by all rows. Use for fixed-channel ZuCo or
    visual EEG manifests.
subject-channel:
    Per-subject, per-channel statistics for subjects represented in training.
    Rows from a completely held-out subject use a scalar global training
    fallback because electrode identities do not correspond across people.
global:
    One scalar mean/std from all training signal values.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_signal(p):
    x=np.load(p)
    if x.ndim != 2:
        raise ValueError(f'{p}: expected [channels,time], got {x.shape}')
    return np.asarray(x,dtype=np.float64)


def channel_stats(rows):
    sums=sumsq=count=None
    for p in rows.signal_path:
        x=load_signal(p)
        if sums is None:
            sums=np.zeros((x.shape[0],1)); sumsq=np.zeros_like(sums); count=np.zeros_like(sums)
        if x.shape[0] != sums.shape[0]:
            raise ValueError('channel mode requires a fixed number/order of channels')
        sums += x.sum(1,keepdims=True); sumsq += (x*x).sum(1,keepdims=True); count += x.shape[1]
    mean=sums/np.maximum(count,1); var=sumsq/np.maximum(count,1)-mean*mean
    return mean.astype('float32'),np.sqrt(np.maximum(var,1e-12)).astype('float32')


def global_stats(rows):
    s=ss=0.; n=0
    for p in rows.signal_path:
        x=load_signal(p); s+=x.sum(); ss+=(x*x).sum(); n+=x.size
    mean=s/max(n,1); var=ss/max(n,1)-mean*mean
    return np.asarray(mean,dtype='float32'),np.asarray(np.sqrt(max(var,1e-12)),dtype='float32')

p=argparse.ArgumentParser()
p.add_argument('--manifest',required=True)
p.add_argument('--output')
p.add_argument('--stats-dir',default='data/processed/normalization')
p.add_argument('--mode',choices=['channel','subject-channel','global'],required=True)
a=p.parse_args()
df=pd.read_csv(a.manifest)
if 'split' not in df or not (df.split.astype(str)=='train').any():
    raise ValueError('manifest must contain a non-empty training split')
out=Path(a.stats_dir); out.mkdir(parents=True,exist_ok=True)
train=df[df.split.astype(str)=='train']
name=Path(a.manifest).stem

if a.mode=='channel':
    mu,sd=channel_stats(train); path=out/f'{name}_signal_channel.npz'; np.savez(path,mean=mu,std=sd); df['signal_stats_path']=str(path)
elif a.mode=='global':
    mu,sd=global_stats(train); path=out/f'{name}_signal_global.npz'; np.savez(path,mean=mu,std=sd); df['signal_stats_path']=str(path)
else:
    gmu,gsd=global_stats(train); gp=out/f'{name}_signal_global_fallback.npz'; np.savez(gp,mean=gmu,std=gsd)
    paths={}
    for subject,sub in train.groupby(train.subject.astype(str)):
        try:
            mu,sd=channel_stats(sub)
        except ValueError:
            # Should not occur within one SWPD subject, but use global fallback
            # rather than fitting on validation/test data.
            continue
        sp=out/f'{name}_{subject}_signal_channel.npz'; np.savez(sp,mean=mu,std=sd); paths[str(subject)]=str(sp)
    df['signal_stats_path']=[paths.get(str(s),str(gp)) for s in df.subject]

output=Path(a.output or a.manifest); output.parent.mkdir(parents=True,exist_ok=True); df.to_csv(output,index=False)
print('updated',output,'mode=',a.mode,'train_rows=',len(train))
