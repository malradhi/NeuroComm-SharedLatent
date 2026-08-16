#!/usr/bin/env python
import argparse, pandas as pd
from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from neurocomm.splits import *
p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--dataset',required=True,choices=['zuco','visual','swpd']); p.add_argument('--protocol',default=None); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=13); p.add_argument('--fold',type=int,default=0); p.add_argument('--held-out-subject'); p.add_argument('--val-subject'); a=p.parse_args(); df=pd.read_csv(a.manifest)
if a.dataset=='zuco':
    if a.protocol in ('loso','loso-sentence-disjoint'): out=split_zuco_loso(df,a.held_out_subject,a.protocol.endswith('sentence-disjoint'),a.val_subject)
    else: out=split_zuco_sentence(df,a.seed)
elif a.dataset=='visual': out=split_visual_grouped(df,a.seed)
else:
    if a.protocol in ('loso','loso-word-disjoint'): out=split_swpd_loso(df,a.held_out_subject,a.val_subject,a.protocol=='loso-word-disjoint')
    else: out=split_swpd_word_disjoint(df,a.fold) if a.protocol=='word-disjoint' else split_swpd_fold(df,a.fold)
Path(a.output).parent.mkdir(parents=True,exist_ok=True); out.to_csv(a.output,index=False); print(out.split.value_counts()); print('wrote',a.output)
