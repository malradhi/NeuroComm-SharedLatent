#!/usr/bin/env python
"""
Input CSV columns: sample_id,subject,signal_path,audio_path,target_text,coords_path.
The signal must contain HFA [channels,time] at 100 Hz. This script computes manuscript-aligned 80-bin log-Mel targets.
"""
import argparse, pandas as pd, numpy as np, soundfile as sf, librosa
from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from neurocomm.preprocessing import log_mel
p=argparse.ArgumentParser(); p.add_argument('--index',required=True); p.add_argument('--out-dir',default='data/processed/swpd'); p.add_argument('--manifest',default='data/manifests/swpd_all.csv'); a=p.parse_args(); df=pd.read_csv(a.index); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); rows=[]
for _,r in df.iterrows():
    wav,sr=sf.read(r.audio_path); wav=np.asarray(wav,dtype=np.float32); wav=librosa.resample(wav,orig_sr=sr,target_sr=16000) if sr!=16000 else wav; mel=log_mel(wav); mp=out/(str(r.sample_id)+'_mel.npy'); wp=out/(str(r.sample_id)+'.wav'); np.save(mp,mel); sf.write(wp,wav,16000)
    d=r.to_dict(); d.update(dataset='swpd',modality='seeg',mel_path=str(mp),audio_path=str(wp),word_id=str(r.target_text).strip().lower()); rows.append(d)
pd.DataFrame(rows).to_csv(a.manifest,index=False); print('wrote',a.manifest,len(rows))
