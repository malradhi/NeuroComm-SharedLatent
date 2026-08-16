#!/usr/bin/env python
import argparse, pandas as pd, numpy as np
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--manifests',nargs='+',required=True); p.add_argument('--model',default='sentence-transformers/LaBSE'); p.add_argument('--cache-dir',default='data/processed/labse'); a=p.parse_args()
from sentence_transformers import SentenceTransformer
m=SentenceTransformer(a.model); cache=Path(a.cache_dir); cache.mkdir(parents=True,exist_ok=True)
for mf in a.manifests:
    df=pd.read_csv(mf); texts=df.target_text.fillna('').astype(str).tolist(); vec=m.encode(texts,batch_size=64,normalize_embeddings=True,show_progress_bar=True); paths=[]
    for sid,v in zip(df.sample_id.astype(str),vec):
        path=cache/(sid.replace('/','_')+'.npy'); np.save(path,v.astype(np.float32)); paths.append(str(path))
    df['anchor_path']=paths; out=Path(mf); df.to_csv(out,index=False); print('updated',out)
