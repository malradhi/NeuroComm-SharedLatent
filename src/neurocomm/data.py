from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _load_array(path):
    path = Path(path)
    if path.suffix == '.npy': return np.load(path)
    if path.suffix == '.npz':
        z=np.load(path); return z[z.files[0]]
    if path.suffix in {'.pt','.pth'}:
        x=torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(x, torch.Tensor): return x.numpy()
        if isinstance(x, dict):
            for k in ('array','signal','eeg','mel','coords'):
                if k in x: return np.asarray(x[k])
    raise ValueError(f'Unsupported array file: {path}')

class ManifestDataset(Dataset):
    def __init__(self, manifest, split=None, dataset=None):
        self.df=pd.read_csv(manifest)
        if split is not None: self.df=self.df[self.df.split.astype(str)==str(split)]
        if dataset is not None: self.df=self.df[self.df.dataset.astype(str)==str(dataset)]
        self.df=self.df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r=self.df.iloc[i]
        signal=np.asarray(_load_array(r.signal_path), dtype=np.float32)
        if signal.ndim != 2: raise ValueError(f'signal must be [C,T], got {signal.shape}')
        # Apply training-split normalization lazily when the manifest provides
        # precomputed statistics. This keeps raw/preprocessed arrays immutable
        # while guaranteeing that validation/test statistics never leak into training.
        sp=r.get('signal_stats_path', None)
        if isinstance(sp, str) and sp:
            st=np.load(sp)
            mu=np.asarray(st['mean'], dtype=np.float32)
            sd=np.asarray(st['std'], dtype=np.float32)
            signal=(signal-mu)/(sd+1e-8)

        coords=np.zeros((signal.shape[0],3), np.float32)
        if isinstance(r.get('coords_path', None), str) and r.coords_path:
            coords=np.asarray(_load_array(r.coords_path), dtype=np.float32)
            # Coordinates are interpreted only within the recording montage;
            # they are not used as a direct scalp-to-intracranial correspondence.
            mu=coords.mean(0,keepdims=True); sd=coords.std(0,keepdims=True)
            coords=(coords-mu)/(sd+1e-8)
        out={'signal':torch.from_numpy(signal), 'coords':torch.from_numpy(coords),
             'target_text':str(r.get('target_text','')), 'subject':str(r.get('subject','')),
             'sample_id':str(r.get('sample_id',i)), 'dataset':str(r.get('dataset','')),
             'modality':str(r.get('modality','eeg'))}
        ap=r.get('anchor_path', None)
        if isinstance(ap,str) and ap:
            out['anchor']=torch.from_numpy(np.asarray(_load_array(ap),dtype=np.float32).reshape(-1))
        mp=r.get('mel_path', None)
        if isinstance(mp,str) and mp:
            mel=np.asarray(_load_array(mp),dtype=np.float32)
            if mel.ndim==2 and mel.shape[0]==80 and mel.shape[1]!=80: mel=mel.T
            out['mel']=torch.from_numpy(mel)
        for k in ('category','sentence_id','word_id','image_id','block_id'):
            if k in r.index and not pd.isna(r[k]): out[k]=r[k]
        return out

def collate_manifest(batch):
    B=len(batch); max_c=max(x['signal'].shape[0] for x in batch); max_t=max(x['signal'].shape[1] for x in batch)
    sig=torch.zeros(B,max_c,max_t); coords=torch.zeros(B,max_c,3); cm=torch.zeros(B,max_c,dtype=torch.bool); tm=torch.zeros(B,max_t,dtype=torch.bool)
    for i,x in enumerate(batch):
        c,t=x['signal'].shape; sig[i,:c,:t]=x['signal']; coords[i,:c]=x['coords']; cm[i,:c]=True; tm[i,:t]=True
    out={'signal':sig,'coords':coords,'channel_mask':cm,'time_mask':tm,
         'target_text':[x['target_text'] for x in batch], 'subject':[x['subject'] for x in batch],
         'sample_id':[x['sample_id'] for x in batch], 'dataset':[x['dataset'] for x in batch],
         'modality':[x['modality'] for x in batch]}
    if all('anchor' in x for x in batch): out['anchor']=torch.stack([x['anchor'] for x in batch])
    if any('mel' in x for x in batch):
        nmel=max(x.get('mel',torch.zeros(0,80)).shape[0] for x in batch); mel=torch.zeros(B,nmel,80); mm=torch.zeros(B,nmel,dtype=torch.bool)
        for i,x in enumerate(batch):
            if 'mel' in x: t=x['mel'].shape[0]; mel[i,:t]=x['mel']; mm[i,:t]=True
        out['mel']=mel; out['mel_mask']=mm
    for k in ('category','sentence_id','word_id','image_id','block_id'):
        if any(k in x for x in batch): out[k]=[x.get(k,None) for x in batch]
    return out


class UniqueTargetBatchSampler(torch.utils.data.Sampler):
    """Batch sampler that never places duplicate linguistic target identities in one batch."""
    def __init__(self, dataset, batch_size, shuffle=True, seed=13):
        self.dataset=dataset; self.batch_size=batch_size; self.shuffle=shuffle; self.seed=seed; self.epoch=0
        # Works for ManifestDataset and Subset-like objects exposing df.
        if not hasattr(dataset,'df'): raise TypeError('UniqueTargetBatchSampler requires dataset.df')
        self.targets=dataset.df.target_text.fillna('').astype(str).str.strip().str.lower().tolist()
    def __len__(self): return (len(self.targets)+self.batch_size-1)//self.batch_size
    def __iter__(self):
        import random
        rng=random.Random(self.seed+self.epoch); self.epoch+=1
        by={}
        for i,t in enumerate(self.targets): by.setdefault(t,[]).append(i)
        keys=list(by);
        if self.shuffle: rng.shuffle(keys); [rng.shuffle(by[k]) for k in keys]
        queues=[by[k][:] for k in keys]; batches=[]
        while any(queues):
            active=[j for j,q in enumerate(queues) if q]
            if self.shuffle: rng.shuffle(active)
            batch=[]
            for j in active:
                if len(batch)>=self.batch_size: break
                batch.append(queues[j].pop())
            if batch: batches.append(batch)
        if self.shuffle: rng.shuffle(batches)
        yield from batches
