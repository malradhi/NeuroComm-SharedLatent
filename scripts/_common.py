import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
import torch
from torch.utils.data import DataLoader
from neurocomm.data import ManifestDataset, collate_manifest

def loader(path,split,batch=8,workers=0,shuffle=False,dataset=None):
    return DataLoader(ManifestDataset(path,split,dataset),batch_size=batch,shuffle=shuffle,num_workers=workers,collate_fn=collate_manifest)
