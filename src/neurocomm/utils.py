import hashlib, json, os, random
from pathlib import Path
import numpy as np
import torch

def seed_everything(seed: int, deterministic: bool = True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try: torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception: pass

def lengths_to_mask(lengths, max_len=None):
    lengths = torch.as_tensor(lengths, dtype=torch.long)
    max_len = int(max_len or lengths.max().item())
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,'w',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False)

def device_from_arg(arg=None):
    if arg: return torch.device(arg)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
