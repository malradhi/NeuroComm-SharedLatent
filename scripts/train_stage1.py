#!/usr/bin/env python
import argparse, random, math, torch
from pathlib import Path
from torch.utils.data import DataLoader
from _common import *
from neurocomm.config import load_config, save_config
from neurocomm.models import SharedNeuroModel
from neurocomm.data import ManifestDataset, collate_manifest, UniqueTargetBatchSampler
from neurocomm.training import stage1_epoch, save_checkpoint
from neurocomm.utils import seed_everything, device_from_arg

class BalancedSemanticLoader:
    """Equal-probability ZuCo/visual semantic batches; each source batch has unique target identities."""
    def __init__(self,a,b,seed=13): self.a=a; self.b=b; self.seed=seed; self.epoch=0
    def __len__(self): return 2*max(len(self.a),len(self.b))
    def __iter__(self):
        rng=random.Random(self.seed+self.epoch); self.epoch+=1; ia=iter(self.a); ib=iter(self.b)
        for _ in range(len(self)):
            usea=rng.random()<.5; src='a' if usea else 'b'
            try: yield next(ia if usea else ib)
            except StopIteration:
                if usea: ia=iter(self.a); yield next(ia)
                else: ib=iter(self.b); yield next(ib)

def make_dl(ds,batch,workers,shuffle,seed):
    bs=UniqueTargetBatchSampler(ds,batch,shuffle,seed); return DataLoader(ds,batch_sampler=bs,num_workers=workers,collate_fn=collate_manifest)

p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--device'); a=p.parse_args(); cfg=load_config(a.config); seed_everything(a.seed); dev=device_from_arg(a.device); out=Path(cfg['experiment']['output_dir'])/f'seed{a.seed}'; out.mkdir(parents=True,exist_ok=True); save_config(cfg,out/'config.yaml')
b=cfg['data']['batch_size']; w=cfg['data']['num_workers']
ztr=ManifestDataset(cfg['data']['zuco_manifest'],'train'); vtr=ManifestDataset(cfg['data']['visual_manifest'],'train'); strn=ManifestDataset(cfg['data']['swpd_manifest'],'train')
zv=ManifestDataset(cfg['data']['zuco_manifest'],'val'); vv=ManifestDataset(cfg['data']['visual_manifest'],'val'); sv=ManifestDataset(cfg['data']['swpd_manifest'],'val')
eeg=BalancedSemanticLoader(make_dl(ztr,b,w,True,a.seed),make_dl(vtr,b,w,True,a.seed+1),a.seed); seeg=make_dl(strn,b,w,True,a.seed+2)
eegv=BalancedSemanticLoader(make_dl(zv,b,w,False,a.seed),make_dl(vv,b,w,False,a.seed+1),a.seed); seegv=make_dl(sv,b,w,False,a.seed+2)
model=SharedNeuroModel(cfg,with_text_decoder=True).to(dev); params=[p for p in model.parameters() if p.requires_grad]; opt=torch.optim.AdamW(params,lr=cfg['training']['stage1_lr'],weight_decay=cfg['training']['weight_decay'])
updates_per_epoch=math.ceil(max(len(eeg),len(seeg))/cfg['training']['grad_accum_steps']); total=max(1,updates_per_epoch*cfg['training']['max_epochs']); warm=max(1,int(cfg['training']['warmup_fraction']*total))
def lr_lambda(step):
    if step<warm: return (step+1)/warm
    prog=(step-warm)/max(total-warm,1); return 0.5*(1+math.cos(math.pi*min(max(prog,0),1)))
sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda); best=1e99; bad=0
for epoch in range(1,cfg['training']['max_epochs']+1):
    tr=stage1_epoch(model,eeg,seeg,opt,dev,cfg,True,sched); va=stage1_epoch(model,eegv,seegv,opt,dev,cfg,False,None); print(f'epoch={epoch} train={tr:.6f} val={va:.6f}')
    if va<best: best=va; bad=0; save_checkpoint(model,opt,epoch,out/'best_stage1.pt',cfg,sched,{'best_val':best})
    else: bad+=1
    if bad>=cfg['training']['patience']: break
