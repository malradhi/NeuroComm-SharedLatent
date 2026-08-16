#!/usr/bin/env python
import argparse, numpy as np, torch
from _common import *
from neurocomm.config import load_config
from neurocomm.models import SharedNeuroModel
from neurocomm.models.alignment import SemanticProjector
from neurocomm.training import load_weights, move_batch
from neurocomm.metrics.latent import linear_cka,retrieval,true_shuffled_cosine
from neurocomm.utils import device_from_arg, seed_everything
p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--device'); p.add_argument('--projection-epochs',type=int,default=50); a=p.parse_args(); cfg=load_config(a.config); seed_everything(13); dev=device_from_arg(a.device); model=SharedNeuroModel(cfg,False).to(dev); load_weights(model,a.checkpoint,False); model.eval()
def collect(split):
    Z=[]; A=[]; ids=[]
    for mf,mod in [(cfg['data']['zuco_manifest'],'eeg'),(cfg['data']['visual_manifest'],'eeg'),(cfg['data']['swpd_manifest'],'seeg')]:
        for b in loader(mf,split,cfg['data']['batch_size'],0,False):
            b=move_batch(b,dev); _,_,z,_=model.encode(b,mod); Z.append(z.detach()); A.append(b['anchor']); ids += [str(x).strip().lower() for x in b['target_text']]
    return torch.cat(Z),torch.cat(A),np.array(ids)
trz,tra,_=collect('train'); tez,tea,ids=collect('test')
# Identical post-hoc evaluation projector for every representation condition; encoder stays frozen.
proj=SemanticProjector(cfg['model']['d_model'],cfg['model']['alignment_dim']).to(dev); opt=torch.optim.AdamW(proj.parameters(),lr=1e-3,weight_decay=1e-4)
for _ in range(a.projection_epochs):
    order=torch.randperm(len(trz),device=dev)
    for ix in order.split(128):
        q=proj(trz[ix]); target=torch.nn.functional.normalize(tra[ix],dim=-1); loss=(1-(q*target).sum(-1)).mean(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): q=proj(tez).cpu().numpy()
z=tez.cpu().numpy(); anchors=tea.cpu().numpy(); print('CKA(z, anchor)=',linear_cka(z,anchors)); print(retrieval(q,anchors,ids)); print('true/shuffled cosine=',true_shuffled_cosine(q,anchors))
