#!/usr/bin/env python
"""Direct EEG↔sEEG semantic-neighborhood preservation analysis."""
import argparse, numpy as np
from _common import *
from neurocomm.config import load_config
from neurocomm.models import SharedNeuroModel
from neurocomm.training import load_weights, move_batch
from neurocomm.metrics.latent import cross_modal_neighborhood
from neurocomm.utils import device_from_arg
p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--device'); a=p.parse_args(); cfg=load_config(a.config); dev=device_from_arg(a.device); m=SharedNeuroModel(cfg,False).to(dev); load_weights(m,a.checkpoint,False); m.eval()
def collect(manifests,mod):
    Z=[]; A=[]
    for mf in manifests:
        for b in loader(mf,'test',cfg['data']['batch_size'],0,False):
            b=move_batch(b,dev); _,_,z,_=m.encode(b,mod); Z.append(z.cpu().numpy()); A.append(b['anchor'].cpu().numpy())
    return np.concatenate(Z),np.concatenate(A)
ez,ea=collect([cfg['data']['zuco_manifest'],cfg['data']['visual_manifest']],'eeg'); sz,sa=collect([cfg['data']['swpd_manifest']],'seeg'); print(cross_modal_neighborhood(ez,sz,ea,sa))
