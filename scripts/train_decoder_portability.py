#!/usr/bin/env python
"""Fit only a decoder-specific 8-token soft-prefix projection for a second frozen LLM."""
import argparse, copy, torch
from pathlib import Path
from _common import *
from neurocomm.config import load_config
from neurocomm.models import SharedNeuroModel
from neurocomm.training import load_weights, move_batch
from neurocomm.utils import device_from_arg, seed_everything
p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--encoder-checkpoint',required=True); p.add_argument('--llm-name',default='deepseek-ai/deepseek-llm-7b-chat'); p.add_argument('--epochs',type=int,default=20); p.add_argument('--device'); a=p.parse_args(); cfg=load_config(a.config); seed_everything(13); dev=device_from_arg(a.device)
# Load source neural encoder without an LLM, then instantiate a fresh frozen target LLM/prefix.
base=SharedNeuroModel(cfg,False).to(dev); load_weights(base,a.encoder_checkpoint,False); base.eval(); [p.requires_grad_(False) for p in base.parameters()]
from neurocomm.models.text_decoder import FrozenCausalLMSoftPrefix
prefix=FrozenCausalLMSoftPrefix(cfg['model']['d_model'],cfg['model']['prefix_tokens'],a.llm_name).to(dev); [p.requires_grad_(False) for p in prefix.lm.parameters()]; opt=torch.optim.AdamW(prefix.proj.parameters(),lr=3e-4,weight_decay=1e-2)
dl=loader(cfg['data']['visual_manifest'],'train',cfg['data']['batch_size'],0,True)
for ep in range(a.epochs):
    vals=[]
    for b in dl:
        b=move_batch(b,dev)
        with torch.no_grad(): _,_,z,_=base.encode(b,'eeg')
        loss=prefix.training_loss(z,b['target_text'],cfg['evaluation']['max_generation_tokens']); opt.zero_grad(); loss.backward(); opt.step(); vals.append(float(loss))
    print(ep+1,sum(vals)/len(vals))
out=Path('runs/decoder_portability'); out.mkdir(parents=True,exist_ok=True); torch.save({'prefix':prefix.proj.state_dict(),'llm_name':a.llm_name,'config':cfg},out/'deepseek_prefix.pt'); print('saved',out/'deepseek_prefix.pt')
