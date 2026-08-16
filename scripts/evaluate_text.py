#!/usr/bin/env python
import argparse, pandas as pd
from pathlib import Path
from _common import *
from neurocomm.config import load_config
from neurocomm.models import SharedNeuroModel
from neurocomm.training import load_weights, move_batch
from neurocomm.metrics.text import text_metrics
from neurocomm.utils import device_from_arg, dump_json
p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--split',default='test'); p.add_argument('--dataset',default='zuco',choices=['zuco','visual']); p.add_argument('--device'); a=p.parse_args(); cfg=load_config(a.config); dev=device_from_arg(a.device); mf=cfg['data']['zuco_manifest'] if a.dataset=='zuco' else cfg['data']['visual_manifest']; dl=loader(mf,a.split,cfg['data']['batch_size'],0,False); model=SharedNeuroModel(cfg,True).to(dev); load_weights(model,a.checkpoint,False); model.eval(); pred=[]; ref=[]; ids=[]
for b in dl:
    b=move_batch(b,dev); _,_,z,_=model.encode(b,'eeg'); pred += model.text.generate_greedy(z,cfg['evaluation']['max_generation_tokens']); ref += b['target_text']; ids += b['sample_id']
met=text_metrics(pred,ref,cfg['evaluation']['bertscore_model']); out=Path('results')/f'{a.dataset}_{a.split}_text'; out.parent.mkdir(exist_ok=True); pd.DataFrame({'sample_id':ids,'reference':ref,'prediction':pred}).to_csv(str(out)+'.csv',index=False); dump_json(met,str(out)+'.json'); print(met)
