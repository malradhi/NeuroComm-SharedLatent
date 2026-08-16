#!/usr/bin/env python
import argparse, pandas as pd, json
from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from neurocomm.stats import paired_participant_test,holm,hierarchical_bootstrap_ci
p=argparse.ArgumentParser(); p.add_argument('--semantic',required=True); p.add_argument('--acoustic',required=True); p.add_argument('--latent',required=True); p.add_argument('--out',default='results/statistics.json'); p.add_argument('--bootstrap',type=int,default=10000); a=p.parse_args(); res={}; ps=[]
for name,path in [('semantic',a.semantic),('acoustic',a.acoustic),('latent',a.latent)]:
    df=pd.read_csv(path); r=paired_participant_test(df); r['ci95_delta']=hierarchical_bootstrap_ci(df,a.bootstrap); res[name]=r; ps.append(r['p'])
adj=holm(ps)
for k,padj in zip(res,adj): res[k]['p_holm']=padj
Path(a.out).parent.mkdir(parents=True,exist_ok=True); json.dump(res,open(a.out,'w'),indent=2); print(json.dumps(res,indent=2))
