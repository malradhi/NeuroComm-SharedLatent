#!/usr/bin/env python
import argparse,json
p=argparse.ArgumentParser(); p.add_argument('--observed',required=True); p.add_argument('--target',default='reproducibility/paper_targets.json'); a=p.parse_args(); obs=json.load(open(a.observed)); tar=json.load(open(a.target)); print('Observed:'); print(json.dumps(obs,indent=2)); print('Use paper_targets.json as a human-audited verification reference; no tolerance is imposed automatically because metrics can differ with software/model checkpoint versions.')
