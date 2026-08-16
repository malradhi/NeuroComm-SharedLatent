import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

def rank_biserial_abs(d):
    d=np.asarray(d,float); d=d[d!=0]
    if not len(d): return 0.0
    r=rankdata(np.abs(d)); return float(abs((r[d>0].sum()-r[d<0].sum())/r.sum()))
def paired_participant_test(df):
    p=df.groupby('participant')[['proposed','comparator']].mean(); d=(p.proposed-p.comparator).to_numpy(); w=wilcoxon(d,alternative='two-sided',zero_method='wilcox'); return {'statistic':float(w.statistic),'p':float(w.pvalue),'r_rb_abs':rank_biserial_abs(d),'n_participants':len(d),'mean_delta':float(d.mean())}
def holm(pvals):
    p=np.asarray(pvals,float); m=len(p); order=np.argsort(p); adj=np.empty(m); running=0
    for rank,idx in enumerate(order): running=max(running,(m-rank)*p[idx]); adj[idx]=min(running,1.0)
    return adj.tolist()
def hierarchical_bootstrap_ci(df,n_boot=10000,seed=13,alpha=.05):
    """Hierarchical CI for the mean participant-level paired difference.

    """
    rng=np.random.default_rng(seed); parts=df.participant.astype(str).unique(); vals=[]
    if not len(parts): raise ValueError('No participants available for bootstrap')
    for _ in range(n_boot):
        sampled=rng.choice(parts,size=len(parts),replace=True); participant_means=[]
        for p in sampled:
            s=df[df.participant.astype(str)==p]
            ii=rng.integers(0,len(s),len(s)); z=s.iloc[ii]
            participant_means.append(float((z.proposed-z.comparator).mean()))
        vals.append(float(np.mean(participant_means)))
    return [float(np.quantile(vals,alpha/2)),float(np.quantile(vals,1-alpha/2))]
