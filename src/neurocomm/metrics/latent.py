import numpy as np
from scipy.stats import spearmanr

def _norm(x): x=np.asarray(x,float); return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
def linear_cka(X,Y):
    X=np.asarray(X,float); Y=np.asarray(Y,float); X=X-X.mean(0); Y=Y-Y.mean(0); hs=np.linalg.norm(X.T@Y,'fro')**2; return float(hs/((np.linalg.norm(X.T@X,'fro')*np.linalg.norm(Y.T@Y,'fro'))+1e-12))
def retrieval(q,a,positive_ids=None,ks=(1,5,10)):
    q=_norm(q); a=_norm(a); sim=q@a.T; order=np.argsort(-sim,axis=1); ranks=[]
    if positive_ids is None: positive_ids=np.arange(len(q))
    for i in range(len(q)):
        pos=np.where(np.asarray(positive_ids)[order[i]]==positive_ids[i])[0]; ranks.append(int(pos.min())+1)
    out={f'R@{k}':100*np.mean(np.asarray(ranks)<=k) for k in ks}; out['MRR']=float(np.mean(1/np.asarray(ranks))); return out
def true_shuffled_cosine(q,a,seed=13):
    q=_norm(q); a=_norm(a); true=(q*a).sum(1); rng=np.random.default_rng(seed); sh=(q*a[rng.permutation(len(a))]).sum(1); return float(true.mean()),float(sh.mean())
def cross_modal_neighborhood(eeg_z,seeg_z,eeg_a,seeg_a):
    nz=_norm(eeg_z)@_norm(seeg_z).T; sa=_norm(eeg_a)@_norm(seeg_a).T; rho,p=spearmanr(nz.ravel(),sa.ravel()); return {'spearman_rho':float(rho),'p':float(p),'n_pairs':int(nz.size)}
