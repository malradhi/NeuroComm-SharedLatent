import numpy as np
from scipy.stats import pearsonr

def mel_l1(pred,ref,mask=None):
    d=np.abs(np.asarray(pred)-np.asarray(ref)); return float(d[mask].mean()) if mask is not None else float(d.mean())
def mel_pearson(pred,ref):
    a=np.asarray(pred).ravel(); b=np.asarray(ref).ravel(); return float(pearsonr(a,b).statistic)
def intelligibility(ref_wav,pred_wav,sr=16000):
    from pystoi import stoi
    n=min(len(ref_wav),len(pred_wav)); return {'STOI':float(stoi(ref_wav[:n],pred_wav[:n],sr,extended=False)),'eSTOI':float(stoi(ref_wav[:n],pred_wav[:n],sr,extended=True))}
