import torch
from torch import nn
import torch.nn.functional as F
class SemanticProjector(nn.Module):
    def __init__(self,d=256,out=768):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,out))
    def forward(self,z): return F.normalize(self.net(z),dim=-1)
def alignment_loss(q,a,temperature=0.07,identities=None):
    q=F.normalize(q,dim=-1); a=F.normalize(a,dim=-1); logits=q@a.T/temperature
    if identities is None:
        labels=torch.arange(q.shape[0],device=q.device); return F.cross_entropy(logits,labels)
    # Multi-positive fallback: duplicate transcripts/sentences are positives, never negatives.
    ids=[str(x).strip().lower() for x in identities]; pos=torch.tensor([[u==v for v in ids] for u in ids],device=q.device,dtype=torch.bool)
    logden=torch.logsumexp(logits,dim=1); lognum=torch.logsumexp(logits.masked_fill(~pos,float('-inf')),dim=1); return -(lognum-logden).mean()
