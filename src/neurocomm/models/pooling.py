import torch
from torch import nn
class MaskedAttentionPool(nn.Module):
    def __init__(self,d=256):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(self,h,mask):
        s=self.net(h).squeeze(-1).masked_fill(~mask,torch.finfo(h.dtype).min); a=torch.softmax(s,-1); a=torch.nan_to_num(a); return (a[...,None]*h).sum(1)
class MeanPool(nn.Module):
    def forward(self,h,mask): return (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
