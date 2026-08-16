import math
import torch
from torch import nn
from neurocomm.utils import lengths_to_mask

class ModalityAdapter(nn.Module):
    def __init__(self,d_model=256,stride=1,kernel=7):
        super().__init__(); self.stride=stride
        self.temporal=nn.Conv1d(1,d_model,kernel_size=kernel,stride=stride,padding=kernel//2)
        self.coord=nn.Sequential(nn.Linear(3,d_model),nn.GELU(),nn.Linear(d_model,d_model))
        self.score=nn.Sequential(nn.Linear(d_model,d_model//2),nn.Tanh(),nn.Linear(d_model//2,1))
        self.norm=nn.LayerNorm(d_model)
    def forward(self,x,coords,channel_mask,time_mask):
        B,C,T=x.shape; y=self.temporal(x.reshape(B*C,1,T)).transpose(1,2); Tp=y.shape[1]; y=y.reshape(B,C,Tp,-1)
        c=self.coord(coords)[:,:,None,:]; h=y+c; s=self.score(h).squeeze(-1)
        s=s.masked_fill(~channel_mask[:,:,None], torch.finfo(s.dtype).min); a=torch.softmax(s,dim=1)
        u=(a[...,None]*h).sum(1); u=self.norm(u)
        lengths=time_mask.sum(1); new_lengths=torch.div(lengths+self.stride-1,self.stride,rounding_mode='floor').clamp(max=Tp); m=lengths_to_mask(new_lengths,Tp).to(x.device)
        return u,m
