import math
import torch
from torch import nn

class FeedForward(nn.Module):
    def __init__(self,d,ff,drop):
        super().__init__(); self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,ff),nn.SiLU(),nn.Dropout(drop),nn.Linear(ff,d),nn.Dropout(drop))
    def forward(self,x): return self.net(x)

class RelativeSelfAttention(nn.Module):
    """MHA with learned clipped relative-position bias. Verify against the original experiment before archival release."""
    def __init__(self,d,heads,drop=0.1,max_rel=128):
        super().__init__(); assert d%heads==0; self.h=heads; self.dk=d//heads; self.max_rel=max_rel
        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d); self.drop=nn.Dropout(drop); self.norm=nn.LayerNorm(d)
        self.rel=nn.Embedding(2*max_rel+1,heads)
    def forward(self,x,mask):
        z=self.norm(x); B,T,D=z.shape; q,k,v=self.qkv(z).chunk(3,-1)
        q=q.view(B,T,self.h,self.dk).transpose(1,2); k=k.view(B,T,self.h,self.dk).transpose(1,2); v=v.view(B,T,self.h,self.dk).transpose(1,2)
        scores=(q@k.transpose(-1,-2))/math.sqrt(self.dk)
        pos=torch.arange(T,device=x.device); rel=(pos[None,:]-pos[:,None]).clamp(-self.max_rel,self.max_rel)+self.max_rel
        bias=self.rel(rel).permute(2,0,1)[None]; scores=scores+bias
        scores=scores.masked_fill(~mask[:,None,None,:], torch.finfo(scores.dtype).min)
        a=torch.softmax(scores,dim=-1); a=torch.nan_to_num(a); y=(self.drop(a)@v).transpose(1,2).contiguous().view(B,T,D)
        return x+self.out(y)

class ConvModule(nn.Module):
    def __init__(self,d,kernel=31,drop=0.1):
        super().__init__(); self.norm=nn.LayerNorm(d); self.pw1=nn.Conv1d(d,2*d,1); self.dw=nn.Conv1d(d,d,kernel,padding=kernel//2,groups=d)
        self.bn=nn.BatchNorm1d(d); self.pw2=nn.Conv1d(d,d,1); self.drop=nn.Dropout(drop)
    def forward(self,x):
        y=self.norm(x).transpose(1,2); a,b=self.pw1(y).chunk(2,1); y=a*torch.sigmoid(b); y=self.dw(y); y=self.bn(y); y=torch.nn.functional.silu(y); y=self.pw2(y).transpose(1,2); return x+self.drop(y)

class ConformerBlock(nn.Module):
    def __init__(self,d=256,heads=8,ff=1024,kernel=31,drop=0.1):
        super().__init__(); self.ff1=FeedForward(d,ff,drop); self.attn=RelativeSelfAttention(d,heads,drop); self.conv=ConvModule(d,kernel,drop); self.ff2=FeedForward(d,ff,drop); self.norm=nn.LayerNorm(d)
    def forward(self,x,mask):
        x=x+0.5*self.ff1(x); x=self.attn(x,mask); x=self.conv(x); x=x+0.5*self.ff2(x); x=self.norm(x); return x*mask[...,None]

class ConformerEncoder(nn.Module):
    def __init__(self,n=6,d=256,heads=8,ff=1024,kernel=31,drop=0.1):
        super().__init__(); self.blocks=nn.ModuleList([ConformerBlock(d,heads,ff,kernel,drop) for _ in range(n)])
    def forward(self,x,mask):
        for b in self.blocks: x=b(x,mask)
        return x
