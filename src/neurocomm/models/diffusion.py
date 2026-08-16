import math
import torch
from torch import nn
import torch.nn.functional as F

def timestep_embedding(t,dim):
    half=dim//2; f=torch.exp(-math.log(10000)*torch.arange(half,device=t.device)/max(half-1,1)); x=t.float()[:,None]*f[None]; e=torch.cat([x.sin(),x.cos()],1); return F.pad(e,(0,dim-e.shape[1]))

def cosine_betas(n,s=0.008):
    x=torch.linspace(0,n,n+1); ac=torch.cos(((x/n)+s)/(1+s)*math.pi/2)**2; ac=ac/ac[0]; return (1-ac[1:]/ac[:-1]).clamp(1e-5,0.999)

class ResBlock(nn.Module):
    def __init__(self,c,t_dim,neural_dim=256,heads=8):
        super().__init__(); self.n1=nn.GroupNorm(8,c); self.c1=nn.Conv1d(c,c,3,padding=1); self.t=nn.Linear(t_dim,c); self.attn=nn.MultiheadAttention(c,heads,batch_first=True,kdim=neural_dim,vdim=neural_dim); self.n2=nn.GroupNorm(8,c); self.c2=nn.Conv1d(c,c,3,padding=1)
    def forward(self,x,te,h=None,hmask=None):
        y=self.c1(F.silu(self.n1(x)))+self.t(te)[:,:,None]
        if h is not None:
            q=y.transpose(1,2)
            key_padding_mask=(~hmask) if hmask is not None else None
            a,_=self.attn(q,h,h,key_padding_mask=key_padding_mask)
            y=y+a.transpose(1,2)
        y=self.c2(F.silu(self.n2(y)))
        return x+y

class ConditionalUNet1D(nn.Module):
    """Residual U-Net with six residual blocks and cross-attention to neural states."""
    def __init__(self,mel_bins=80,base=128,t_dim=256,neural_dim=256):
        super().__init__(); self.t_dim=t_dim; self.inp=nn.Conv1d(mel_bins*2,base,3,padding=1)
        self.d1=ResBlock(base,t_dim,neural_dim); self.down1=nn.Conv1d(base,base*2,4,2,1); self.d2=ResBlock(base*2,t_dim,neural_dim); self.down2=nn.Conv1d(base*2,base*4,4,2,1); self.mid=ResBlock(base*4,t_dim,neural_dim)
        self.up2=nn.ConvTranspose1d(base*4,base*2,4,2,1); self.u2=ResBlock(base*2,t_dim,neural_dim); self.up1=nn.ConvTranspose1d(base*2,base,4,2,1); self.u1=ResBlock(base,t_dim,neural_dim); self.outblock=ResBlock(base,t_dim,neural_dim); self.out=nn.Conv1d(base,mel_bins,3,padding=1)
    def forward(self,y_t,t,coarse,h,hmask):
        te=timestep_embedding(t,self.t_dim); x=self.inp(torch.cat([y_t,coarse],-1).transpose(1,2)); s1=self.d1(x,te,h,hmask); s2=self.d2(self.down1(s1),te,h,hmask); m=self.mid(self.down2(s2),te,h,hmask)
        x=self.up2(m); x=F.interpolate(x,size=s2.shape[-1],mode='linear',align_corners=False)+s2; x=self.u2(x,te,h,hmask); x=self.up1(x); x=F.interpolate(x,size=s1.shape[-1],mode='linear',align_corners=False)+s1; x=self.u1(x,te,h,hmask); x=self.outblock(x,te,h,hmask); return self.out(x).transpose(1,2)

class DiffusionRefiner(nn.Module):
    def __init__(self,mel_bins=80,base=128,t_dim=256,neural_dim=256,steps=1000):
        super().__init__(); self.steps=steps; self.net=ConditionalUNet1D(mel_bins,base,t_dim,neural_dim); b=cosine_betas(steps); a=1-b; ab=torch.cumprod(a,0); self.register_buffer('betas',b); self.register_buffer('alphas',a); self.register_buffer('abar',ab)
    def q_sample(self,y0,t,noise):
        a=self.abar[t][:,None,None]; return a.sqrt()*y0+(1-a).sqrt()*noise
    def loss(self,y0,coarse,h=None,hmask=None):
        B=y0.shape[0]; t=torch.randint(0,self.steps,(B,),device=y0.device); noise=torch.randn_like(y0); yt=self.q_sample(y0,t,noise)
        h_detached=h.detach() if h is not None else None
        pred=self.net(yt,t,coarse.detach(),h_detached,hmask)
        return F.mse_loss(pred,noise)
    @torch.no_grad()
    def ddim_sample(self,coarse,h=None,hmask=None,n_steps=50,eta=0.0):
        y=torch.randn_like(coarse); ts=torch.linspace(self.steps-1,0,n_steps,device=y.device).long()
        for i,tv in enumerate(ts):
            t=torch.full((y.shape[0],),int(tv),device=y.device,dtype=torch.long); eps=self.net(y,t,coarse,h,hmask); ab=self.abar[t][:,None,None]; x0=(y-(1-ab).sqrt()*eps)/ab.sqrt().clamp_min(1e-8)
            if i==len(ts)-1: y=x0; break
            tn=torch.full_like(t,int(ts[i+1])); abn=self.abar[tn][:,None,None]; y=abn.sqrt()*x0+(1-abn).sqrt()*eps
        return y
