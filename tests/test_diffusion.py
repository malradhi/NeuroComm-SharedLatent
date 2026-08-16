import torch
from neurocomm.models.diffusion import DiffusionRefiner

def test_diffusion_loss_shape():
    B,T=2,32; y=torch.randn(B,T,80); h=torch.randn(B,T,32); m=torch.ones(B,T,dtype=torch.bool); d=DiffusionRefiner(80,32,64,32,20); loss=d.loss(y,y.clone(),h,m); assert loss.ndim==0 and torch.isfinite(loss)

def test_diffusion_mel_only_path():
    B,T=1,16
    y=torch.randn(B,T,80)
    d=DiffusionRefiner(80,32,64,32,20)
    loss=d.loss(y,y.clone(),None,None)
    out=d.ddim_sample(y,None,None,n_steps=3)
    assert torch.isfinite(loss)
    assert out.shape==y.shape and torch.isfinite(out).all()
