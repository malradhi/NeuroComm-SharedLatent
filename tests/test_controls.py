import torch
from neurocomm.controls import apply_control


def test_controls_respect_padding():
    x=torch.arange(2*3*10,dtype=torch.float32).reshape(2,3,10)
    mask=torch.tensor([[1,1,1,1,1,0,0,0,0,0],[1,1,1,1,1,1,1,0,0,0]],dtype=torch.bool)
    n=apply_control(x,'noise',mask)
    t=apply_control(x,'temporal_permutation',mask,block_size=2)
    assert torch.all(n[0,:,5:]==0) and torch.all(n[1,:,7:]==0)
    assert torch.all(t[0,:,5:]==0) and torch.all(t[1,:,7:]==0)
