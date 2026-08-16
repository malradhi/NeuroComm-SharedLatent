import torch
from neurocomm.models.adapters import ModalityAdapter
from neurocomm.models.conformer import ConformerEncoder
from neurocomm.models.pooling import MaskedAttentionPool

def test_core_shapes():
    B,C,T,d=2,8,100,32; x=torch.randn(B,C,T); coords=torch.randn(B,C,3); cm=torch.ones(B,C,dtype=torch.bool); tm=torch.ones(B,T,dtype=torch.bool)
    ad=ModalityAdapter(d,stride=5); u,m=ad(x,coords,cm,tm); assert u.shape[0]==B and u.shape[-1]==d; enc=ConformerEncoder(2,d,4,64,15,.0); h=enc(u,m); z=MaskedAttentionPool(d)(h,m); assert z.shape==(B,d)
