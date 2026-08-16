import numpy as np
import torch
from neurocomm.mel_normalization import normalize_mel, denormalize_mel


def test_mel_normalization_roundtrip():
    stats={'mean':np.arange(80,dtype=np.float32).reshape(1,1,-1),
           'std':np.full((1,1,80),2.0,dtype=np.float32)}
    x=torch.randn(2,7,80)
    y=normalize_mel(x,stats)
    z=denormalize_mel(y,stats)
    assert torch.allclose(x,z,atol=1e-5)
