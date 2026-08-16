from torch import nn
from .conformer import ConformerEncoder
class AcousticDecoder(nn.Module):
    def __init__(self,d=256,blocks=4,heads=8,ff=1024,kernel=31,drop=0.1,mel_bins=80):
        super().__init__(); self.net=ConformerEncoder(blocks,d,heads,ff,kernel,drop); self.out=nn.Linear(d,mel_bins)
    def forward(self,h,mask): return self.out(self.net(h,mask))
