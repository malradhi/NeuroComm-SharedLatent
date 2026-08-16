import torch
from torch import nn
from .adapters import ModalityAdapter
from .conformer import ConformerEncoder
from .pooling import MaskedAttentionPool, MeanPool
from .alignment import SemanticProjector, alignment_loss
from .acoustic_decoder import AcousticDecoder

class SharedNeuroModel(nn.Module):
    def __init__(self,cfg,with_text_decoder=True):
        super().__init__(); m=cfg['model']; self.cfg=cfg; d=m['d_model']; self.share=m.get('share_encoder',True); self.use_alignment=m.get('use_alignment',True)
        self.eeg_adapter=ModalityAdapter(d,m.get('eeg_stride',5)); self.seeg_adapter=ModalityAdapter(d,m.get('seeg_stride',1))
        def enc(): return ConformerEncoder(m['encoder_blocks'],d,m['heads'],m['ff_dim'],m['conv_kernel'],m['dropout'])
        if self.share: self.encoder=enc()
        else: self.eeg_encoder=enc(); self.seeg_encoder=enc()
        self.pool=MaskedAttentionPool(d); self.project=SemanticProjector(d,m.get('alignment_dim',768)); self.acoustic=AcousticDecoder(d,m['acoustic_decoder_blocks'],m['heads'],m['ff_dim'],m['conv_kernel'],m['dropout'],m['mel_bins'])
        self.text=None
        if with_text_decoder:
            from .text_decoder import FrozenCausalLMSoftPrefix
            self.text=FrozenCausalLMSoftPrefix(d,m['prefix_tokens'],m['llm_name'])
    def encode(self,batch,modality):
        adapter=self.eeg_adapter if modality=='eeg' else self.seeg_adapter; u,mask=adapter(batch['signal'],batch['coords'],batch['channel_mask'],batch['time_mask'])
        enc=self.encoder if self.share else (self.eeg_encoder if modality=='eeg' else self.seeg_encoder); h=enc(u,mask); z=self.pool(h,mask); q=self.project(z); return h,mask,z,q
    def forward_stage1(self,eeg,seeg):
        he,me,ze,qe=self.encode(eeg,'eeg'); hi,mi,zi,qi=self.encode(seeg,'seeg')
        lt=self.text.training_loss(ze,eeg['target_text'],self.cfg['evaluation']['max_generation_tokens']) if self.text is not None else ze.sum()*0
        pred=self.acoustic(hi,mi); tgt=seeg['mel']; n=min(pred.shape[1],tgt.shape[1]); valid=mi[:,:n] & seeg['mel_mask'][:,:n]; lm=(pred[:,:n]-tgt[:,:n]).abs(); lm=(lm*valid[...,None]).sum()/valid.sum().clamp_min(1)/pred.shape[-1]
        la=ze.sum()*0
        if self.use_alignment:
            q=torch.cat([qe,qi]); a=torch.cat([eeg['anchor'],seeg['anchor']]); la=alignment_loss(q,a,self.cfg['model']['alignment_temperature'],eeg['target_text']+seeg['target_text'])
        return {'text_loss':lt,'mel_loss':lm,'align_loss':la,'mel_pred':pred,'eeg_z':ze,'seeg_z':zi,'eeg_q':qe,'seeg_q':qi,'seeg_h':hi,'seeg_mask':mi}
