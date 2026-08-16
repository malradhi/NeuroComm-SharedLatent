import sys, types
import torch
from torch import nn


class FakeTokenizer:
    pad_token_id = None
    eos_token_id = 2
    bos_token_id = 1
    eos_token = '<eos>'
    pad_token = None
    @classmethod
    def from_pretrained(cls,*a,**k): return cls()
    def __call__(self,texts,padding=False,truncation=True,max_length=63,add_special_tokens=False):
        seqs=[]
        for t in texts:
            ids=[3+(ord(c)%7) for c in str(t)][:max_length]
            seqs.append(ids)
        return {'input_ids':seqs}
    def batch_decode(self,ids,skip_special_tokens=True):
        return ['decoded' for _ in range(ids.shape[0])]


class FakeOut:
    def __init__(self,loss=None,logits=None,past=None): self.loss=loss; self.logits=logits; self.past_key_values=past


class FakeLM(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(16,8); self.head=nn.Linear(8,16)
    @classmethod
    def from_pretrained(cls,*a,**k): return cls()
    def get_input_embeddings(self): return self.emb
    def forward(self,input_ids=None,inputs_embeds=None,attention_mask=None,labels=None,use_cache=False,past_key_values=None):
        x=self.emb(input_ids) if inputs_embeds is None else inputs_embeds
        logits=self.head(x)
        loss=None
        if labels is not None:
            # causal shift like HF models
            sl=logits[:,:-1].reshape(-1,logits.shape[-1]); yl=labels[:,1:].reshape(-1)
            loss=nn.functional.cross_entropy(sl,yl,ignore_index=-100)
        return FakeOut(loss,logits,past=())


def test_soft_prefix_target_mask_and_generation(monkeypatch):
    fake=types.ModuleType('transformers')
    fake.AutoTokenizer=FakeTokenizer; fake.AutoModelForCausalLM=FakeLM
    monkeypatch.setitem(sys.modules,'transformers',fake)
    from neurocomm.models.text_decoder import FrozenCausalLMSoftPrefix
    m=FrozenCausalLMSoftPrefix(4,2,'fake')
    z=torch.randn(2,4,requires_grad=True)
    loss=m.training_loss(z,['abc','x'],max_length=6)
    assert torch.isfinite(loss)
    loss.backward()
    assert m.proj[0].weight.grad is not None
    assert all(p.grad is None for p in m.lm.parameters())
    out=m.generate_greedy(z.detach(),max_new_tokens=2)
    assert out==['decoded','decoded']
