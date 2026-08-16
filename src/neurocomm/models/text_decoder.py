import torch
from torch import nn


class FrozenCausalLMSoftPrefix(nn.Module):
    """Frozen causal LM conditioned by a learned neural soft prefix.

    The language model is never optimized. Only ``proj`` receives gradients.
    Targets are tokenized without automatically inserted BOS/EOS tokens because
    the architecture explicitly places the neural prefix immediately after a
    single BOS token. Padding positions are masked from both attention and loss.
    """

    def __init__(self, d_neural=256, prefix_tokens=8, model_name='mistralai/Mistral-7B-v0.1'):
        super().__init__()
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        # Use checkpoint-native precision when available; this is important for
        # fitting a frozen 7B model alongside the trainable neural modules.
        self.lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype='auto')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        for p in self.lm.parameters():
            p.requires_grad = False
        self.lm.eval()
        self.k = prefix_tokens
        d = self.lm.get_input_embeddings().embedding_dim
        self.proj = nn.Sequential(
            nn.Linear(d_neural, d_neural),
            nn.GELU(),
            nn.Linear(d_neural, prefix_tokens * d),
        )
        self.d = d

    def train(self, mode=True):
        super().train(mode)
        self.lm.eval()
        return self

    def prefix(self, z):
        return self.proj(z).view(z.shape[0], self.k, self.d)

    def _target_batch(self, texts, max_length, device):
        eos = self.tokenizer.eos_token_id
        if eos is None:
            raise ValueError('The causal LM tokenizer must define an EOS token.')
        enc = self.tokenizer(
            texts,
            padding=False,
            truncation=True,
            max_length=max(1, max_length - 1),
            add_special_tokens=False,
        )
        seqs = [list(ids) + [eos] for ids in enc['input_ids']]
        width = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos
        ids = torch.full((len(seqs), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, : len(seq)] = 1
        return ids, mask

    def training_loss(self, z, texts, max_length=64):
        ids, target_mask = self._target_batch(texts, max_length, z.device)
        bos_id = self.tokenizer.bos_token_id
        if bos_id is None:
            bos_id = self.tokenizer.eos_token_id
        bos = torch.full((z.shape[0], 1), bos_id, dtype=torch.long, device=z.device)
        emb = self.lm.get_input_embeddings()
        p = self.prefix(z).to(dtype=emb.weight.dtype)
        inputs = torch.cat([emb(bos), p, emb(ids)], dim=1)

        prefix_ignore = torch.full(
            (z.shape[0], 1 + self.k), -100, device=z.device, dtype=torch.long
        )
        target_labels = ids.masked_fill(~target_mask.bool(), -100)
        labels = torch.cat([prefix_ignore, target_labels], dim=1)
        attention_mask = torch.cat(
            [
                torch.ones((z.shape[0], 1 + self.k), dtype=torch.long, device=z.device),
                target_mask,
            ],
            dim=1,
        )
        return self.lm(
            inputs_embeds=inputs,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        ).loss

    @torch.no_grad()
    def generate_greedy(self, z, max_new_tokens=64):
        bos_id = self.tokenizer.bos_token_id
        if bos_id is None:
            bos_id = self.tokenizer.eos_token_id
        eos = self.tokenizer.eos_token_id
        emb = self.lm.get_input_embeddings()
        B = z.shape[0]
        bos = torch.full((B, 1), bos_id, dtype=torch.long, device=z.device)
        p = self.prefix(z).to(dtype=emb.weight.dtype)
        initial = torch.cat([emb(bos), p], 1)
        attn = torch.ones((B, 1 + self.k), dtype=torch.long, device=z.device)
        out = self.lm(inputs_embeds=initial, attention_mask=attn, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        seq = [nxt]
        done = nxt.squeeze(1).eq(eos)
        full_mask = torch.cat([attn, torch.ones((B, 1), dtype=torch.long, device=z.device)], 1)
        for _ in range(max_new_tokens - 1):
            out = self.lm(
                input_ids=nxt,
                attention_mask=full_mask,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            nxt = torch.where(done[:, None], torch.full_like(nxt, eos), nxt)
            seq.append(nxt)
            done |= nxt.squeeze(1).eq(eos)
            if bool(done.all()):
                break
            full_mask = torch.cat(
                [full_mask, torch.ones((B, 1), dtype=torch.long, device=z.device)], 1
            )
        ids = torch.cat(seq, 1)
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)
