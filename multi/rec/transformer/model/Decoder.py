"""Causal SID recommendation using a randomly initialized GPT-2 backbone."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.code_len = config["code_len"]
        self.pad = config["pad_token_id"]
        self.bos = config["bos_token_id"]
        self.model = GPT2LMHeadModel(GPT2Config(
            vocab_size=config["vocab_size"], n_embd=config["d_model"],
            n_layer=config["num_layers"], n_head=config["num_heads"],
            n_inner=config["d_ff"], n_positions=config["max_len"] * self.code_len + self.code_len + 2,
            resid_pdrop=config["dropout_rate"], embd_pdrop=config["dropout_rate"],
            attn_pdrop=config["dropout_rate"], pad_token_id=self.pad,
            bos_token_id=self.bos, eos_token_id=config["eos_token_id"],
        ))

    @property
    def n_parameters(self):
        count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        embeddings = self.model.get_input_embeddings().weight.numel()
        return (f"#Embedding parameters: {embeddings}\n"
                f"#Non-embedding parameters: {count - embeddings}\n"
                f"#Total trainable parameters: {count}")

    def forward(self, input_ids, attention_mask, labels):
        # Collator supplies right-padded history and the separate [SID, EOS] target.
        lengths = attention_mask.sum(dim=1)
        width = int(lengths.max().item())
        inputs = F.pad(input_ids[:, :width], (1, labels.size(1)), value=self.pad)
        inputs[:, 0] = self.bos
        positions = lengths[:, None] + torch.arange(labels.size(1), device=labels.device)
        inputs.scatter_(1, positions + 1, labels)
        mask = torch.arange(inputs.size(1), device=inputs.device) <= positions[:, -1:] + 1
        hidden = self.model.transformer(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
        # Predict only target SID and EOS, using the preceding position for each.
        selected = hidden.gather(1, positions[:, :, None].expand(-1, -1, hidden.size(-1)))
        logits = self.model.lm_head(selected)
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten()), logits

    def generate(self, input_ids, attention_mask, num_beams, num_return_sequences):
        # Beam search requires left padding; the last prefix token must be real.
        lengths = attention_mask.sum(dim=1)
        width = int(lengths.max().item())
        src = torch.arange(width + 1, device=input_ids.device) - (width - lengths[:, None])
        history = F.pad(input_ids[:, :width], (1, 0), value=self.bos)
        mask = src >= 0
        prefix = history.gather(1, src.clamp_min(0)).masked_fill(~mask, self.pad)
        generated = self.model.generate(
            input_ids=prefix, attention_mask=mask.long(), num_beams=num_beams,
            num_return_sequences=num_return_sequences, min_new_tokens=self.code_len,
            max_new_tokens=self.code_len + 1,
        )
        # Shared evaluator expects one start token before the generated SID.
        suffix = generated[:, prefix.size(1):]
        return F.pad(suffix, (1, 0), value=self.bos)
