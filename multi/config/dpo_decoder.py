"""Offline preference fine-tuning for the GPT-style SID recommender."""
from config.decoder import cfg as decoder

cfg = {
    **decoder,
    "dpo_beta": 0.1,
    "dpo_lr": 1e-5,
    "dpo_epochs": 3,
    "dpo_batch_size": 32,  # per GPU; chosen and rejected make 64 sequences
    "pairs_per_click": 1,
    "num_workers": 0,
}
