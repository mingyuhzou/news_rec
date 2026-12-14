"""Offline preference fine-tuning for the GPT-style SID recommender."""
from config.decoder import cfg as decoder

cfg = {
    **decoder,
    "dpo_beta": 0.1,
    "dpo_lr": 1e-5,
    "dpo_epochs": 3,
    "dpo_batch_size": 128,  # 每卡偏好对数；chosen 和 rejected 共 256 条序列
    "pairs_per_click": 1,
    "num_workers": 0,
}
