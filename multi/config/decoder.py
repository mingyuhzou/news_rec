"""GPT-style SID recommender, initialized from scratch."""
from config.tf import cfg as t5

cfg = {
    **t5,
    "model_name": "Decoder",
    "batch_size": 80,  # per GPU; benchmark before raising it
    "infer_size": 16,
    "num_layers": 4,
    "d_model": 384,
    "d_ff": 1536,
    "num_heads": 6,
    "bos_token_id": t5["vocab_size"],
    "vocab_size": t5["vocab_size"] + 1,
}
