"""Independent configuration for the GPT-style SID recommender."""
from config.common import cfg as common
from config.generate_code import cfg as sid_output
from config.generate_sid import cfg as sid

# The shared SID tokenizer reserves 256 IDs per position, including the suffix.
SID_CODE_LEN = len(sid["num_emb_list"]) + 1
SID_TOKEN_STRIDE = 256
BOS_TOKEN_ID = 2 + SID_CODE_LEN * SID_TOKEN_STRIDE  # after PAD, EOS and all SID tokens

cfg = {
    "model_name": "Decoder",

    # 训练与评估
    "batch_size": 288,  # 每卡训练 batch
    "infer_size": 64,  # 每卡评估 batch
    "num_epochs": 5,
    "lr": 1e-4,
    "seed": 2025,
    "beam_size": 32,

    # Decoder 架构
    "num_layers": 4,
    "d_model": 384,
    "d_ff": 1536,
    "num_heads": 6,
    "dropout_rate": 0.1,

    # 数据与 SID token
    "max_len": 50,  # 历史新闻数上限
    "dataset_path": common["data_path"],
    "code_path": sid_output["output_file"],
    "sid_method": sid["sid_method"],
    "code_len": SID_CODE_LEN,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "bos_token_id": BOS_TOKEN_ID,
    "vocab_size": BOS_TOKEN_ID + 1,
}
