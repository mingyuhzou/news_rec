from os.path import join
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
from config.model_cache import LOCAL_PATH, REVISION
encoder = os.environ.get("NEWS_ENCODER", "stella")
if encoder not in ("stella", "minilm"):
    raise ValueError("NEWS_ENCODER must be stella or minilm")
namespace = "stella_en_1.5B_v5_1024" if encoder == "stella" else "minilm_384"
data_path = ROOT_DIR / "data" / namespace

cfg={
    "data_path":data_path,
    "raw_data_path": (ROOT_DIR / os.environ.get("NEWS_REC_RAW_DIR", "tmp")).resolve(),
    "encoder": encoder,
    "embedding_dim": 1024 if encoder == "stella" else 384,
    "encoder_revision": REVISION if encoder == "stella" else None,
    'file_name':'MINDlarge_train',
    "train_data_path": join(data_path,'train'),
    "test_data_path": join(data_path,'test'),
    "emb_model_path": str(ROOT_DIR / os.environ.get("NEWS_REC_STELLA_LOCAL_DIR", LOCAL_PATH)) if encoder == "stella" else str(ROOT_DIR / "tmp/all-MiniLM-L6-v2"),
    "log_dir":join(ROOT_DIR,"log",namespace),
    "embed_path":join(ROOT_DIR,'emb',namespace),
    "user_dict":join(data_path,'user_dict.npy'),
    "item_dict":join(data_path,'item_dict.npy'),
    "user_split_seed": 2025,
    "test_user_ratio": 0.2,
    'news_file':os.path.join(data_path,'news.parquet'),

    'code2item':os.path.join(data_path,'code2item.npy'),

    'eval_data':os.path.join(data_path,'dev','test_df.parquet'),
    'metric':os.path.join(data_path,'dev','metric.parquet'),
}
