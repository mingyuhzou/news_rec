"""One local model replica per GPU; torchrun only encodes, never preprocesses."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

from config.common import cfg
from utils.artifacts import publish


def shard_indices(size, rank, world):
    return list(range(rank, size, world))


def merge_rows(parts, expected_ids, dim):
    rows = sorted((row for part in parts for row in part), key=lambda row: row["position"])
    if [r["position"] for r in rows] != list(range(len(expected_ids))):
        raise ValueError("Missing or duplicate shard positions")
    for row, item_id in zip(rows, expected_ids):
        if row["item_id"] != item_id or len(row["embedding"]) != dim:
            raise ValueError("Embedding ID/dimension mismatch")
        if not all(__import__("math").isfinite(x) for x in row["embedding"]):
            raise ValueError("Nonfinite embedding")
    return [{"item_id": r["item_id"], "embedding": r["embedding"]} for r in rows]


def load_encoder(device):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer
    import transformers
    from transformers import Qwen2Config
    from transformers.cache_utils import Cache, DynamicCache
    from transformers.modeling_attn_mask_utils import (
        _prepare_4d_attention_mask, _prepare_4d_attention_mask_for_sdpa,
        _prepare_4d_causal_attention_mask, _prepare_4d_causal_attention_mask_for_sdpa,
    )
    if torch.__version__.split("+")[0] != "2.3.1" or transformers.__version__ != "4.46.3":
        raise RuntimeError("Target environment requires torch2.3.1 / transformers4.46.3")
    root = Path(cfg["emb_model_path"])
    if not root.is_dir():
        raise FileNotFoundError(f"Local cache absent: {root}; no download fallback")
    if cfg["encoder"] == "stella":
        modules = json.loads((root / "modules.json").read_text())
        dense = next(m for m in modules if m["type"] == "sentence_transformers.models.Dense")
        if dense["path"] != "2_Dense_1024":
            raise ValueError("必须使用官方 2_Dense_1024 投影，禁止截断")
        projection = json.loads((root / dense["path"] / "config.json").read_text())
        if (projection["in_features"], projection["out_features"]) != (1536, 1024):
            raise ValueError("Invalid Stella projection")
    # Stella produces nonfinite embeddings in FP16 on the V100 image.
    dtype = torch.float32 if cfg["encoder"] == "stella" else torch.float16
    model = SentenceTransformer(
        str(root), device=device, local_files_only=True,
        trust_remote_code=cfg["encoder"] == "stella",
        revision=cfg["encoder_revision"],
        config_kwargs=({"use_memory_efficient_attention": False, "unpad_inputs": False}
                       if cfg["encoder"] == "stella" else None),
        model_kwargs={"torch_dtype": dtype, "attn_implementation": "eager"},
    ).to(dtype=dtype).eval()
    model.max_seq_length = 512
    model.default_prompt_name = None  # news are documents, not retrieval queries
    model[0].auto_model.config.use_cache = False
    if model.get_sentence_embedding_dimension() != cfg["embedding_dim"]:
        raise ValueError("Loaded encoder dimension mismatch")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.sample < 0 or args.batch_size < 1:
        parser.error("sample >= 0 and batch-size > 0 required")
    import numpy as np
    import pandas as pd
    import torch
    import torch.distributed as dist
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("gloo")
    output = Path(cfg["embed_path"]) / (
        f"sample_{args.sample}.parquet" if args.sample else "item_emb_title.parquet")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"拒绝覆盖 {output}; use --overwrite")
    mapping = np.load(cfg["item_dict"], allow_pickle=True).item()
    news_path = Path(cfg["raw_data_path"]) / cfg["file_name"] / "news.tsv"
    with news_path.open() as handle:
        news = [(row[0], row[3]) for row in csv.reader(handle, delimiter="\t")]
    if len({n for n, _ in news}) != len(news):
        raise ValueError("Duplicate news IDs")
    if args.sample:
        news = news[:args.sample]
    ids = [mapping[n] for n, _ in news]
    # Downstream SID array is indexed by item_id - 1; reject gaps, never silently shift.
    if not args.sample and ids != list(range(1, len(ids) + 1)):
        raise ValueError("News mapping not contiguous in original news order")
    indices = shard_indices(len(news), rank, world)
    model = load_encoder(f"cuda:{local}")
    rows = []
    for start in range(0, len(indices), args.batch_size):
        positions = indices[start:start + args.batch_size]
        vectors = model.encode([news[i][1] for i in positions], prompt="",
                               normalize_embeddings=True, show_progress_bar=False)
        for position, vector in zip(positions, vectors):
            rows.append({"position": position, "item_id": ids[position],
                         "embedding": vector.astype("float32").tolist()})
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = [tempfile.mkdtemp(prefix=".encode-", dir=output.parent) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(directory, src=0)
    part = Path(directory[0]) / f"{rank}.json"
    part.write_text(json.dumps(rows))
    if world > 1:
        dist.barrier()
    if rank == 0:
        parts = [json.loads((Path(directory[0]) / f"{r}.json").read_text()) for r in range(world)]
        merged = merge_rows(parts, ids, cfg["embedding_dim"])
        publish(output, lambda p: pd.DataFrame(merged).to_parquet(p, index=False), args.overwrite)
        print(f"Saved {len(merged)} rows x {cfg['embedding_dim']}: {output}")
        for r in range(world):
            (Path(directory[0]) / f"{r}.json").unlink()
        Path(directory[0]).rmdir()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
