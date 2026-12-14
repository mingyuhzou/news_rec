"""复用原评估函数，只加载用户指定的可信 state_dict，不训练。"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("t5", "decoder"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model-config", type=Path, help="Use the architecture saved in this run's config.json")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("checkpoint 不存在")

    import torch
    import torch.distributed as dist
    from utils.distributed import active, initialize, primary
    if args.model == "t5":
        from rec.transformer import GR_T5 as entry
        model_cls = entry.T5
        dataset_cls = entry.GenRecDataset
        loader_cls = entry.GenRecDataLoader
    else:
        from rec.transformer import GR_Decoder as entry
        model_cls = entry.Decoder
        dataset_cls = entry.GenRecDataset
        loader_cls = entry.GenRecDataLoader
    cfg = entry.cfg.copy()
    if args.model_config:
        saved = json.loads(args.model_config.read_text())
        if saved.get("model_name") != cfg["model_name"]:
            parser.error("checkpoint 配置与选择的模型架构不符")
        keys = ("num_layers", "num_decoder_layers", "d_model", "d_ff", "num_heads", "d_kv", "dropout_rate",
                "feed_forward_proj", "vocab_size", "bos_token_id", "pad_token_id", "eos_token_id", "max_len",
                "code_len")
        cfg.update({key: saved[key] for key in keys if key in saved})
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.model == "t5":
        # Legacy runs may have used 1025 rows; use their actual vocabulary size.
        cfg["vocab_size"] = state["model.shared.weight"].shape[0]
    device = initialize()
    model = model_cls(cfg)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    dataset = dataset_cls(
        dataset_path=str(Path(cfg["dataset_path"]) / "test/test.parquet"),
        code_path=cfg["code_path"], max_len=cfg["max_len"], code_len=cfg["code_len"],
    )
    loader = loader_cls(dataset, batch_size=cfg["infer_size"], shuffle=False, shard_eval=True)
    try:
        with torch.no_grad():
            result = entry.evaluate(model, loader, cfg["beam_size"], device)
            if primary():
                print(result)
    finally:
        if active():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
