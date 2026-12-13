"""DPO on a supervised Decoder checkpoint."""
import argparse
import copy
import logging
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from config.dpo_decoder import cfg
from rec.transformer.GR_Decoder import Decoder, GenRecDataLoader, GenRecDataset, evaluate
from rec.transformer.data.preference_dataset import PreferenceDataset
from rec.transformer.dpo import train_dpo_epoch
from utils.distributed import entrypoint, epoch as set_epoch, initialize, sampling, save, wrap
from utils.logger import create_exp_dir
from utils.run_log import log_parameters, start_log


def collate_pairs(rows):
    width = max(len(row["history"]) for row in rows)
    histories = torch.tensor([row["history"] + [0] * (width - len(row["history"])) for row in rows])
    targets = torch.tensor([row[key] for key in ("chosen", "rejected") for row in rows])
    return histories, targets


def preference_log_probs(model, batch, device):
    histories, targets = (tensor.to(device) for tensor in batch)
    histories = histories.repeat(2, 1)
    _, logits = model(histories, (histories != 0).long(), targets)
    scores = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(-1)
    return scores.chunk(2)


@entrypoint
def main(config, checkpoint):
    torch.manual_seed(config["seed"])
    device = initialize()
    config = create_exp_dir({**config, "training_method": "DPO", "lr": config["dpo_lr"],
                             "batch_size": config["dpo_batch_size"], "sft_checkpoint": str(checkpoint),
                             "effective_dropout_rate": 0.0, "exp_root": "runs/decoder-dpo"})
    start_log(config["log_path"], "Decoder DPO", config, device)
    policy = Decoder(config)
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    # DPO compares probabilities; identical checkpoints should start at zero margin.
    for layer in policy.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
    policy.to(device)
    reference = copy.deepcopy(policy).requires_grad_(False).eval()

    log_parameters(policy, "policy")
    log_parameters(reference, "reference")

    data = Path(config["dataset_path"])
    pairs = PreferenceDataset(data / "train/train.parquet", config["code_path"], config["max_len"],
                              pairs_per_click=config["pairs_per_click"], seed=config["seed"],
                              eos_token=config["eos_token_id"])
    train_loader = DataLoader(pairs, batch_size=config["dpo_batch_size"], **sampling(pairs, True),
                              num_workers=config["num_workers"], collate_fn=collate_pairs)
    logging.info("DPO pairs: %s", len(pairs))
    policy = wrap(policy, device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config["dpo_lr"])
    for epoch in range(config["dpo_epochs"]):
        set_epoch(train_loader, epoch)
        stats = train_dpo_epoch(policy, reference, train_loader, optimizer, config["dpo_beta"], device,
                                preference_log_probs)
        print(f"DPO epoch {epoch + 1}: {stats}")
        logging.info("DPO epoch %s: %s", epoch + 1, stats)

    # Only the final DPO epoch is selected; don't call it a validation-best model.
    output = Path(config["exp_dir"]) / "final_model.pth"
    save(policy, output)
    logging.info("Saved final DPO model: %s", output)
    test = GenRecDataset(data / "test/test.parquet", config["code_path"], config["max_len"], config["code_len"])
    eval_loader = GenRecDataLoader(test, batch_size=config["infer_size"], shuffle=False, shard_eval=True)
    hits, ndcgs = evaluate(policy, eval_loader, config["beam_size"], device)
    print(f"After DPO: {hits} {ndcgs}")
    logging.info("After DPO: %s %s", hits, ndcgs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Supervised Decoder state_dict")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("Decoder checkpoint 不存在")
    main(cfg, args.checkpoint.resolve())
