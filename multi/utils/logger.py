import os
import json
import logging
from datetime import datetime
from utils.distributed import active, primary
import torch.distributed as dist

def create_exp_dir(cfg):
    if active() and not primary():
        shared = [None]
        dist.broadcast_object_list(shared, src=0)
        return shared[0]
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    exp_name = (
        f"{time_str}_"
        f"{cfg['model_name']}_"
        f"{cfg['sid_method']}_"
        f"lr{cfg['lr']}_"
        f"bs{cfg['batch_size']}_"
        f"beam{cfg['beam_size']}_"
        f"code{cfg['code_len']}"
    )

    exp_dir = cfg.get("fixed_exp_dir") or os.path.join(cfg.get("exp_root", "runs"), exp_name)
    os.makedirs(exp_dir, exist_ok=False)

    cfg["exp_dir"] = exp_dir
    cfg["log_path"] = os.path.join(exp_dir, "train.log")
    cfg["save_path"] = os.path.join(exp_dir, "best_model.pth")
    cfg["config_save_path"] = os.path.join(exp_dir, "config.json")

    with open(cfg["config_save_path"], "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4, ensure_ascii=False, default=str)

    if active():
        dist.broadcast_object_list([cfg], src=0)
    return cfg
