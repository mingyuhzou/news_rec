"""Consistent, rank-zero experiment headers; never dump the environment."""
import json
import logging
import os
import re

from utils.distributed import active, primary, unwrap
import torch.distributed as dist


_SECRET = re.compile(r"(?:password|passwd|secret|credential|authorization|cookie|ugi|api[_-]?key|(?:^|_)token$)", re.I)


def _safe(value):
    if isinstance(value, dict):
        return {key: ("<redacted>" if _SECRET.search(str(key)) else _safe(item))
                for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    return value


def start_log(path, stage, config, device, *, append=False):
    logging.basicConfig(filename=os.fspath(path) if primary() else os.devnull,
                        filemode="a" if append else "w", level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    if not primary():
        return
    logging.info("=== Run: %s ===", stage)
    logging.info("Runtime: device=%s, world_size=%d", device, dist.get_world_size() if active() else 1)
    logging.info("Configuration:\n%s", json.dumps(_safe(config), ensure_ascii=False, indent=2, sort_keys=True, default=str))


def log_parameters(model, role="model"):
    if not primary():
        return
    params = tuple(unwrap(model).parameters())
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    logging.info("Parameters (%s): total=%d, trainable=%d, frozen=%d", role, total, trainable, total - trainable)
