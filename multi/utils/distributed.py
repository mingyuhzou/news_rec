"""Shared torchrun lifecycle for the hand-written recommendation trainers."""
import functools
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler


def active():
    return dist.is_available() and dist.is_initialized()


def primary():
    return not active() or dist.get_rank() == 0


def initialize():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not active():
        dist.init_process_group(
            "nccl" if torch.cuda.is_available() else "gloo",
            timeout=timedelta(hours=2),
        )
    return torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")


def unwrap(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def wrap(model, device):
    model.to(device)
    if not active():
        return model
    return DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=False,
    )


def sampling(dataset, shuffle):
    # Full evaluation is intentionally performed once on rank 0.
    if active() and shuffle:
        if len(dataset) < dist.get_world_size():
            raise ValueError("训练样本数必须至少等于进程数")
        return dict(sampler=DistributedSampler(dataset, shuffle=True, drop_last=True),
                    shuffle=False)
    return dict(shuffle=shuffle)


def epoch(loader, index):
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(index)


def mean(value, device):
    values = torch.tensor([value], dtype=torch.float64, device=device)
    if active():
        dist.all_reduce(values)
        values /= dist.get_world_size()
    return values.item()


def save(model, path):
    if primary():
        torch.save(unwrap(model).state_dict(), path)
    if active():
        dist.barrier()


def rank0_evaluation(fn):
    @functools.wraps(fn)
    def run(model, *args, **kwargs):
        result = [fn(unwrap(model), *args, **kwargs) if primary() else None]
        if active():
            dist.broadcast_object_list(result, src=0)
        return result[0]
    return run


def entrypoint(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        initialize()
        if not primary():
            # Suppress duplicate prints/progress and file logs in worker ranks.
            import logging
            import sys
            sys.stdout = open(os.devnull, "w")
            sys.stderr = open(os.devnull, "w")
            logging.disable(logging.CRITICAL)
        try:
            return fn(*args, **kwargs)
        finally:
            if active():
                dist.destroy_process_group()
    return run
