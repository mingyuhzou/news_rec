"""Architecture-independent DPO update and distributed metrics."""
import torch
import torch.distributed as dist
from torch.nn import functional as F
from tqdm import tqdm

from utils.distributed import active, primary


def train_dpo_epoch(policy, reference, train_loader, optimizer, beta, device, scorer):
    policy.train()
    reference.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    for batch in tqdm(train_loader, desc="DPO training", disable=not primary()):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            ref_pos, ref_neg = scorer(reference, batch, device)
        pos, neg = scorer(policy, batch, device)
        margin = beta * ((pos - neg) - (ref_pos - ref_neg))
        loss = -F.logsigmoid(margin).mean()
        loss.backward()
        optimizer.step()
        totals[0] += loss.detach() * margin.numel()
        totals[1] += (margin > 0).sum()
        totals[2] += margin.detach().sum()
        totals[3] += margin.numel()
    if active():
        dist.all_reduce(totals)
    loss, correct, margin, count = totals.tolist()
    if not count:
        raise ValueError("DPO dataset is empty")
    return {"loss": loss / count, "preference_accuracy": correct / count, "reward_margin": margin / count}
