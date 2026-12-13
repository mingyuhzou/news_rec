from tqdm import tqdm
import torch
import torch.distributed as dist
import torch.optim as optim
import os
import logging
from rec.transformer.data.tf_dataset import GenRecDataset, GenRecDataLoader
from config.tf import cfg
from rec.transformer.model.T5 import T5
from utils.logger import create_exp_dir
from utils.run_log import log_parameters, start_log
from utils.distributed import active, initialize, wrap, unwrap, epoch as set_epoch, mean, save, entrypoint, primary


def train(model,train_loader,optimizer,device):
    model.train()
    total_loss=0
    for batch in tqdm(train_loader,desc="Training"):
        input_ids=batch["history"].to(device)
        attention_mask=batch["attention_masks"].to(device)
        labels=batch["target"].to(device)

        optimizer.zero_grad()
        loss,_=model(input_ids,attention_mask,labels)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()
    return mean(total_loss/len(train_loader), device)

@torch.inference_mode()
def evaluate(model, eval_loader, beam_size, device):
    model = unwrap(model)  # No DDP collectives inside generation; shard lengths can differ.
    model.eval()
    topk = (1, 10, 20)
    totals = torch.zeros(1 + 2 * len(topk), dtype=torch.float64, device=device)
    discount = torch.arange(2, beam_size + 2, device=device, dtype=torch.float64).log2().reciprocal()
    code_len = model.code_len
    world = dist.get_world_size() if active() else 1

    for batch in tqdm(eval_loader, desc=f"Evaluating ({world} ranks)", disable=not primary()):
        ids = batch["history"].to(device)
        mask = batch["attention_masks"].to(device)
        labels = batch["target"][:, :code_len].to(device)
        size = ids.size(0)
        preds = model.generate(input_ids=ids, attention_mask=mask, num_beams=beam_size,
                               num_return_sequences=beam_size)
        preds = preds[:, 1:1 + code_len].reshape(size, beam_size, code_len)
        matched = (preds == labels[:, None]).all(dim=-1)
        hits = matched.sum(dim=0)
        totals[0] += size
        for i, k in enumerate(topk):
            totals[1 + 2 * i] += hits[:k].sum()
            totals[2 + 2 * i] += (hits[:k] * discount[:k]).sum()

    if active():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    count, *scores = totals.tolist()
    if not count:
        raise ValueError("Evaluation dataset is empty")
    return ({f"Hit@{k}": scores[2 * i] / count for i, k in enumerate(topk)},
            {f"NDCG@{k}": scores[2 * i + 1] / count for i, k in enumerate(topk)})



@entrypoint
def main(cfg, model_cls=T5):
    num_epochs = cfg["num_epochs"]
    if num_epochs < 1:
        raise ValueError("num_epochs must be positive")
    cfg = create_exp_dir(cfg)
    device = initialize()
    start_log(cfg["log_path"], f"{cfg['model_name']} supervised training", cfg, device)

    # Initialize model
    model = model_cls(cfg)
    print(model.n_parameters)
    log_parameters(model)

    train_dataset = GenRecDataset(
        dataset_path=os.path.join(cfg['dataset_path'], 'train/train.parquet'),
        code_path=cfg['code_path'],
        max_len=cfg['max_len'],
        code_len=cfg['code_len'],
    )
    test_dataset = GenRecDataset(
        dataset_path=os.path.join(cfg['dataset_path'],'test/test.parquet'),
        code_path=cfg['code_path'],
        max_len=cfg['max_len'],
        code_len=cfg['code_len'],
    )

    train_dataloader = GenRecDataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True)
    test_dataloader = GenRecDataLoader(test_dataset, batch_size=cfg['infer_size'], shuffle=False, shard_eval=True)

    # optimizer
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])

    # Train the model
    model = wrap(model, device)
    best_ndcg = float('-inf')
    early_stop_counter = 0

    for epoch in range(num_epochs):
        set_epoch(train_dataloader, epoch)
        logging.info(f"Epoch {epoch + 1}/{cfg['num_epochs']}")
        train_loss = train(model, train_dataloader, optimizer, device)
        logging.info(f"Training loss: {train_loss}")
        # Evaluate the model
        if epoch == 0 or epoch + 1 == num_epochs:
            avg_recalls, avg_ndcgs = evaluate(model, test_dataloader,cfg['beam_size'], device)
            logging.info(f"Validation Dataset: {avg_recalls}")
            logging.info(f"Validation Dataset: {avg_ndcgs}")

            if avg_ndcgs['NDCG@20'] > best_ndcg:
                best_ndcg = avg_ndcgs['NDCG@20']
                save(model, cfg['save_path'])
                logging.info(f"Best model saved to {cfg['save_path']}")


if __name__ == "__main__":
    if os.environ.get("NEWS_REC_T5_RUN_DIR"):
        cfg["fixed_exp_dir"] = os.environ["NEWS_REC_T5_RUN_DIR"]
    main(cfg)
