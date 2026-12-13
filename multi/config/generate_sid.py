import os
from config.common import cfg as config
cfg={
    'sid_method':'RQ-VAE',
    "in_dim": config["embedding_dim"],
    "num_emb_list": [ 256,256,256 ],
    "beta": 0.25,
    "layers": [512, 256, 128],
    "quant_loss_weight": 1.0,
    "e_dim": 128,
    "dropout_prob": 0.0,
    "bn": False,
    "loss_type": "mse",
    "kmeans_init": True,
    "kmeans_iters": 100,
    "sk_epsilons": [ 0.0, 0.0, 0.003 ],
    "sk_iters": 50,

    "data_path": os.path.join(config['embed_path'],'item_emb_title.parquet'),
    "embed_path":config['embed_path'],
    "batch_size": 4096,
    "num_workers": 4,

    "learner": "AdamW",
    "lr": 1e-3,
    "lr_scheduler_type": "linear",
    "warmup_epochs": 50,
    "eval_step": 20,
    "device": "cuda:0",
    "save_limit": 50,
    "ckpt_dir": os.path.join(config["data_path"],"ckpt"),
    "epochs": 1000,
    "weight_deacy": 1e-4,

    "log_dir": config['log_dir'],
}
