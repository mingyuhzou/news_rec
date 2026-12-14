"""Use the shared SID training and evaluation loops with a causal model."""
import os

from config.decoder import cfg
from rec.transformer.GR_T5 import GenRecDataLoader, GenRecDataset, evaluate, main
from rec.transformer.model.Decoder import Decoder


if __name__ == "__main__":
    if os.environ.get("NEWS_REC_DECODER_RUN_DIR"):
        cfg["fixed_exp_dir"] = os.environ["NEWS_REC_DECODER_RUN_DIR"]
    main(cfg, Decoder)
