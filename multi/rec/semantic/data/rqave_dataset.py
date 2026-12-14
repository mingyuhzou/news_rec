import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
import numpy as np
class EmbDataset(Dataset):

    def __init__(self, data_path,**kwargs):
        self.data_path = data_path
        self.embedding=pd.read_parquet(data_path)['embedding'].values # array([array([...]), array([...]), ...], dtype=object)
        self.embedding =np.stack(self.embedding,axis=0) # [D,] ->[N,D]
        self.dim = self.embedding.shape[-1]
        from config.common import cfg
        from pathlib import Path
        if Path(data_path).resolve().parent != Path(cfg["embed_path"]).resolve():
            raise ValueError("拒绝读取其他模型命名空间 embedding")
        if self.dim != cfg["embedding_dim"]:
            raise ValueError("Embedding dimension does not match configured encoder")
    def __getitem__(self, index):
        emb=self.embedding[index]
        tensor_emb=torch.FloatTensor(emb)
        return tensor_emb
    def __len__(self):
        return len(self.embedding)
