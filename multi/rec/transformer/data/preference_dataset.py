"""Pair clicked and unclicked SID targets from the same impression."""
import random

import pandas as pd
from torch.utils.data import Dataset

from rec.utils.tf_processor import item2code


class PreferenceDataset(Dataset):
    def __init__(self, dataset_path, code_path, max_len, pairs_per_click=1, seed=2025, eos_token=1):
        item_to_code, _ = item2code(code_path)
        data = pd.read_parquet(dataset_path)
        missing = {"history", "click", "unclick"}.difference(data.columns)
        if missing:
            raise ValueError(f"DPO dataset is missing columns: {sorted(missing)}. Run preprocessData.py first.")

        rng = random.Random(seed)
        self.samples = []

        def mapped(items):
            return [item for item in map(int, items) if item in item_to_code]

        for row in data.itertuples(index=False):
            history_items = mapped(row.history[-max_len:])
            clicked = mapped(row.click)
            clicked_set = set(clicked)
            unclicked = [item for item in mapped(row.unclick) if item not in clicked_set]
            if not history_items or not clicked or not unclicked:
                continue
            history = [token for item in history_items for token in item_to_code[item]]
            for chosen in clicked:
                for _ in range(pairs_per_click):
                    rejected = rng.choice(unclicked)
                    self.samples.append({"history": history, "chosen": item_to_code[chosen] + [eos_token],
                                         "rejected": item_to_code[rejected] + [eos_token]})

        if not self.samples:
            raise ValueError("No DPO pairs found. Every preference sample needs valid history, click and unclick items.")

    def __getitem__(self, index):
        return self.samples[index]

    def __len__(self):
        return len(self.samples)
