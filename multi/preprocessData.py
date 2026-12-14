import argparse
import os
import re

import numpy as np
import pandas as pd
import polars as pl

from tqdm import tqdm
from os.path import join
from utils.artifacts import publish
from script.pdc.run_inputs import mind_input, Stop

from config.common import cfg


# =========================
# Process impression
# =========================

def process_impression(row):

    history = row["history"]

    if pd.isna(history):
        history_items = []
    else:
        history_items = str(history).split()


    click_items = []
    unclick_items = []


    impressions = row["impressions"]

    if not pd.isna(impressions):

        impressions = str(impressions).strip("[]")

        for item in re.split(r"[\s.]+", impressions):

            if not item:
                continue

            parts = item.rsplit("-", 1)

            if len(parts) != 2:
                continue

            news_id, label = parts


            if label == "1":
                click_items.append(news_id)

            elif label == "0":
                unclick_items.append(news_id)


    return (
        " ".join(history_items),
        click_items,
        unclick_items
    )



# =========================
# Save data
# =========================

def save_processed_data(
        train_df,
        test_df
):

    os.makedirs(
        cfg["train_data_path"],
        exist_ok=True
    )

    os.makedirs(
        cfg["test_data_path"],
        exist_ok=True
    )


    publish(join(cfg["train_data_path"], "train.parquet"), train_df.write_parquet, OVERWRITE)
    publish(join(cfg["test_data_path"], "test.parquet"), test_df.write_parquet, OVERWRITE)



def prepare_data(data_list):

    rows=[]

    for item in data_list:

        rows.append(
            {
                "user_id": item["user_id"],
                "history": item["history"],
                "target": item["target"],
                "click": item["click"],
                "unclick": item["unclick"]
            }
        )


    return pl.DataFrame(rows)


# =========================
# Main preprocess
# =========================

OVERWRITE = False


def preprocessData(skip_embedding=False, overwrite=False):
    global OVERWRITE
    OVERWRITE = overwrite
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Raw preprocessing must run once, not under torchrun")
    outputs = [cfg["user_dict"], cfg["item_dict"],
               join(cfg["train_data_path"], "train.parquet"),
               join(cfg["test_data_path"], "test.parquet")]
    if not overwrite and any(os.path.exists(p) for p in outputs):
        raise FileExistsError("预处理产物已存在；显式 --overwrite 才允许覆盖")
    os.makedirs(cfg["data_path"], exist_ok=True)

    print("="*50)
    print("Start preprocessing")
    print("="*50)


    data_path = cfg["raw_data_path"]


    # =========================
    # unzip
    # =========================

    print("[1/8] Checking zip file...")


    try:
        mind_input(data_path, check=False)  # explicit stage is local-only
    except Stop as error:
        raise SystemExit(str(error)) from None
    data_path = join(data_path, cfg["file_name"])



    # =========================
    # behavior
    # =========================

    print("[2/8] Loading behaviors.tsv...")


    behaviors = pd.read_csv(
        join(
            data_path,
            "behaviors.tsv"
        ),
        sep="\t",
        header=None,
        names=[
            "index",
            "user_id",
            "timestamp",
            "history",
            "impressions"
        ]
    )


    print(
        f"Loaded behaviors: {len(behaviors)}"
    )


    behaviors["timestamp"] = pd.to_datetime(
        behaviors["timestamp"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="coerce"
    )



    # =========================
    # impression
    # =========================

    print("[3/8] Processing impressions...")


    processed = behaviors.apply(
        process_impression,
        axis=1
    )


    behaviors["history"] = processed.apply(
        lambda x:x[0]
    )

    behaviors["click"] = processed.apply(
        lambda x:x[1]
    )

    behaviors["unclick"] = processed.apply(
        lambda x:x[2]
    )


    print("Impression processing finished")



    # =========================
    # user mapping
    # =========================

    print("[4/8] Building user mapping...")


    user_ids = (
        behaviors["user_id"]
        .unique()
        .tolist()
    )


    print(
        f"Number of users: {len(user_ids)}"
    )


    user2idx = {
        u:i+1
        for i,u in enumerate(user_ids)
    }


    behaviors["user_id"] = (
        behaviors["user_id"]
        .map(user2idx)
    )


    publish(cfg["user_dict"], lambda p: np.save(p, user2idx), overwrite)


    print("User mapping saved")



    # =========================
    # news mapping
    # =========================

    print("[5/8] Loading news.tsv...")


    news = pd.read_csv(
        join(
            data_path,
            "news.tsv"
        ),
        sep="\t",
        header=None,
        names=[
            "news_id",
            "category",
            "subcategory",
            "title",
            "abstract",
            "url",
            "title_entities",
            "abstract_entities"
        ]
    )


    print(
        f"Number of news: {len(news)}"
    )


    news_ids = (
        news["news_id"]
        .astype(str)
        .tolist()
    )


    # Only catalog items have titles and get embeddings/SIDs. map_history/map_list
    # below already filter IDs absent from this mapping.
    all_news = list(dict.fromkeys(news_ids))
    if len(all_news) != len(news_ids):
        raise ValueError("Duplicate news IDs in MIND news.tsv")


    print(
        f"Total items: {len(all_news)}"
    )


    news2idx = {
        n:i+1
        for i,n in enumerate(all_news)
    }


    publish(cfg["item_dict"], lambda p: np.save(p, news2idx), overwrite)


    print("Item mapping saved")



    # =========================
    # mapping
    # =========================

    print("[6/8] Mapping history/click/unclick...")


    def map_history(history):

        result=[]

        for item in history.split():

            if item in news2idx:

                result.append(
                    str(news2idx[item])
                )

        return " ".join(result)



    def map_list(items):

        return [
            news2idx[x]
            for x in items
            if x in news2idx
        ]



    behaviors["history"] = (
        behaviors["history"]
        .apply(map_history)
    )
    behaviors["click"] = (
        behaviors["click"]
        .apply(map_list)
    )
    behaviors["unclick"] = (
        behaviors["unclick"]
        .apply(map_list)
    )


    print("Mapping finished")



    # =========================
    # train test
    # =========================

    print("[7/8] Preparing train/test...")


    examples = []

    for _, row in behaviors.iterrows():
        history = row["history"].split()
        clicks = row["click"]
        unclicks = row["unclick"]

        # 测试指标需要一个 ground-truth click。
        if not history or not clicks:
            continue

        examples.append({
            "user_id": int(row["user_id"]),
            "history": history,
            "target": clicks[0],
            "click": clicks,
            "unclick": unclicks
        })

    # 按用户而不是按样本划分，保证同一用户不会同时出现在两侧。
    example_users = np.array(
        sorted({item["user_id"] for item in examples}),
        dtype=np.int64
    )
    rng = np.random.default_rng(cfg["user_split_seed"])
    rng.shuffle(example_users)

    test_user_count = max(
        1,
        int(round(len(example_users) * cfg["test_user_ratio"]))
    )
    test_users = set(example_users[:test_user_count].tolist())

    train_rows = [
        item for item in examples
        if item["user_id"] not in test_users
    ]
    test_rows = [
        item for item in examples
        if item["user_id"] in test_users
    ]

    print(f"Train users: {len(example_users) - len(test_users)}")
    print(f"Test users: {len(test_users)}")
    print(f"Train samples: {len(train_rows)}")
    print(f"Test samples: {len(test_rows)}")

    train_df = prepare_data(train_rows)
    test_df = prepare_data(test_rows)


    save_processed_data(
        train_df,
        test_df
    )

    print("Train/test saved")

    if skip_embedding:
        print("Skipping item embedding generation")
        return None
    raise RuntimeError("请使用 stage preprocess：单进程 raw 后独立八卡 embed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-embedding",
        action="store_true",
        help="only rebuild train/test parquet files"
    )
    args = parser.parse_args()
    preprocessData(skip_embedding=args.skip_embedding, overwrite=args.overwrite)
