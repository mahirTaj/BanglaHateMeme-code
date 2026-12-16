"""
Stage 1 — build reproducible, stratified train/val/test splits.

Run:
    python -m mtl_finetune.prepare_data

Writes train.parquet / val.parquet / test.parquet into CFG.splits_dir. Each row
carries the resolved absolute image path, the OCR text, the gold target JSON
string, and the raw label columns (kept for per-task metric computation).
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

from mtl_finetune.config import CFG
from mtl_finetune import utils

# The model consumes only the image + OCR text, so Content/caption is not kept.
KEEP_COLS = [
    "abs_image_path",
    utils.COL_OCR,
    "target_text",
    # raw labels kept for evaluation
    utils.COL_HATE,
    utils.COL_PROTECTED,
    utils.COL_ATTACK,
    utils.COL_MEME,
    utils.COL_SUBCAT,
    "strat_key",
]


def _stratified_split(df: pd.DataFrame):
    """Two-step stratified split -> train / val / test.

    Rare strat_key values (fewer than 2 members) are folded into a catch-all
    bucket so train_test_split doesn't fail on singleton classes."""
    counts = df["strat_key"].value_counts()
    rare = counts[counts < 4].index
    df = df.copy()
    df.loc[df["strat_key"].isin(rare), "strat_key"] = "rare"

    train_df, test_df = train_test_split(
        df,
        test_size=CFG.test_size,
        random_state=CFG.seed,
        stratify=df["strat_key"],
    )
    # val is carved out of the remaining train portion
    rel_val = CFG.val_size / (1.0 - CFG.test_size)
    train_df, val_df = train_test_split(
        train_df,
        test_size=rel_val,
        random_state=CFG.seed,
        stratify=train_df["strat_key"],
    )
    return train_df, val_df, test_df


def main():
    print(f"[prepare] loading {CFG.csv_path}")
    df = utils.load_dataframe(CFG.csv_path, CFG.images_root)
    print(f"[prepare] {len(df)} usable rows")

    df = df[KEEP_COLS].reset_index(drop=True)
    train_df, val_df, test_df = _stratified_split(df)

    # Oversample the minority (hate) class in the TRAIN split ONLY, to counter the
    # ~12% imbalance that tanks hate recall. Controlled by MTL_HATE_OVERSAMPLE
    # (default 1 = off; try 4-5). val/test are left untouched so the benchmark
    # stays honest and comparable to the non-oversampled run.
    ovs = int(os.environ.get("MTL_HATE_OVERSAMPLE", "1"))
    if ovs > 1:
        hate_rows = train_df[train_df[utils.COL_HATE].str.lower() == "hate"]
        extra = pd.concat([hate_rows] * (ovs - 1), ignore_index=True)
        train_df = pd.concat([train_df, extra], ignore_index=True)
        train_df = train_df.sample(frac=1.0, random_state=CFG.seed).reset_index(drop=True)
        print(f"[prepare] hate oversample x{ovs}: +{len(extra)} duplicated hate rows "
              f"-> train now {len(train_df)}")

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = os.path.join(CFG.splits_dir, f"{name}.parquet")
        part.reset_index(drop=True).to_parquet(path, index=False)
        hate_rate = (part[utils.COL_HATE].str.lower() == "hate").mean()
        meme_rate = (part[utils.COL_MEME].str.lower() == "meme").mean()
        print(
            f"[prepare] {name:5s}: {len(part):5d} rows | "
            f"hate={hate_rate:5.1%} | meme={meme_rate:5.1%} -> {path}"
        )

    print("[prepare] done")


if __name__ == "__main__":
    main()
