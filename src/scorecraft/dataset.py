"""Model-ready train / valid / test sets with labels and ids kept out of X."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scorecraft.paths import DATA_PROCESSED

NON_FEATURE_COLS: tuple[str, ...] = ("SK_ID_CURR", "TARGET", "IS_TRAIN")
SPLITS: tuple[str, ...] = ("train", "valid", "test")


@dataclass
class Split:
    X: pd.DataFrame
    y: pd.Series
    ids: pd.Series


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLS
        and (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]))
    ]


def make_splits(features: pd.DataFrame, split: pd.DataFrame) -> dict[str, Split]:
    """Join the split table and return one ``Split`` per set.

    Categorical columns become ``category`` with the categories seen in *train*;
    a value never seen in train becomes NaN in valid / test (as in production).
    """
    df = features.merge(split, on="SK_ID_CURR", how="inner").sort_values("SK_ID_CURR")
    cats = categorical_columns(features)
    train_mask = df["SPLIT"] == "train"
    for c in cats:
        levels = sorted(df.loc[train_mask, c].dropna().unique())
        known = df[c].where(df[c].isin(levels))  # unseen in train -> NaN
        df[c] = pd.Categorical(known, categories=levels)

    x_cols = [c for c in features.columns if c not in NON_FEATURE_COLS]
    out = {}
    for name in SPLITS:
        part = df[df["SPLIT"] == name]
        out[name] = Split(
            X=part[x_cols].reset_index(drop=True),
            y=part["TARGET"].astype(int).reset_index(drop=True),
            ids=part["SK_ID_CURR"].reset_index(drop=True),
        )
    return out


def load_splits(processed_dir: Path = DATA_PROCESSED) -> dict[str, Split]:
    features = pd.read_parquet(Path(processed_dir) / "features.parquet")
    split = pd.read_parquet(Path(processed_dir) / "split.parquet")
    return make_splits(features, split)
