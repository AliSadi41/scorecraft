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


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c not in NON_FEATURE_COLS]


def train_categories(df: pd.DataFrame, train_mask: pd.Series) -> dict[str, list]:
    """Sorted levels of every categorical column, as seen in the training rows."""
    mask = pd.Series(train_mask, index=df.index).astype(bool)
    return {c: sorted(df.loc[mask, c].dropna().unique()) for c in categorical_columns(df)}


def apply_categories(df: pd.DataFrame, categories: dict[str, list]) -> pd.DataFrame:
    """Copy of ``df`` with each listed column as ``category``; unknown values become NaN."""
    out = df.copy()
    for c, levels in categories.items():
        out[c] = pd.Categorical(out[c].where(out[c].isin(levels)), categories=levels)
    return out


def make_splits(features: pd.DataFrame, split: pd.DataFrame) -> dict[str, Split]:
    """Join the split table and return one ``Split`` per set.

    Categorical columns become ``category`` with the categories seen in *train*;
    a value never seen in train becomes NaN in valid / test (as in production).
    """
    df = features.merge(split, on="SK_ID_CURR", how="inner").sort_values("SK_ID_CURR")
    levels = train_categories(df.drop(columns="SPLIT"), df["SPLIT"] == "train")
    df = apply_categories(df, levels)

    x_cols = feature_columns(features)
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


def load_kaggle_test(processed_dir: Path = DATA_PROCESSED) -> tuple[pd.DataFrame, pd.Series]:
    """Unlabelled Kaggle test applications (``IS_TRAIN == 0``), aligned with the training X:
    same columns in the same order, categories taken from the *train* split."""
    features = pd.read_parquet(Path(processed_dir) / "features.parquet")
    split = pd.read_parquet(Path(processed_dir) / "split.parquet")
    train_ids = split.loc[split["SPLIT"] == "train", "SK_ID_CURR"]
    levels = train_categories(features, features["SK_ID_CURR"].isin(train_ids))
    test = features[features["IS_TRAIN"] == 0].sort_values("SK_ID_CURR")
    test = apply_categories(test, levels)
    return test[feature_columns(features)].reset_index(drop=True), test["SK_ID_CURR"].reset_index(
        drop=True
    )
