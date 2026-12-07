"""Fixed, stratified train / valid / test split of the labelled applications."""

import pandas as pd
from sklearn.model_selection import train_test_split


def make_split(
    features: pd.DataFrame, seed: int = 42, valid: float = 0.15, test: float = 0.15
) -> pd.DataFrame:
    """Return ``SK_ID_CURR, SPLIT`` for rows with ``IS_TRAIN == 1``, stratified on TARGET."""
    labelled = features.loc[features["IS_TRAIN"] == 1, ["SK_ID_CURR", "TARGET"]]
    rest, test_part = train_test_split(
        labelled, test_size=test, stratify=labelled["TARGET"], random_state=seed
    )
    train_part, valid_part = train_test_split(
        rest,
        test_size=valid / (1 - test),
        stratify=rest["TARGET"],
        random_state=seed,
    )
    parts = {"train": train_part, "valid": valid_part, "test": test_part}
    out = pd.concat([p[["SK_ID_CURR"]].assign(SPLIT=name) for name, p in parts.items()])
    return out.sort_values("SK_ID_CURR").reset_index(drop=True)
