"""Synthetic credit data with known signal, for model tests (no real data in CI).

Risk rises with DEBT_RATIO, falls with EXT_SOURCE_MEAN and AGE_YEARS, depends on
CONTRACT ('c' riskiest). NOISE has no signal, EMPTY is all-NaN. Valid/test contain a
category never seen in train ('zz') and missing values.
"""

import numpy as np
import pandas as pd

from scorecraft.dataset import Split


def make_synthetic(n: int = 6000, seed: int = 0) -> dict[str, Split]:
    rng = np.random.default_rng(seed)
    ext = rng.uniform(0, 1, n)
    debt = rng.gamma(2.0, 0.5, n)
    age = rng.uniform(20, 70, n)
    contract = rng.choice(["a", "b", "c"], n, p=[0.5, 0.3, 0.2])
    logit = -1.0 - 3.0 * ext + 0.8 * debt - 0.02 * (age - 45) + 0.9 * (contract == "c")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame(
        {
            "EXT_SOURCE_MEAN": ext,
            "DEBT_RATIO": debt,
            "AGE_YEARS": age,
            "CONTRACT": contract.astype(object),
            "AMT_CREDIT": rng.uniform(50_000, 1_000_000, n),
            "NOISE": rng.normal(size=n),
            "EMPTY": np.nan,
        }
    )
    X.loc[rng.choice(n, n // 20, replace=False), "EXT_SOURCE_MEAN"] = np.nan
    parts = np.array(["train"] * int(n * 0.6) + ["valid"] * int(n * 0.2) + ["test"] * n)[:n]
    X.loc[(parts != "train") & (rng.random(n) < 0.02), "CONTRACT"] = "zz"
    X["CONTRACT"] = pd.Categorical(
        X["CONTRACT"].where(X["CONTRACT"].isin(["a", "b", "c"])), categories=["a", "b", "c"]
    )
    ids = pd.Series(np.arange(n))
    return {
        name: Split(
            X=X[parts == name].reset_index(drop=True),
            y=pd.Series(y[parts == name]),
            ids=ids[parts == name].reset_index(drop=True),
        )
        for name in ("train", "valid", "test")
    }
