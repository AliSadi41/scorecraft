"""Stand-in for the real splits in demo-card tests: sampled applicants with a known logit."""

import numpy as np
import pandas as pd

from scorecraft.dataset import Split
from scorecraft.demo import features_frame, sample_applicants


def make_demo_splits(n: int = 6000, seed: int = 1) -> dict[str, Split]:
    apps = sample_applicants(n, seed=seed)
    X = features_frame(apps)
    X["AMT_CREDIT"] = [a.credit_amount for a in apps]  # EAD for the cut-off
    ext = X["EXT_SOURCE_MEAN"].fillna(0.5)
    late = X["INST_SHARE_LATE"].fillna(0.0)
    logit = -1 - 3 * ext + 0.3 * X["CREDIT_INCOME_RATIO"] + 1.5 * late
    rng = np.random.default_rng(seed)
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    parts = np.array(["train"] * int(n * 0.6) + ["valid"] * int(n * 0.2) + ["test"] * n)[:n]
    ids = pd.Series(np.arange(n))
    return {
        k: Split(
            X=X[parts == k].reset_index(drop=True),
            y=y[parts == k].reset_index(drop=True),
            ids=ids[parts == k].reset_index(drop=True),
        )
        for k in ("train", "valid", "test")
    }
