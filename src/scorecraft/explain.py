"""Reason codes: the top factors that pushed an applicant's risk up.

- Scorecard: points lost per feature = best points of that feature (Missing bin excluded)
  - points received.
- LightGBM: SHAP contributions (log-odds) that increase the predicted risk.
"""

import numpy as np
import pandas as pd
import shap

from scorecraft import scorecard as sc
from scorecraft.reasons import REASON_TEXT, missing_reason_text, reason_text  # noqa: F401


def _top_positive(
    contrib: pd.DataFrame, top: int, missing: pd.DataFrame | None = None
) -> list[list[str]]:
    """Top reasons per row; ``missing`` (same shape, bool) switches to the missing-value text."""
    out = []
    for i, row in contrib.iterrows():
        texts: list[str] = []
        for f in row[row > 1e-9].sort_values(ascending=False).index:
            is_missing = missing is not None and bool(missing.at[i, f])
            t = missing_reason_text(f) if is_missing else reason_text(f)
            if t not in texts:  # two features can share one customer-facing reason
                texts.append(t)
        out.append(texts[:top])
    return out


def scorecard_reasons(model: sc.ScorecardModel, X: pd.DataFrame, top: int = 4) -> list[list[str]]:
    table = sc.points_table(model)
    # Best attainable points: a Missing bin ("no history") is not a target to reach.
    best = table[table["bin"] != "Missing"].groupby("feature")["points"].max()
    pts = sc.applicant_points(model, X)
    loss = best[model.features] - pts[model.features]
    return _top_positive(loss, top, missing=X[model.features].isna())


def shap_reasons(model, X: pd.DataFrame, top: int = 4) -> list[list[str]]:
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):  # older SHAP: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes)
        values = values[:, :, 1]
    return _top_positive(pd.DataFrame(values, columns=X.columns, index=X.index), top)
