"""Classic bank scorecard: optimal WoE binning + logistic regression + PDO points scaling.

optbinning's WoE is ln(share of goods / share of bads): a *higher* WoE means a *safer* bin.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression

from scorecraft.dataset import Split

BASE_SCORE = 600  # points at BASE_ODDS
BASE_ODDS = 50  # good:bad odds that map to BASE_SCORE
PDO = 20  # points to double the odds
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)
PD_EPS = 1e-9  # PD of exactly 0 or 1 would give an infinite score


@dataclass
class ScorecardModel:
    binning: BinningProcess
    binning_vars: list[str]
    logreg: LogisticRegression
    features: list[str]


def score_from_pd(pd_bad) -> np.ndarray:
    """Score = OFFSET + FACTOR * ln(good:bad odds). Higher PD -> lower score."""
    p = np.clip(np.asarray(pd_bad, dtype=float), PD_EPS, 1 - PD_EPS)
    return OFFSET + FACTOR * np.log((1 - p) / p)


def _usable(X: pd.DataFrame, min_coverage: float = 0.01) -> list[str]:
    """Columns optbinning can bin: enough non-missing values and more than one value."""
    return [c for c in X.columns if X[c].notna().mean() >= min_coverage and X[c].nunique() > 1]


def _woe(model: ScorecardModel, X: pd.DataFrame) -> pd.DataFrame:
    # metric_missing="empirical": a missing value gets its own bin's WoE (default would be 0)
    W = model.binning.transform(
        X[model.binning_vars], metric="woe", metric_missing="empirical", metric_special="empirical"
    )
    return pd.DataFrame(W, columns=model.binning_vars, index=X.index)


def fit_scorecard(
    train: Split, min_iv: float = 0.02, max_features: int = 20, max_corr: float = 0.8
) -> ScorecardModel:
    X, y = train.X, train.y.to_numpy()
    cands = _usable(X)
    cats = [c for c in cands if isinstance(X[c].dtype, pd.CategoricalDtype)]
    params = {c: {"monotonic_trend": "auto_asc_desc"} for c in cands if c not in cats}
    binning = BinningProcess(cands, categorical_variables=cats, binning_fit_params=params)
    binning.fit(X[cands], y)

    summary = binning.summary().set_index("name")
    ranked = summary["iv"].astype(float).sort_values(ascending=False)
    ranked = ranked[ranked >= min_iv].index.tolist()

    model = ScorecardModel(binning, cands, LogisticRegression(), [])
    W = _woe(model, X)
    chosen: list[str] = []
    for f in ranked:  # greedy: skip a feature too correlated with a stronger one already chosen
        if len(chosen) == max_features:
            break
        if all(abs(np.corrcoef(W[f], W[g])[0, 1]) < max_corr for g in chosen):
            chosen.append(f)

    # Higher WoE = safer, so every coefficient must be negative. Collinear features can
    # flip a sign; that would publish points where safer applicants score lower. Drop the
    # weakest wrong-sign feature and refit until all signs are right.
    while True:
        logreg = LogisticRegression(C=1.0, max_iter=1000).fit(W[chosen], y)
        wrong = [f for f, b in zip(chosen, logreg.coef_[0], strict=True) if b >= 0]
        if not wrong:
            break
        chosen.remove(max(wrong, key=ranked.index))  # ranked by IV: drop the weakest first
    model.features = chosen
    model.logreg = logreg
    return model


def predict_pd(model: ScorecardModel, X: pd.DataFrame) -> np.ndarray:
    return model.logreg.predict_proba(_woe(model, X)[model.features])[:, 1]


def _points(model: ScorecardModel, woe: pd.DataFrame) -> pd.DataFrame:
    k = len(model.features)
    beta = pd.Series(model.logreg.coef_[0], index=model.features)
    alpha = model.logreg.intercept_[0]
    return -FACTOR * (woe[model.features] * beta + alpha / k) + OFFSET / k


def applicant_points(model: ScorecardModel, X: pd.DataFrame) -> pd.DataFrame:
    """Points each applicant gets per scorecard feature (row sums = score)."""
    return _points(model, _woe(model, X))


def points_table(model: ScorecardModel) -> pd.DataFrame:
    """The published scorecard: points per bin of every selected feature."""
    rows = []
    for f in model.features:
        bt = model.binning.get_binned_variable(f).binning_table.build()
        bt = bt[bt.index != "Totals"]
        for _, r in bt.iterrows():
            if r["Count"] == 0 and r["Bin"] == "Special":
                continue
            rows.append(
                {
                    "feature": f,
                    "bin": str(r["Bin"]),
                    "woe": float(r["WoE"]),
                    "count": int(r["Count"]),
                    # an empty bin (e.g. no missing values in train) has no observed rate
                    "event_rate": float(r["Event rate"]) if r["Count"] > 0 else np.nan,
                }
            )
    t = pd.DataFrame(rows)
    woe_wide = pd.DataFrame({f: t["woe"].where(t["feature"] == f, 0.0) for f in model.features})
    pts = _points(model, woe_wide)
    t["points"] = [pts.loc[i, f] for i, f in zip(t.index, t["feature"], strict=True)]
    return t
