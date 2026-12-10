"""Export a fitted scorecard as a JSON points table that ``scorecraft.serving.card`` scores.

The table holds bin edges (numeric) or category groups (categorical) and the points of
every bin, exactly as ``scorecard._points`` computes them; nothing row-level is stored.
"""

import numpy as np

from scorecraft import scorecard as sc
from scorecraft.reasons import missing_reason_text, reason_text

CARD_VERSION = 1


def _feature(model: sc.ScorecardModel, f: str, beta: float, alpha: float, k: int) -> dict:
    bv = model.binning.get_binned_variable(f)
    table = bv.binning_table.build()
    # optbinning rows: one per bin, then "Special", "Missing", "Totals". Select by position:
    # the "Bin" cell of a merged categorical bin holds an array, so it cannot be compared.
    tail = [str(table.index[-1]), str(table["Bin"].iloc[-3]), str(table["Bin"].iloc[-2])]
    if tail != ["Totals", "Special", "Missing"]:
        raise ValueError(f"{f}: unexpected binning table layout {tail}")
    bins = table.iloc[:-3]
    missing_woe = float(table["WoE"].iloc[-2])

    def points(woe) -> list[float]:
        w = np.asarray(woe, dtype=float)
        return (-sc.FACTOR * (w * beta + alpha / k) + sc.OFFSET / k).tolist()

    out = {"name": f, "reason": reason_text(f), "missing_reason": missing_reason_text(f)}
    if bv.dtype == "categorical":
        groups = [[str(c) for c in g] for g in bv.splits]
        assert len(groups) == len(bins), f"{f}: groups and bins differ"
        out |= {"kind": "categorical", "groups": groups}
    else:
        splits = [float(s) for s in bv.splits]
        assert len(splits) + 1 == len(bins), f"{f}: splits and bins differ"
        out |= {"kind": "numeric", "splits": splits}
    out["points"] = points(bins["WoE"])
    out["missing_points"] = points([missing_woe])[0]
    return out


def export_card(model: sc.ScorecardModel, cutoff_pd: float, meta: dict) -> dict:
    k = len(model.features)
    beta = dict(zip(model.features, model.logreg.coef_[0], strict=True))
    alpha = float(model.logreg.intercept_[0])
    return {
        "version": CARD_VERSION,
        "scale": {"base_score": sc.BASE_SCORE, "base_odds": sc.BASE_ODDS, "pdo": sc.PDO},
        "cutoff_pd": float(cutoff_pd),
        "meta": meta,
        "features": [_feature(model, f, float(beta[f]), alpha, k) for f in model.features],
    }
