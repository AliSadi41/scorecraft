"""Credit-risk evaluation metrics: discrimination, calibration, stability, strategy, fairness."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def _check(y, p) -> tuple[np.ndarray, np.ndarray]:
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("y must contain both classes (good and bad)")
    return y, p


def gini(y, p) -> float:
    """Gini = 2 * AUC - 1: how well the PD ranks bads above goods."""
    y, p = _check(y, p)
    return float(2 * roc_auc_score(y, p) - 1)


def ks(y, p) -> float:
    """Kolmogorov-Smirnov: largest gap between the cumulative bad and good distributions."""
    y, p = _check(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(np.abs(tpr - fpr)))


def brier(y, p) -> float:
    y, p = _check(y, p)
    return float(brier_score_loss(y, p))


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD vs observed default rate per PD quantile bin."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"], bins, labels=False, duplicates="drop")
    out = df.groupby("bin").agg(mean_pd=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size"))
    return out.reset_index()


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index of ``actual`` against ``expected`` (cuts from expected)."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if expected.size == 0 or actual.size == 0:
        raise ValueError("psi needs non-empty expected and actual arrays")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1])
    e = np.bincount(np.digitize(expected, edges), minlength=len(edges) + 1) / len(expected)
    a = np.bincount(np.digitize(actual, edges), minlength=len(edges) + 1) / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def strategy_table(
    y,
    p,
    ead,
    lgd: float = 0.45,
    margin: float = 0.15,
    cutoffs: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Approve applicants with PD <= cutoff; realised profit on the approved book.

    A good loan earns ``margin * EAD``; a bad loan loses ``lgd * EAD``.
    """
    y, p, ead = np.asarray(y, int), np.asarray(p, float), np.asarray(ead, float)
    if not len(y) == len(p) == len(ead):
        raise ValueError("y, p and ead must have the same length")
    if len(y) == 0:
        raise ValueError("strategy_table needs a non-empty portfolio")
    if cutoffs is None:
        cutoffs = np.round(np.linspace(0.01, 0.50, 50), 4)
    gain = np.where(y == 1, -lgd * ead, margin * ead)
    rows = []
    for c in cutoffs:
        ok = p <= c
        rows.append(
            {
                "cutoff": float(c),
                "approval_rate": ok.mean(),
                "bad_rate": y[ok].mean() if ok.any() else np.nan,
                "profit": float(gain[ok].sum()),
            }
        )
    return pd.DataFrame(rows)


def choose_cutoff(table: pd.DataFrame) -> float:
    """Cutoff with the highest profit; ties go to the higher approval rate."""
    best = table.sort_values(["profit", "approval_rate"], ascending=False).iloc[0]
    return float(best["cutoff"])


def fairness_table(approved, y, group) -> pd.DataFrame:
    """Approval rate, bad rate among approved and adverse impact ratio per group.

    AIR = group approval rate / highest group approval rate (four-fifths rule: < 0.8 is a flag).
    """
    df = pd.DataFrame(
        {"approved": np.asarray(approved, bool), "y": np.asarray(y, int), "group": group}
    )
    out = df.groupby("group").agg(n=("y", "size"), approval_rate=("approved", "mean"))
    out["bad_rate_approved"] = df[df["approved"]].groupby("group")["y"].mean()
    out["adverse_impact_ratio"] = out["approval_rate"] / out["approval_rate"].max()
    return out.reset_index()
