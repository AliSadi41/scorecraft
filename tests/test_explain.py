import numpy as np
import pandas as pd
import pytest

from scorecraft import explain, gbm
from scorecraft import scorecard as sc
from tests.fixtures.synthetic import make_synthetic


@pytest.fixture(scope="module")
def data():
    return make_synthetic()


@pytest.fixture(scope="module")
def card(data):
    return sc.fit_scorecard(data["train"])


@pytest.fixture(scope="module")
def booster(data):
    return gbm.fit_gbm(data["train"], data["valid"], {"learning_rate": 0.05, "num_leaves": 15})


def _best_row(card, X):
    """Composite applicant that sits in the best-scoring bin of every scorecard feature."""
    pts = sc.applicant_points(card, X)
    row = X.iloc[[0]].copy()
    for f in card.features:
        row[f] = X[f].iloc[[int(pts[f].to_numpy().argmax())]].to_numpy()
    return row


def test_first_reason_is_biggest_point_loss(card, data):
    X = data["valid"].X.head(50)
    pts = sc.applicant_points(card, X)
    table = sc.points_table(card)
    best = table[table["bin"] != "Missing"].groupby("feature")["points"].max()
    loss = best[card.features] - pts[card.features]
    reasons = explain.scorecard_reasons(card, X, top=4)
    for i in range(len(X)):
        top_feature = loss.iloc[i].idxmax()
        if loss.iloc[i].max() > 1e-9:
            missing = pd.isna(X[top_feature].iloc[i])
            text = explain.missing_reason_text if missing else explain.reason_text
            assert reasons[i][0] == text(top_feature)
        assert len(reasons[i]) <= 4


def test_best_applicant_has_no_reasons(card, data):
    row = _best_row(card, data["train"].X)
    assert explain.scorecard_reasons(card, row) == [[]]


def test_shap_reasons_only_risk_increasing(booster, data):
    risky = data["valid"].X.head(1).copy()
    risky["EXT_SOURCE_MEAN"] = 0.0
    risky["DEBT_RATIO"] = 4.0
    reasons = explain.shap_reasons(booster, risky, top=2)[0]
    assert len(reasons) <= 2
    assert explain.reason_text("EXT_SOURCE_MEAN") in reasons


def test_safe_applicant_has_no_low_ext_reason(booster, data):
    safe = data["valid"].X.head(1).copy()
    safe["EXT_SOURCE_MEAN"] = 1.0
    safe["DEBT_RATIO"] = 0.05
    assert explain.reason_text("EXT_SOURCE_MEAN") not in explain.shap_reasons(booster, safe)[0]


def test_reason_text_fallback():
    assert explain.reason_text("SOME_UNKNOWN_COLUMN") == "SOME_UNKNOWN_COLUMN"
    assert isinstance(explain.reason_text("EXT_SOURCE_MEAN"), str)
    assert np.all([isinstance(v, str) for v in explain.REASON_TEXT.values()])
    assert pd.Series(list(explain.REASON_TEXT)).is_unique


def test_same_text_is_not_repeated():
    contrib = pd.DataFrame({"DAYS_EMPLOYED": [3.0], "EMPLOYED_YEARS": [2.0], "AGE_YEARS": [1.0]})
    assert explain._top_positive(contrib, top=4) == [
        [explain.reason_text("DAYS_EMPLOYED"), explain.reason_text("AGE_YEARS")]
    ]
