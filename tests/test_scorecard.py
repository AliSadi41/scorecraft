import numpy as np
import pandas as pd
import pytest

from scorecraft import scorecard as sc
from scorecraft.metrics import gini
from tests.fixtures.synthetic import make_synthetic


@pytest.fixture(scope="module")
def data():
    return make_synthetic()


@pytest.fixture(scope="module")
def model(data):
    return sc.fit_scorecard(data["train"])


def test_score_scale_anchor():
    assert sc.score_from_pd(np.array([1 / 51]))[0] == pytest.approx(600)
    assert sc.score_from_pd(np.array([1 / 101]))[0] == pytest.approx(600 + 20 * np.log2(2))


def test_higher_pd_lower_score():
    s = sc.score_from_pd(np.array([0.02, 0.05, 0.10, 0.30]))
    assert np.all(np.diff(s) < 0)


def test_noise_and_empty_columns_not_selected(model):
    assert "EMPTY" not in model.features
    assert "NOISE" not in model.features
    assert {"EXT_SOURCE_MEAN", "DEBT_RATIO"} <= set(model.features)


def test_points_sum_matches_score(model, data):
    X = data["valid"].X
    total = sc.applicant_points(model, X).sum(axis=1).to_numpy()
    want = sc.score_from_pd(sc.predict_pd(model, X))
    assert np.max(np.abs(total - want)) < 1.0


def test_points_table_has_missing_bin(model):
    t = sc.points_table(model)
    assert set(t.columns) >= {"feature", "bin", "woe", "points"}
    ext = t[t["feature"] == "EXT_SOURCE_MEAN"]
    assert (ext["bin"] == "Missing").any()


def test_missing_value_uses_its_own_bin(model, data):
    # a missing EXT_SOURCE_MEAN must get the Missing bin's points, not a neutral 0 WoE
    t = sc.points_table(model)
    missing_pts = t[(t["feature"] == "EXT_SOURCE_MEAN") & (t["bin"] == "Missing")]["points"].iloc[0]
    X = data["valid"].X.head(1).copy()
    X["EXT_SOURCE_MEAN"] = np.nan
    assert sc.applicant_points(model, X)["EXT_SOURCE_MEAN"].iloc[0] == pytest.approx(missing_pts)


def test_unseen_category_and_nan_score_without_error(model, data):
    X = data["valid"].X.head(3).copy()
    X["CONTRACT"] = pd.Categorical([np.nan, np.nan, np.nan], categories=["a", "b", "c"])
    X["DEBT_RATIO"] = np.nan
    p = sc.predict_pd(model, X)
    assert np.all((p > 0) & (p < 1))


def test_valid_gini_above_noise(model, data):
    assert gini(data["valid"].y, sc.predict_pd(model, data["valid"].X)) > 0.3
