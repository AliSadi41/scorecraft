import numpy as np
import pandas as pd
import pytest

from scorecraft import gbm
from scorecraft.metrics import gini
from tests.fixtures.synthetic import make_synthetic


@pytest.fixture(scope="module")
def data():
    return make_synthetic()


@pytest.fixture(scope="module")
def model(data):
    return gbm.fit_gbm(data["train"], data["valid"], {"learning_rate": 0.05, "num_leaves": 15})


def test_monotone_in_ext_source(model, data):
    row = data["valid"].X.dropna().head(1)
    grid = pd.concat([row] * 21, ignore_index=True)
    grid["EXT_SOURCE_MEAN"] = np.linspace(0, 1, 21)
    p = gbm.predict_pd(model, grid)
    assert np.all(np.diff(p) <= 1e-12)


def test_handles_unseen_category_and_nan(model, data):
    X = data["valid"].X.head(3).copy()
    X["CONTRACT"] = pd.Categorical([np.nan] * 3, categories=["a", "b", "c"])
    X["DEBT_RATIO"] = np.nan
    p = gbm.predict_pd(model, X)
    assert np.all((p > 0) & (p < 1))


def test_tune_returns_params_quickly(data):
    params = gbm.tune_gbm(data["train"], data["valid"], n_trials=2)
    assert {"learning_rate", "num_leaves", "min_child_samples", "colsample_bytree"} <= set(params)


def test_valid_gini_above_noise(model, data):
    assert gini(data["valid"].y, gbm.predict_pd(model, data["valid"].X)) > 0.3
