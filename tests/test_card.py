import json
import math
import subprocess
import sys

import pandas as pd
import pytest

from scorecraft import explain
from scorecraft import scorecard as sc
from scorecraft.card_export import export_card
from scorecraft.serving.card import load_card
from tests.fixtures.synthetic import make_synthetic


@pytest.fixture(scope="module")
def data():
    return make_synthetic()


@pytest.fixture(scope="module")
def model(data):
    return sc.fit_scorecard(data["train"])


@pytest.fixture(scope="module")
def card(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("card") / "card.json"
    path.write_text(json.dumps(export_card(model, 0.2, {"trained_on": "synthetic"})))
    return load_card(path)


def rows(X: pd.DataFrame) -> list[dict]:
    return X.astype(object).where(X.notna(), None).to_dict("records")


def test_card_matches_scorecard_pd(model, card, data):
    X = data["test"].X
    p = sc.predict_pd(model, X)
    s = sc.score_from_pd(p)
    for r, pi, si in zip(rows(X), p, s, strict=True):
        d = card.score(r)
        assert abs(d.pd - pi) < 1e-9
        assert abs(d.score - si) < 1e-6
        assert d.approved == (d.pd <= 0.2)


def test_boundary_value_same_bin(model, card, data):
    base = data["test"].X.iloc[[0]].copy()
    for f in card.features:
        if f["kind"] != "numeric":
            continue
        for split in f["splits"]:
            X = base.copy()
            X[f["name"]] = split
            expected = sc.applicant_points(model, X).iloc[0][f["name"]]
            assert abs(card.score(rows(X)[0]).points[f["name"]] - expected) < 1e-9


def test_unseen_category_uses_missing_bin(card, data):
    r = rows(data["test"].X.iloc[[0]])[0]
    unseen = card.score({**r, "CONTRACT": "qq"})
    missing = card.score({**r, "CONTRACT": None})
    assert unseen.points["CONTRACT"] == missing.points["CONTRACT"]


def test_nan_is_missing(card, data):
    r = rows(data["test"].X.iloc[[0]])[0]
    assert (
        card.score({**r, "AGE_YEARS": math.nan}).points["AGE_YEARS"]
        == (card.score({**r, "AGE_YEARS": None}).points["AGE_YEARS"])
    )


def test_reasons_match_explain(model, card, data):
    X = data["test"].X.iloc[:50]
    expected = explain.scorecard_reasons(model, X)
    for r, e in zip(rows(X), expected, strict=True):
        assert card.score(r).reasons == e


def test_load_card_rejects_wrong_version(model, tmp_path):
    bad = {**export_card(model, 0.2, {}), "version": 99}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="version"):
        load_card(path)


def test_load_card_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_card(tmp_path / "missing.json")


def test_serving_has_no_heavy_imports():
    code = (
        "import sys, scorecraft.serving.card, scorecraft.serving.applicant;"
        "heavy = {'numpy', 'pandas', 'sklearn', 'optbinning', 'shap'} & set(sys.modules);"
        "assert not heavy, heavy"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_merged_category_groups_export_and_score(tmp_path):
    """optbinning pre-bins rare (< 5 %) categories together: a multi-category group."""
    import numpy as np

    from scorecraft.dataset import Split

    rng = np.random.default_rng(0)
    n = 8000
    cat = rng.choice(["a", "b", "c", "d", "e"], n, p=[0.47, 0.47, 0.02, 0.02, 0.02])
    ext = rng.uniform(0, 1, n)
    logit = -1.5 - 2 * ext + 1.2 * np.isin(cat, ["c", "d"])
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    X = pd.DataFrame({"EXT": ext, "CAT": pd.Categorical(cat)})
    model = sc.fit_scorecard(Split(X, y, pd.Series(np.arange(n))))
    data = export_card(model, 0.2, {})
    groups = next(f["groups"] for f in data["features"] if f["name"] == "CAT")
    assert any(len(g) > 1 for g in groups)
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data))
    card = load_card(path)
    p = sc.predict_pd(model, X.iloc[:200])
    for r, pi in zip(rows(X.iloc[:200]), p, strict=True):
        assert abs(card.score(r).pd - pi) < 1e-9


def test_missing_bin_is_not_a_reason_target():
    """A best-scoring Missing bin ("no history") is not something an applicant can reach."""
    from scorecraft.serving.card import Card

    feature = {
        "name": "X",
        "reason": "X is risky",
        "kind": "numeric",
        "splits": [0.5],
        "points": [10.0, 20.0],
        "missing_points": 30.0,
    }
    card = Card(1, {"base_score": 600, "base_odds": 50, "pdo": 20}, 0.2, {}, [feature])
    assert card.score({"X": 0.7}).reasons == []
    assert card.score({"X": None}).reasons == []
    assert card.score({"X": 0.2}).reasons == ["X is risky"]


def _one_feature_card(kind_spec: dict):
    from scorecraft.serving.card import Card

    feature = {
        "name": "X",
        "reason": "X is risky",
        "missing_reason": "No X information",
        "missing_points": 5.0,
        **kind_spec,
    }
    return Card(1, {"base_score": 600, "base_odds": 50, "pdo": 20}, 0.2, {}, [feature])


def test_missing_value_gets_missing_reason():
    card = _one_feature_card({"kind": "numeric", "splits": [0.5], "points": [10.0, 20.0]})
    assert card.score({"X": None}).reasons == ["No X information"]
    assert card.score({"X": 0.2}).reasons == ["X is risky"]


def test_unseen_category_gets_missing_reason():
    card = _one_feature_card(
        {"kind": "categorical", "groups": [["a"], ["b"]], "points": [10.0, 20.0]}
    )
    assert card.score({"X": "qq"}).reasons == ["No X information"]


def test_export_has_missing_reason(model):
    from scorecraft.reasons import missing_reason_text

    for f in export_card(model, 0.2, {})["features"]:
        assert f["missing_reason"] == missing_reason_text(f["name"])
        assert f["missing_reason"] != f["reason"]


@pytest.mark.parametrize(
    "breakage",
    [
        lambda f: f.pop("splits", None) or f.pop("groups", None),
        lambda f: f["points"].pop(),
        lambda f: f.pop("missing_points"),
        lambda f: f.update(kind="other"),
    ],
)
def test_load_card_rejects_broken_feature(model, tmp_path, breakage):
    data = export_card(model, 0.2, {})
    breakage(data["features"][0])
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=data["features"][0]["name"]):
        load_card(path)
