import json

import pytest
from fastapi.testclient import TestClient

from scorecraft import scorecard as sc
from scorecraft.card_export import export_card
from scorecraft.dataset import Split
from scorecraft.serving.api import create_app
from tests.fixtures.demo_data import make_demo_splits
from tests.test_applicant import BASE


@pytest.fixture(scope="module")
def card_path(tmp_path_factory):
    train = make_demo_splits()["train"]
    model = sc.fit_scorecard(Split(train.X.drop(columns="AMT_CREDIT"), train.y, train.ids))
    path = tmp_path_factory.mktemp("api") / "card.json"
    path.write_text(json.dumps(export_card(model, 0.2, {"trained_on": "synthetic"})))
    return path


@pytest.fixture(scope="module")
def client(card_path):
    return TestClient(create_app(card_path))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "card_version": 1, "trained_on": "synthetic"}


def test_score_valid_applicant(client):
    r = client.post("/score", json=BASE)
    assert r.status_code == 200
    body = r.json()
    assert 300 < body["score"] < 900
    assert 0 < body["pd"] < 1
    assert body["decision"] in {"approve", "decline"}
    assert (body["decision"] == "approve") == (body["pd"] <= body["cutoff_pd"])
    assert len(body["reasons"]) <= 4
    assert "synthetic" in body["disclaimer"]


def test_score_without_optional_history(client):
    optional = [
        "employed_years",
        "goods_price",
        "external_score",
        "bureau_active_loans",
        "bureau_debt_ratio",
        "prev_refused_share",
        "late_payment_share",
    ]
    r = client.post("/score", json={**BASE, **dict.fromkeys(optional)})
    assert r.status_code == 200


def test_risky_scores_lower(client):
    safe = client.post("/score", json={**BASE, "external_score": 0.8, "late_payment_share": 0})
    risky = client.post("/score", json={**BASE, "external_score": 0.1, "late_payment_share": 0.5})
    assert risky.json()["score"] < safe.json()["score"]


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({**BASE, "income": -1}, "income"),
        ({**BASE, "income_type": "Businessman"}, "income_type"),
        ({**BASE, "foo": 1}, "foo"),
        ({k: v for k, v in BASE.items() if k != "age_years"}, "age_years"),
    ],
)
def test_invalid_returns_422(client, payload, field):
    r = client.post("/score", json=payload)
    assert r.status_code == 422
    assert field in json.dumps(r.json()["detail"])


def test_missing_card_fails_at_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(tmp_path / "missing.json")


def test_card_path_from_environment(card_path, monkeypatch):
    monkeypatch.setenv("SCORECRAFT_CARD", str(card_path))
    assert TestClient(create_app()).get("/health").status_code == 200
