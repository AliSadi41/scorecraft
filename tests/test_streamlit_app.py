from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _run_example(label: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    next(b for b in at.button if b.label == label).click().run()
    next(b for b in at.button if b.label == "Score application").click().run()
    assert not at.exception
    return at


def _metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def test_app_runs_without_exception():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception


def test_low_risk_example_approves():
    at = _run_example("Low-risk example")
    assert [s.value for s in at.success][0].startswith("Approve")
    assert not at.error
    assert 300 < int(_metric(at, "Score")) < 900


def test_high_risk_example_declines():
    at = _run_example("High-risk example")
    assert [e.value for e in at.error][0].startswith("Decline")
    assert len(at.markdown) > 0
    assert any("Low external credit" in m.value for m in at.markdown)


def test_points_lost_chart_present():
    at = _run_example("High-risk example")
    assert any(s.value == "Points lost against the best band" for s in at.subheader)


@pytest.mark.parametrize("label", ["Low-risk example", "High-risk example"])
def test_disclaimer_always_shown(label):
    at = _run_example(label)
    assert any("synthetic" in c.value for c in at.caption)


def test_invalid_application_shows_error():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.number_input(key="annuity").set_value(500_000.0)
    at.number_input(key="credit_amount").set_value(100_000.0)
    next(b for b in at.button if b.label == "Score application").click().run()
    assert not at.exception
    assert any("annuity" in e.value for e in at.error)
    assert not at.metric


def test_fields_unused_by_card_are_marked():
    import json

    used = {
        f["name"]
        for f in json.loads(
            Path(APP).parents[1].joinpath("models", "demo_scorecard.json").read_text()
        )["features"]
    }
    at = AppTest.from_file(APP, default_timeout=30).run()
    income = at.number_input(key="income").label
    ext = at.number_input(key="external_score").label
    assert ("CREDIT_INCOME_RATIO" in used) or "not used by this card" in income
    assert "EXT_SOURCE_MEAN" in used and "not used by this card" not in ext
    assert any("not used" in c.value for c in at.caption)


def test_missing_card_shows_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SCORECRAFT_CARD", str(tmp_path / "missing.json"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("scorecard" in e.value.lower() for e in at.error)
