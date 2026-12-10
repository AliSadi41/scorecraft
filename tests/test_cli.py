import pandas as pd

from scorecraft import __main__ as cli


def test_features_command_writes_files(fixture_parquet_dir, tmp_path, monkeypatch):
    out = tmp_path / "processed"
    monkeypatch.setattr(cli, "DATA_PARQUET", fixture_parquet_dir)
    monkeypatch.setattr(cli, "DATA_PROCESSED", out)
    cli.main(["features"])
    assert len(pd.read_parquet(out / "features.parquet")) == 5
    assert len(pd.read_parquet(out / "protected.parquet")) == 5


def test_cli_demo_card(tmp_path, monkeypatch):
    import json

    from tests.fixtures.demo_data import make_demo_splits

    monkeypatch.setattr(cli, "load_splits", lambda: make_demo_splits())
    monkeypatch.setattr(cli, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cli, "REPORTS_DIR", tmp_path / "reports")
    cli.main(["demo-card", "--n", "4000"])
    card = json.loads((tmp_path / "models" / "demo_scorecard.json").read_text())
    assert card["meta"]["trained_on"] == "synthetic"
    assert "Gini" in (tmp_path / "reports" / "demo_card.md").read_text(encoding="utf-8")
