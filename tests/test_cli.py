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


def test_cli_submit(tmp_path, monkeypatch):
    import joblib
    import lightgbm as lgb

    from tests.fixtures.synthetic import make_synthetic

    d = make_synthetic(n=1000)
    model = lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(d["train"].X, d["train"].y)
    (tmp_path / "models").mkdir()
    joblib.dump(model, tmp_path / "models" / "lightgbm.joblib")
    monkeypatch.setattr(cli, "DATA_PROCESSED", tmp_path)
    monkeypatch.setattr(cli, "load_kaggle_test", lambda: (d["test"].X, d["test"].ids))
    cli.main(["submit"])
    sub = pd.read_csv(tmp_path / "submission.csv")
    assert list(sub.columns) == ["SK_ID_CURR", "TARGET"]
    assert len(sub) == len(d["test"].ids)
    assert sub["TARGET"].between(0, 1).all()


def test_cli_all_runs_steps_in_order(monkeypatch):
    calls = []
    real_main = cli.main

    def spy(argv=None):
        if argv and argv[0] == "all":
            return real_main(argv)
        calls.append(argv)

    monkeypatch.setattr(cli, "main", spy)
    monkeypatch.setattr(cli.data, "missing_raw_files", lambda _: ["application_train.csv"])
    cli.main(["all", "--trials", "2", "--n", "100"])
    assert [c[0] for c in calls] == [
        "download",
        "parquet",
        "features",
        "split",
        "train",
        "demo-card",
    ]
    assert calls[4] == ["train", "--trials", "2", "--margin", "0.15"]
    assert calls[5] == ["demo-card", "--n", "100"]


def test_cli_all_skips_download_when_raw_present(monkeypatch):
    calls = []
    real_main = cli.main

    def spy(argv=None):
        if argv and argv[0] == "all":
            return real_main(argv)
        calls.append(argv)

    monkeypatch.setattr(cli, "main", spy)
    monkeypatch.setattr(cli.data, "missing_raw_files", lambda _: [])
    cli.main(["all"])
    assert calls[0] == ["parquet"]
