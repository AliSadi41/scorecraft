import numpy as np
import pandas as pd
import pytest

from scorecraft import pipeline, report
from tests.fixtures.synthetic import make_synthetic


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    splits = make_synthetic()
    ids = pd.concat([s.ids for s in splits.values()])
    rng = np.random.default_rng(1)
    protected = pd.DataFrame({"SK_ID_CURR": ids, "CODE_GENDER": rng.choice(["F", "M"], len(ids))})
    out = pipeline.run(
        splits,
        protected,
        n_trials=2,
        out_dir=tmp / "models",
        mlflow_uri=f"sqlite:///{(tmp / 'mlflow.db').as_posix()}",
    )
    return out, tmp


def test_both_models_evaluated_on_test(results):
    res, _ = results
    for name in ("scorecard", "lightgbm"):
        m = res["models"][name]
        assert m["test"]["gini"] > 0.3
        assert 0.01 <= m["cutoff"] <= 0.50
        assert 0 < m["at_cutoff"]["approval_rate"] <= 1
        assert set(m["fairness"]["group"]) == {"F", "M"}
        assert list(m["sensitivity"]["margin"]) == [0.05, 0.10, 0.15, 0.25]
        assert np.isfinite(m["test"]["psi"])


def test_models_saved_and_logged(results):
    _, tmp = results
    assert (tmp / "models" / "scorecard.joblib").exists()
    assert (tmp / "models" / "lightgbm.joblib").exists()
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(tmp / 'mlflow.db').as_posix()}")
    runs = mlflow.search_runs(experiment_names=["scorecraft"])
    assert set(runs["tags.mlflow.runName"]) == {"scorecard", "lightgbm"}
    assert runs["metrics.test_gini"].notna().all()


def test_report_written_without_row_level_data(results):
    res, tmp = results
    md = report.write(res, tmp / "reports")
    text = md.read_text(encoding="utf-8")
    assert "Gini" in text and "Adverse impact ratio" in text
    figs = {p.name for p in (tmp / "reports" / "figures").glob("*.png")}
    assert figs == {"roc.png", "calibration.png", "strategy.png", "profit_sensitivity.png"}
    assert (tmp / "reports" / "scorecard_points.md").exists()
    assert not list((tmp / "reports").rglob("*.csv"))
    assert not list((tmp / "reports").rglob("*.parquet"))
