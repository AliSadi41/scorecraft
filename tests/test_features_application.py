import duckdb
import pandas as pd
import pytest

from scorecraft.features import run_sql


@pytest.fixture
def app(fixture_parquet_dir) -> pd.DataFrame:
    with duckdb.connect() as con:
        return run_sql(con, "application", fixture_parquet_dir).df().set_index("SK_ID_CURR")


def test_train_and_test_rows_are_stacked(app):
    assert len(app) == 5
    assert app["IS_TRAIN"].sum() == 3
    assert pd.isna(app.loc[100004, "TARGET"])
    assert app.loc[100002, "TARGET"] == 1


def test_gender_is_excluded(app):
    assert "CODE_GENDER" not in app.columns


def test_days_employed_anomaly(app):
    assert pd.isna(app.loc[100003, "DAYS_EMPLOYED"])
    assert app.loc[100003, "FLAG_EMPLOYED_ANOM"] == 1
    assert app.loc[100001, "FLAG_EMPLOYED_ANOM"] == 0
    assert app.loc[100001, "EMPLOYED_YEARS"] == pytest.approx(1000 / 365.25)


def test_ratios(app):
    r = app.loc[100001]
    assert r["CREDIT_INCOME_RATIO"] == pytest.approx(2.0)
    assert r["ANNUITY_INCOME_RATIO"] == pytest.approx(0.1)
    assert r["CREDIT_GOODS_RATIO"] == pytest.approx(400000 / 360000)
    assert r["CREDIT_TERM"] == pytest.approx(0.05)
    assert r["AGE_YEARS"] == pytest.approx(10958 / 365.25)


def test_ratio_with_zero_or_null_denominator_is_null(app):
    assert pd.isna(app.loc[100003, "CREDIT_GOODS_RATIO"])
    assert pd.isna(app.loc[100004, "CREDIT_INCOME_RATIO"])
    assert pd.isna(app.loc[100004, "ANNUITY_INCOME_RATIO"])


def test_ext_source_summary(app):
    assert app.loc[100001, "EXT_SOURCE_MEAN"] == pytest.approx(0.6)
    assert app.loc[100001, "EXT_SOURCE_NNULL"] == 3
    assert app.loc[100002, "EXT_SOURCE_MEAN"] == pytest.approx(0.3)
    assert app.loc[100002, "EXT_SOURCE_NNULL"] == 1
    assert pd.isna(app.loc[100003, "EXT_SOURCE_MEAN"])
    assert app.loc[100003, "EXT_SOURCE_NNULL"] == 0


def test_employed_flag_zero_when_days_employed_null(app):
    assert pd.isna(app.loc[100005, "DAYS_EMPLOYED"])
    assert app.loc[100005, "FLAG_EMPLOYED_ANOM"] == 0


def test_run_sql_path_with_quote(fixture_parquet_dir, tmp_path):
    import shutil

    quoted = tmp_path / "o'brien"
    shutil.copytree(fixture_parquet_dir, quoted)
    with duckdb.connect() as con:
        assert len(run_sql(con, "application", quoted).df()) == 5
