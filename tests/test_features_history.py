import duckdb
import numpy as np
import pandas as pd
import pytest

from scorecraft.features import run_sql


def _run(name, parquet_dir) -> pd.DataFrame:
    with duckdb.connect() as con:
        df = run_sql(con, name, parquet_dir).df().set_index("SK_ID_CURR")
    assert df.index.is_unique
    return df


def test_previous_applications(fixture_parquet_dir):
    r = _run("previous", fixture_parquet_dir).loc[100001]
    assert r["PREV_N_APPS"] == 3
    assert r["PREV_N_APPROVED"] == 2
    assert r["PREV_N_REFUSED"] == 1
    assert r["PREV_REFUSED_SHARE"] == pytest.approx(1 / 3)
    # refused application has AMT_CREDIT 0 -> its ratio is NULL and skipped
    assert r["PREV_MEAN_APP_CREDIT_RATIO"] == pytest.approx((100000 / 110000 + 1.0) / 2)
    assert r["PREV_DAYS_LAST_DECISION"] == -50


def test_installments(fixture_parquet_dir):
    r = _run("installments", fixture_parquet_dir).loc[100001]
    assert r["INST_N"] == 4
    assert r["INST_SHARE_LATE"] == pytest.approx(0.25)
    assert r["INST_MEAN_DAYS_LATE"] == pytest.approx(1.25)  # early payments count as 0
    assert r["INST_SHARE_UNDERPAID"] == pytest.approx(0.25)


def test_pos_cash(fixture_parquet_dir):
    r = _run("pos_cash", fixture_parquet_dir).loc[100001]
    assert r["POS_MAX_DPD"] == 3
    assert r["POS_MEAN_DPD_DEF"] == pytest.approx(0)
    assert r["POS_N_COMPLETED"] == 1


def test_credit_card(fixture_parquet_dir):
    cc = _run("credit_card", fixture_parquet_dir)
    assert cc.loc[100001, "CC_MEAN_UTILIZATION"] == pytest.approx(0.65)
    assert cc.loc[100001, "CC_MAX_DPD"] == 2
    assert cc.loc[100001, "CC_N_MONTHS"] == 2


def test_credit_card_zero_limit_is_null_not_infinite(fixture_parquet_dir):
    cc = _run("credit_card", fixture_parquet_dir)
    assert pd.isna(cc.loc[100003, "CC_MEAN_UTILIZATION"])
    assert cc.loc[100003, "CC_N_MONTHS"] == 1
    assert not np.isinf(cc.select_dtypes("number").to_numpy(dtype=float)).any()


def test_installments_split_payment_is_not_underpaid(fixture_parquet_dir):
    # installment 2 is paid in two rows (600 + 400) on time: one installment, fully paid
    r = _run("installments", fixture_parquet_dir).loc[100001]
    assert r["INST_N"] == 4
    assert r["INST_SHARE_UNDERPAID"] == pytest.approx(1 / 4)
