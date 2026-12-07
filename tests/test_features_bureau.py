import duckdb
import pandas as pd
import pytest

from scorecraft.features import run_sql


@pytest.fixture
def bur(fixture_parquet_dir) -> pd.DataFrame:
    with duckdb.connect() as con:
        return run_sql(con, "bureau", fixture_parquet_dir).df().set_index("SK_ID_CURR")


def test_one_row_per_applicant_with_history(bur):
    assert sorted(bur.index) == [100001, 100003]
    assert bur.index.is_unique


def test_loan_counts_and_amounts(bur):
    r = bur.loc[100001]
    assert r["BUR_N_LOANS"] == 2
    assert r["BUR_N_ACTIVE"] == 1
    assert r["BUR_SUM_DEBT"] == pytest.approx(40000)
    assert r["BUR_SUM_CREDIT"] == pytest.approx(150000)
    assert r["BUR_DEBT_CREDIT_RATIO"] == pytest.approx(40000 / 150000)
    assert r["BUR_MAX_OVERDUE_DAYS"] == 10
    assert r["BUR_SUM_OVERDUE"] == pytest.approx(500)
    assert r["BUR_DAYS_LAST_CREDIT"] == -300


def test_monthly_status_ignores_c_and_x(bur):
    # statuses 0,1,C,X,C,0 -> C (closed) and X (unknown) excluded, 1 late month of 3
    assert bur.loc[100001, "BUR_MAX_DPD_BUCKET"] == 1
    assert bur.loc[100001, "BUR_SHARE_MONTHS_LATE"] == pytest.approx(1 / 3)


def test_loan_with_only_closed_or_unknown_months(bur):
    r = bur.loc[100003]
    assert r["BUR_N_LOANS"] == 1
    assert pd.isna(r["BUR_SUM_DEBT"])
    assert pd.isna(r["BUR_MAX_DPD_BUCKET"])
    assert pd.isna(r["BUR_SHARE_MONTHS_LATE"])
