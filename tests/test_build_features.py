import numpy as np
import pandas as pd
import pytest

from scorecraft.features import build_features


@pytest.fixture
def built(fixture_parquet_dir):
    return build_features(fixture_parquet_dir)


def test_one_row_per_application(built):
    features, _ = built
    assert len(features) == 5
    assert features["SK_ID_CURR"].is_unique


def test_applicant_without_history_is_kept(built):
    f = built[0].set_index("SK_ID_CURR").loc[100002]
    assert f["BUR_N_LOANS"] == 0
    assert f["PREV_N_APPS"] == 0
    assert f["INST_N"] == 0
    assert f["CC_N_MONTHS"] == 0
    assert f["HAS_BUREAU"] == 0
    assert f["HAS_PREV"] == 0
    assert pd.isna(f["BUR_SUM_DEBT"])
    assert pd.isna(f["INST_SHARE_LATE"])


def test_history_is_joined(built):
    f = built[0].set_index("SK_ID_CURR").loc[100001]
    assert f["HAS_BUREAU"] == 1
    assert f["BUR_N_LOANS"] == 2
    assert f["PREV_N_APPS"] == 3
    assert f["CC_MEAN_UTILIZATION"] == pytest.approx(0.65)


def test_protected_attributes_are_separate(built):
    features, protected = built
    assert "CODE_GENDER" not in features.columns
    assert list(protected.columns) == ["SK_ID_CURR", "CODE_GENDER"]
    assert len(protected) == 5


def test_no_infinite_values(built):
    num = built[0].select_dtypes("number").to_numpy(dtype=float)
    assert not np.isinf(num).any()


def test_count_cols_are_explicit(built):
    from scorecraft.features import COUNT_COLS

    features, _ = built
    assert set(COUNT_COLS) <= set(features.columns)
    for c in COUNT_COLS:
        assert features[c].dtype == "int64", c
