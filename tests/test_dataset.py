import pandas as pd
import pytest

from scorecraft.dataset import NON_FEATURE_COLS, make_splits
from scorecraft.features import build_features


@pytest.fixture
def splits(fixture_parquet_dir):
    features, _ = build_features(fixture_parquet_dir)
    # 100003 has NAME_CONTRACT_TYPE "Revolving loans", unseen in train
    split = pd.DataFrame(
        {"SK_ID_CURR": [100001, 100002, 100003], "SPLIT": ["train", "train", "valid"]}
    )
    return make_splits(features, split)


def test_no_label_or_id_in_X(splits):
    for s in splits.values():
        assert not set(NON_FEATURE_COLS) & set(s.X.columns)
        assert "CODE_GENDER" not in s.X.columns


def test_split_sizes_match_split_table(splits):
    assert len(splits["train"].X) == 2
    assert len(splits["valid"].X) == 1
    assert len(splits["test"].X) == 0
    assert list(splits["train"].ids) == [100001, 100002]
    assert list(splits["train"].y) == [0, 1]


def test_unseen_category_becomes_nan(splits):
    col = splits["valid"].X["NAME_CONTRACT_TYPE"]
    assert isinstance(col.dtype, pd.CategoricalDtype)
    assert col.isna().all()
    assert list(splits["train"].X["NAME_CONTRACT_TYPE"].cat.categories) == ["Cash loans"]


def test_apply_categories_matches_train_levels():
    from scorecraft.dataset import apply_categories

    df = pd.DataFrame({"C": ["a", "zz", None], "N": [1, 2, 3]})
    out = apply_categories(df, {"C": ["a", "b"]})
    assert list(out["C"].cat.categories) == ["a", "b"]
    assert out["C"].iloc[0] == "a"
    assert out["C"].iloc[1:].isna().all()
    assert df["C"].iloc[1] == "zz"  # input untouched


def test_train_categories_from_train_rows_only():
    from scorecraft.dataset import train_categories

    df = pd.DataFrame({"C": ["b", "a", "x"], "N": [1, 2, 3]})
    cats = train_categories(df, pd.Series([True, True, False]))
    assert cats == {"C": ["a", "b"]}
