import numpy as np
import pandas as pd
import pytest

from scorecraft.split import make_split


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": (rng.random(n) < 0.08).astype(int),
            "IS_TRAIN": 1,
        }
    )


def test_sets_are_disjoint_and_cover_train(frame):
    s = make_split(frame)
    assert s["SK_ID_CURR"].is_unique
    assert set(s["SK_ID_CURR"]) == set(frame["SK_ID_CURR"])
    assert set(s["SPLIT"]) == {"train", "valid", "test"}


def test_proportions(frame):
    share = make_split(frame)["SPLIT"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.01)
    assert share["valid"] == pytest.approx(0.15, abs=0.01)
    assert share["test"] == pytest.approx(0.15, abs=0.01)


def test_stratified_by_target(frame):
    s = make_split(frame).merge(frame, on="SK_ID_CURR")
    overall = frame["TARGET"].mean()
    for _, g in s.groupby("SPLIT"):
        assert g["TARGET"].mean() == pytest.approx(overall, abs=0.01)


def test_reproducible(frame):
    pd.testing.assert_frame_equal(make_split(frame), make_split(frame))


def test_kaggle_test_rows_are_excluded(frame):
    extra = pd.DataFrame({"SK_ID_CURR": [5000], "TARGET": [np.nan], "IS_TRAIN": [0]})
    s = make_split(pd.concat([frame, extra]))
    assert 5000 not in set(s["SK_ID_CURR"])


def test_train_rows_excludes_valid_and_test(frame):
    from scorecraft.split import train_rows

    split = make_split(frame)
    rows = train_rows(frame, split)
    held_out = set(split.loc[split["SPLIT"] != "train", "SK_ID_CURR"])
    assert len(rows) == (split["SPLIT"] == "train").sum()
    assert not held_out & set(rows["SK_ID_CURR"])
