import pandas as pd

from scorecraft.data import TABLES


def test_fixture_shapes(fixture_parquet_dir):
    for t in TABLES:
        assert (fixture_parquet_dir / f"{t}.parquet").exists(), t
    train = pd.read_parquet(fixture_parquet_dir / "application_train.parquet")
    assert len(train) == 3
    test = pd.read_parquet(fixture_parquet_dir / "application_test.parquet")
    assert "TARGET" not in test.columns
