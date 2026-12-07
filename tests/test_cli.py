import pandas as pd

from scorecraft import __main__ as cli


def test_features_command_writes_files(fixture_parquet_dir, tmp_path, monkeypatch):
    out = tmp_path / "processed"
    monkeypatch.setattr(cli, "DATA_PARQUET", fixture_parquet_dir)
    monkeypatch.setattr(cli, "DATA_PROCESSED", out)
    cli.main(["features"])
    assert len(pd.read_parquet(out / "features.parquet")) == 5
    assert len(pd.read_parquet(out / "protected.parquet")) == 5
