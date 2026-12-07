import subprocess

import pandas as pd
import pytest

from scorecraft import data


def test_missing_raw_files_lists_absent(tmp_path):
    assert data.missing_raw_files(tmp_path) == [f"{t}.csv" for t in data.TABLES]
    for t in data.TABLES:
        (tmp_path / f"{t}.csv").write_text("a\n1\n")
    assert data.missing_raw_files(tmp_path) == []


def test_to_parquet_roundtrip(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "pq"
    raw.mkdir()
    (raw / "bureau.csv").write_text("SK_ID_CURR,AMT_CREDIT_SUM\n1,10.5\n2,\n")
    counts = data.to_parquet(raw, out, tables=("bureau",))
    assert counts == {"bureau": 2}
    df = pd.read_parquet(out / "bureau.parquet")
    assert list(df.columns) == ["SK_ID_CURR", "AMT_CREDIT_SUM"]
    assert df["AMT_CREDIT_SUM"].isna().sum() == 1


def test_download_403_message(tmp_path, monkeypatch):
    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "kaggle", output="", stderr="403 - Forbidden")

    monkeypatch.setattr(data.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="accept the competition rules"):
        data.download(tmp_path)


def test_download_401_message_points_to_token(tmp_path, monkeypatch):
    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "kaggle", output="", stderr="401 - Unauthorized")

    monkeypatch.setattr(data.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="access_token"):
        data.download(tmp_path)
