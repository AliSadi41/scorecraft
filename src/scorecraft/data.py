"""Download the Home Credit data from Kaggle and convert it to Parquet."""

import subprocess
import zipfile
from pathlib import Path

import duckdb

from scorecraft.features import sql_path
from scorecraft.paths import DATA_PARQUET, DATA_RAW

COMPETITION = "home-credit-default-risk"
TABLES: tuple[str, ...] = (
    "application_train",
    "application_test",
    "bureau",
    "bureau_balance",
    "previous_application",
    "POS_CASH_balance",
    "installments_payments",
    "credit_card_balance",
)


def missing_raw_files(raw_dir: Path) -> list[str]:
    """Names of the expected CSV files that are not in ``raw_dir``."""
    return [f"{t}.csv" for t in TABLES if not (Path(raw_dir) / f"{t}.csv").exists()]


def download(raw_dir: Path = DATA_RAW) -> None:
    """Download and unzip the competition files with the Kaggle CLI."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(raw_dir)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise RuntimeError("Kaggle CLI not found. Run `uv sync` first.") from e
    except subprocess.CalledProcessError as e:
        msg = f"{e.stdout or ''}{e.stderr or ''}"
        if "403" in msg:
            raise RuntimeError(
                "Kaggle refused the download (403): accept the competition rules at "
                f"https://www.kaggle.com/competitions/{COMPETITION}/rules and retry."
            ) from e
        if "401" in msg or "credentials" in msg.lower() or "kaggle.json" in msg:
            raise RuntimeError(
                "Kaggle credentials missing or invalid: Kaggle > Settings > API Tokens > "
                "Generate New Token, then save the token to ~/.kaggle/access_token "
                "(or set KAGGLE_API_TOKEN)."
            ) from e
        raise RuntimeError(f"Kaggle download failed:\n{msg}") from e

    for z in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw_dir)


def to_parquet(
    raw_dir: Path = DATA_RAW, out_dir: Path = DATA_PARQUET, tables: tuple[str, ...] = TABLES
) -> dict[str, int]:
    """Convert each ``<table>.csv`` to ``<table>.parquet``; return row counts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with duckdb.connect() as con:
        for t in tables:
            src = sql_path(Path(raw_dir) / f"{t}.csv")
            dst = sql_path(out_dir / f"{t}.parquet")
            con.execute(
                f"COPY (SELECT * FROM read_csv_auto('{src}', sample_size=-1)) "
                f"TO '{dst}' (FORMAT parquet)"
            )
            counts[t] = con.execute(f"SELECT count(*) FROM '{dst}'").fetchone()[0]
    return counts
