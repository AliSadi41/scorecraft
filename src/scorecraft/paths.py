"""Project paths. Everything is resolved from the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PARQUET = ROOT / "data" / "parquet"
DATA_PROCESSED = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
