"""Build the applicant-level feature table from the SQL files in ``sql/``."""

from pathlib import Path

import duckdb

from scorecraft.paths import SQL_DIR


def run_sql(
    con: duckdb.DuckDBPyConnection, name: str, parquet_dir: Path
) -> duckdb.DuckDBPyRelation:
    """Run ``sql/<name>.sql`` with ``{parquet_dir}`` filled in."""
    query = (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")
    return con.sql(query.replace("{parquet_dir}", Path(parquet_dir).as_posix()))
