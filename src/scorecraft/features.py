"""Build the applicant-level feature table from the SQL files in ``sql/``."""

from pathlib import Path

import duckdb
import pandas as pd

from scorecraft.paths import SQL_DIR


def run_sql(
    con: duckdb.DuckDBPyConnection, name: str, parquet_dir: Path
) -> duckdb.DuckDBPyRelation:
    """Run ``sql/<name>.sql`` with ``{parquet_dir}`` filled in."""
    query = (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")
    return con.sql(query.replace("{parquet_dir}", Path(parquet_dir).as_posix()))


HISTORY_QUERIES: tuple[str, ...] = ("bureau", "previous", "installments", "pos_cash", "credit_card")


def _is_count(col: str) -> bool:
    return col.endswith("_N") or "_N_" in col


def build_features(parquet_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(features, protected)``, one row per application.

    History tables are aggregated per applicant *before* the join, so a LEFT JOIN
    on SK_ID_CURR keeps every application exactly once. Applicants without any
    history get 0 for count columns and NULL for everything else.
    """
    pq = Path(parquet_dir).as_posix()
    with duckdb.connect() as con:
        con.register("app", run_sql(con, "application", parquet_dir))
        for name in HISTORY_QUERIES:
            con.register(name, run_sql(con, name, parquet_dir))
        joins = "\n".join(f"LEFT JOIN {n} USING (SK_ID_CURR)" for n in HISTORY_QUERIES)
        features = con.sql(f"SELECT * FROM app {joins} ORDER BY SK_ID_CURR").df()
        protected = con.sql(
            f"""
            SELECT SK_ID_CURR, CODE_GENDER FROM read_parquet('{pq}/application_train.parquet')
            UNION ALL
            SELECT SK_ID_CURR, CODE_GENDER FROM read_parquet('{pq}/application_test.parquet')
            ORDER BY SK_ID_CURR
            """
        ).df()

    features["HAS_BUREAU"] = features["BUR_N_LOANS"].notna().astype("int8")
    features["HAS_PREV"] = features["PREV_N_APPS"].notna().astype("int8")
    counts = [c for c in features.columns if _is_count(c)]
    features[counts] = features[counts].fillna(0).astype("int64")
    return features, protected
