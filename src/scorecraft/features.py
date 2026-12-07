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
    return con.sql(query.replace("{parquet_dir}", sql_path(parquet_dir)))


def sql_path(path: Path) -> str:
    """Path as the inside of a single-quoted SQL string literal."""
    return Path(path).as_posix().replace("'", "''")


HISTORY_QUERIES: tuple[str, ...] = ("bureau", "previous", "installments", "pos_cash", "credit_card")


# Count columns: NULL after the LEFT JOIN means "no history", i.e. 0.
COUNT_COLS: tuple[str, ...] = (
    "BUR_N_LOANS",
    "BUR_N_ACTIVE",
    "PREV_N_APPS",
    "PREV_N_APPROVED",
    "PREV_N_REFUSED",
    "INST_N",
    "POS_N_COMPLETED",
    "CC_N_MONTHS",
)


def build_features(parquet_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(features, protected)``, one row per application.

    History tables are aggregated per applicant *before* the join, so a LEFT JOIN
    on SK_ID_CURR keeps every application exactly once. Applicants without any
    history get 0 for count columns and NULL for everything else.
    """
    pq = sql_path(parquet_dir)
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
    features[list(COUNT_COLS)] = features[list(COUNT_COLS)].fillna(0).astype("int64")
    return features, protected
