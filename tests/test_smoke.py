import scorecraft
from scorecraft.paths import DATA_PARQUET, DATA_PROCESSED, DATA_RAW, ROOT, SQL_DIR


def test_version():
    assert scorecraft.__version__ == "0.1.0"


def test_paths_under_root():
    for p in (DATA_RAW, DATA_PARQUET, DATA_PROCESSED, SQL_DIR):
        assert ROOT in p.parents
    assert (ROOT / "pyproject.toml").exists()
