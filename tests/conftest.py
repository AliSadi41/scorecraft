import pytest

from tests.fixtures.make_fixture import write


@pytest.fixture
def fixture_parquet_dir(tmp_path):
    return write(tmp_path / "parquet")
