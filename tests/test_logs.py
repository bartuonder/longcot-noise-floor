import pytest

from src.common.logs import CsvLogger


def test_rows_survive_reopening(tmp_path):
    path = tmp_path / "metrics.csv"
    CsvLogger(path, ["step", "loss"]).log(step=1, loss=0.5)
    CsvLogger(path, ["step", "loss"]).log(loss=0.25, step=2)
    assert path.read_text() == "step,loss\n1,0.5\n2,0.25\n"


def test_header_mismatch_is_rejected(tmp_path):
    path = tmp_path / "metrics.csv"
    CsvLogger(path, ["step"])
    with pytest.raises(ValueError):
        CsvLogger(path, ["step", "loss"])


def test_row_with_wrong_keys_is_rejected(tmp_path):
    logger = CsvLogger(tmp_path / "metrics.csv", ["step", "loss"])
    with pytest.raises(ValueError):
        logger.log(step=1)
