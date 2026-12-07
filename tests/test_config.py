import pytest
from pydantic import ValidationError

from src.common.config import StrictConfig, config_hash, load_config


class Optim(StrictConfig):
    lr: float
    betas: tuple[float, float] = (0.9, 0.999)


class Run(StrictConfig):
    name: str
    optim: Optim


@pytest.fixture
def path(tmp_path):
    file = tmp_path / "run.yaml"
    file.write_text("name: a\noptim:\n  lr: 5.0e-5\n", encoding="utf-8")
    return file


def test_overrides_replace_nested_values(path):
    config = load_config(path, Run, ["optim.lr=1.0e-4", "name=b"])
    assert (config.name, config.optim.lr) == ("b", 1.0e-4)


@pytest.mark.parametrize("override", ["optim.momentum=1", "extra=1", "optim.lr=fast"])
def test_invalid_values_are_rejected(path, override):
    with pytest.raises(ValidationError):
        load_config(path, Run, [override])


@pytest.mark.parametrize("override", ["optim.lr", "=1", "name.first=a"])
def test_malformed_overrides_are_rejected(path, override):
    with pytest.raises(ValueError):
        load_config(path, Run, [override])


def test_hash_tracks_values_not_formatting(path, tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text("optim: {lr: 0.00005}\nname: a\n", encoding="utf-8")
    base = config_hash(load_config(path, Run))
    assert config_hash(load_config(other, Run)) == base
    assert config_hash(load_config(path, Run, ["optim.lr=1.0e-4"])) != base
