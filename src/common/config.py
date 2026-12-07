"""Schema-validated YAML configs with command line overrides."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class StrictConfig(BaseModel):
    """Base schema: unknown keys are errors and instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _apply_override(data: dict[str, Any], override: str) -> None:
    key, separator, value = override.partition("=")
    if not separator or not key:
        raise ValueError(f"override must look like key.sub=value, got {override!r}")
    *parents, leaf = key.split(".")
    for parent in parents:
        data = data.setdefault(parent, {})
        if not isinstance(data, dict):
            raise ValueError(f"override {key!r} descends into a non-mapping value")
    data[leaf] = yaml.safe_load(value)


def load_config[T: StrictConfig](path: Path, schema: type[T], overrides: Sequence[str] = ()) -> T:
    """Load a YAML file, apply `key.sub=value` overrides and validate."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for override in overrides:
        _apply_override(data, override)
    return schema.model_validate(data)


def config_hash(config: StrictConfig) -> str:
    """Return a sha256 digest that ignores key order and YAML formatting."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()
