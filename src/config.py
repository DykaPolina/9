from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class Config:
    data: Dict[str, Any]
    training: Dict[str, Any]
    model: Dict[str, Any]
    loss: Dict[str, Any]
    metrics: Dict[str, Any]
    outputs: Dict[str, Any]
    project: Dict[str, Any]


def load_config(path: str | Path) -> Config:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Config(
        data=raw["data"],
        training=raw["training"],
        model=raw["model"],
        loss=raw["loss"],
        metrics=raw["metrics"],
        outputs=raw["outputs"],
        project=raw["project"],
    )
