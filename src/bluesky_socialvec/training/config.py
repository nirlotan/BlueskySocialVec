"""Training settings: a YAML file plus ``section.key=value`` overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    db: str = "follows.db"
    users: str = "all"
    max_follows: int | None = None
    readers: int = 8


@dataclass
class CorpusConfig:
    min_followers: int = 50
    holdout: float = 0.02


@dataclass
class TrainConfig:
    dim: int = 100
    epochs: int = 10
    contexts: int = 8
    negatives: int = 5
    shared_negatives: int = 548
    batch_size: int = 16384
    lr: float = 0.01
    subsample: float = 1e-5
    seed: int = 1
    device: str = "auto"


@dataclass
class MetadataConfig:
    fetch: bool = True
    max_age_days: float = 30
    workers: int = 8


@dataclass
class OutputConfig:
    models: str = "models"
    work: str = "work"
    min_auc: float = 0.7


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    metadata: MetadataConfig = field(default_factory=MetadataConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def load_config(path: str | Path, overrides: tuple[str, ...] | list[str] = ()) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for item in overrides:
        key, sep, value = item.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot:
            raise ValueError(f"Expected section.key=value, got {item!r}")
        raw.setdefault(section, {})[name] = yaml.safe_load(value)

    config = Config()
    for section, values in raw.items():
        target = getattr(config, section, None)
        if target is None:
            raise ValueError(f"Unknown config section {section!r}")
        for name, value in (values or {}).items():
            if not hasattr(target, name):
                raise ValueError(f"Unknown setting {section}.{name}")
            default = getattr(target, name)
            if isinstance(default, float) and value is not None:
                value = float(value)  # YAML reads "1e-5" as text
            setattr(target, name, value)
    if config.data.users not in ("all", "walk"):
        raise ValueError(f"data.users must be 'all' or 'walk', got {config.data.users!r}")
    return config
