"""How a trained model is stored: a folder that can be copied anywhere.

    vectors.npy        one row per entity
    entities.parquet   did, handle, name, description, ... in the same order
    model.json         how it was made and how good it is
    classifiers/       optional trait classifiers
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .exceptions import ModelNotFoundError, SocialVecError

HOME_VARIABLE = "BLUESKY_SOCIALVEC_HOME"
LATEST = "latest"


def check_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or name in (LATEST, "latest.txt"):
        raise SocialVecError(f"{name!r} can't be used as a model name")


def save_model(folder: Path, vectors: np.ndarray, entities: pd.DataFrame, info: dict) -> None:
    if len(vectors) != len(entities):
        raise SocialVecError(f"{len(vectors)} vectors for {len(entities)} entities")
    # Built under another name and then renamed, so a half-written model is never picked up.
    building = folder.with_name(f".{folder.name}.partial")
    building.mkdir(parents=True, exist_ok=True)
    np.save(building / "vectors.npy", vectors.astype(np.float32))
    entities.to_parquet(building / "entities.parquet", index=False)
    (building / "model.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    building.rename(folder)


def load_model(folder: Path) -> tuple[np.ndarray, pd.DataFrame, dict]:
    try:
        vectors = np.load(folder / "vectors.npy")
        entities = pd.read_parquet(folder / "entities.parquet")
        info = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ModelNotFoundError(f"{folder} is not a complete model: {e}") from e
    if len(vectors) != len(entities):
        raise SocialVecError(f"{folder} is damaged: {len(vectors)} vectors, {len(entities)} entities")
    return vectors, entities, info


def set_latest(models: Path, name: str) -> None:
    temporary = models / "latest.tmp"
    temporary.write_text(name, encoding="utf-8")
    os.replace(temporary, models / "latest.txt")


def model_homes() -> list[Path]:
    """Folders searched for models: the environment variable, else ./models and this checkout's."""
    if os.environ.get(HOME_VARIABLE):
        return [Path(os.environ[HOME_VARIABLE])]
    return [Path("models"), Path(__file__).resolve().parents[2] / "models"]


def find_model(name: str | Path = LATEST) -> Path:
    """Folder of a model given by name, by path, or as ``"latest"``."""
    if (Path(name) / "model.json").is_file():
        return Path(name)
    for home in model_homes():
        chosen = str(name)
        if chosen == LATEST:
            pointer = home / "latest.txt"
            if not pointer.is_file():
                continue
            chosen = pointer.read_text(encoding="utf-8").strip()
        if (home / chosen / "model.json").is_file():
            return home / chosen
    searched = ", ".join(str(h.resolve()) for h in model_homes())
    raise ModelNotFoundError(f"No model {str(name)!r} in {searched}. Train one with run.bat / run.sh, "
                             f"or set {HOME_VARIABLE} to the folder that holds your models")


def list_models() -> list[Path]:
    found = {p.parent.resolve() for home in model_homes() if home.is_dir()
             for p in home.glob("*/model.json") if not p.parent.name.startswith(".")}
    return sorted(found)
