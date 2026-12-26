"""Trait classifiers: logistic regression on embeddings, as in the paper.

No classifier comes with a model, because they need labelled users. Train your own with
``train_classifier``; it is stored in the model's folder, since it only fits that model.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .exceptions import SocialVecError
from .storage import check_name


class Classifiers:
    def __init__(self, folder: Path):
        self._folder = folder
        self._models = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                        for p in sorted(folder.glob("*.json"))}

    @property
    def classifier_names(self) -> list[str]:
        return list(self._models)

    def info(self, name: str) -> dict:
        if name not in self._models:
            available = ", ".join(self._models) or "none have been trained for this model"
            raise SocialVecError(f"Unknown classifier {name!r}; available: {available}")
        return self._models[name]

    def predict_proba(self, name: str, vector: np.ndarray) -> dict[str, float]:
        """Probability of each of the two classes."""
        model = self.info(name)
        z = float(np.dot(_unit(vector), model["weights"]) + model["bias"])
        p = float(1 / (1 + np.exp(-np.clip(z, -500, 500))))
        return {model["classes"][0]: 1 - p, model["classes"][1]: p}

    def predict(self, name: str, vector: np.ndarray) -> tuple[str, float]:
        """The likelier class, and a confidence from 0 (can't tell) to 1 (certain)."""
        probabilities = self.predict_proba(name, vector)
        label = max(probabilities, key=probabilities.get)
        return label, 2 * probabilities[label] - 1

    def train(self, name: str, vectors: Sequence[np.ndarray], labels: Sequence[str]) -> dict:
        """Fit and store a classifier for two classes. Returns it with its cross-validated AUC."""
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import cross_val_score
        except ImportError as e:
            raise SocialVecError("Training a classifier needs scikit-learn: "
                                 "pip install 'bluesky-socialvec[classifier]'") from e
        check_name(name)
        classes, y = np.unique(np.asarray(labels, dtype=str), return_inverse=True)
        if len(classes) != 2:
            raise SocialVecError(f"Expected exactly two classes, got {list(classes)}")
        smallest = int(np.bincount(y).min())
        if smallest < 5:
            raise SocialVecError("Each class needs at least 5 labelled users")
        x = np.stack([_unit(v) for v in vectors])
        regression = LogisticRegression(class_weight="balanced", max_iter=2000)
        auc = cross_val_score(regression, x, y, cv=5, scoring="roc_auc").mean()
        regression.fit(x, y)
        model = {
            "classes": classes.tolist(),
            "weights": regression.coef_[0].tolist(),
            "bias": float(regression.intercept_[0]),
            "examples": len(y),
            "cross_validated_auc": float(auc),
        }
        self._folder.mkdir(parents=True, exist_ok=True)
        (self._folder / f"{name}.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
        self._models[name] = model
        return model


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)
