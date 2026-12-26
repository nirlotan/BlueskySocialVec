"""Measures embeddings on users the model never saw.

Part of each held-out user's follow list is hidden. The user is represented, as in the paper,
by the average of the remaining entities, and the hidden ones should be close to that average.
"""
from __future__ import annotations

import numpy as np

from .corpus import Corpus


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def evaluate(vectors: np.ndarray, counts: np.ndarray, heldout: Corpus, *, hidden: float = 0.2,
             min_entities: int = 10, k: int = 100, max_users: int = 3000, seed: int = 0,
             batch: int = 256) -> dict:
    """
    auc: chance that a hidden follow scores higher than an account the user does not follow
        that is about equally popular. Popularity alone gives 0.5.
    recall_at_k: share of hidden follows among the k best-scoring accounts the user is not
        already known to follow. recall_at_k_popularity is the same for simply suggesting
        the most followed accounts.

    ``counts`` must be in descending order (entities are numbered by popularity).
    """
    rng = np.random.default_rng(seed)
    vectors = vectors.astype(np.float32)
    unit = _normalize(vectors)
    n = len(unit)
    users = np.flatnonzero(np.diff(heldout.offsets) >= min_entities)[:max_users]
    if len(users) == 0:
        return {"users": 0}

    wins, recall, recall_popularity = [], [], []
    popularity = -np.arange(n, dtype=np.float32)
    for start in range(0, len(users), batch):
        splits = []
        for u in users[start:start + batch]:
            shuffled = rng.permutation(heldout.user(u))
            cut = max(1, int(len(shuffled) * hidden))
            splits.append((shuffled[cut:], shuffled[:cut]))
        profiles = _normalize(np.stack([vectors[seen].mean(axis=0) for seen, _ in splits]))
        scores = profiles @ unit.T
        for score, (seen, target) in zip(scores, splits):
            followed = np.zeros(n, dtype=bool)
            followed[seen] = followed[target] = True
            # Entities are sorted by popularity, so close in rank means close in popularity.
            spread = np.maximum(5, target // 20)
            rival = np.clip(target + rng.integers(-spread, spread + 1), 0, n - 1)
            valid = ~followed[rival]
            if valid.any():
                a, b = score[target[valid]], score[rival[valid]]
                wins.append(np.mean((a > b) + 0.5 * (a == b)))
            for ranking, out in ((score, recall), (popularity, recall_popularity)):
                ranking = ranking.copy()
                ranking[seen] = -np.inf
                top = np.argpartition(-ranking, min(k, n - 1))[:k]
                out.append(np.isin(target, top).sum() / min(k, len(target)))
    return {
        "users": int(len(users)),
        "auc": float(np.mean(wins)) if wins else None,
        "k": k,
        "recall_at_k": float(np.mean(recall)),
        "recall_at_k_popularity": float(np.mean(recall_popularity)),
    }
