"""Turns follow lists into the training corpus: entities, and what each user follows of them."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extract import Follows


@dataclass
class Corpus:
    """User i follows the entities ``items[offsets[i]:offsets[i + 1]]``. Users are anonymous."""

    offsets: np.ndarray
    items: np.ndarray
    n_entities: int

    @property
    def n_users(self) -> int:
        return len(self.offsets) - 1

    def user(self, i: int) -> np.ndarray:
        return self.items[self.offsets[i]:self.offsets[i + 1]]

    def subset(self, users: np.ndarray) -> "Corpus":
        lengths = np.diff(self.offsets)[users]
        items = np.concatenate([self.user(u) for u in users]) if len(users) else self.items[:0]
        return Corpus(np.concatenate([[0], np.cumsum(lengths)]), items, self.n_entities)

    def save(self, path: str | Path) -> None:
        np.savez(path, offsets=self.offsets, items=self.items, n_entities=self.n_entities)

    @classmethod
    def load(cls, path: str | Path) -> "Corpus":
        with np.load(path) as f:
            return cls(f["offsets"], f["items"], int(f["n_entities"]))


def build_corpus(follows: Follows, min_followers: int, seed: int = 1) -> tuple[Corpus, np.ndarray, np.ndarray]:
    """Keep accounts followed by at least ``min_followers`` users, most followed first.

    Returns the corpus, the database id of every entity and its number of followers in the
    sample. Users left with fewer than two entities have no co-follows to learn from and are
    dropped. Users are shuffled, so nothing depends on the order they were collected in.
    """
    counts = np.bincount(follows.dst)
    entity_ids = np.flatnonzero(counts >= min_followers)
    if len(entity_ids) < 2:
        raise ValueError(
            f"Only {len(entity_ids)} accounts have {min_followers} or more followers in this sample; "
            "lower corpus.min_followers or collect more users")
    entity_ids = entity_ids[np.argsort(-counts[entity_ids], kind="stable")]

    index = np.full(len(counts), -1, dtype=np.int32)
    index[entity_ids] = np.arange(len(entity_ids), dtype=np.int32)
    mapped = index[follows.dst]
    kept = mapped >= 0
    kept_before = np.concatenate([[0], np.cumsum(kept)])
    offsets = kept_before[follows.offsets]
    corpus = Corpus(offsets, mapped[kept], len(entity_ids))

    usable = np.flatnonzero(np.diff(offsets) >= 2)
    usable = np.random.default_rng(seed).permutation(usable)
    return corpus.subset(usable), entity_ids, counts[entity_ids]


def split_users(corpus: Corpus, holdout: float) -> tuple[Corpus, Corpus]:
    """(training users, held-out users). Users are already in random order."""
    n = int(round(corpus.n_users * holdout))
    return corpus.subset(np.arange(n, corpus.n_users)), corpus.subset(np.arange(n))
