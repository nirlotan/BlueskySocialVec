"""Look up, compare and combine the embeddings of popular Bluesky accounts."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np
import pandas as pd

from . import bluesky, storage
from .classifier import Classifiers
from .exceptions import AccountNotFoundError, InvalidAccountError

Account = str
Entity = Union[Account, np.ndarray]


class SocialVec:
    """A trained model.

    Accounts are given as a DID (``did:plc:...``) or a handle. Handles are case-insensitive, may
    start with ``@``, and may leave out ``.bsky.social``.
    """

    def __init__(self, model_name: str | Path = storage.LATEST):
        self.path = storage.find_model(model_name)
        self.vectors, self.entities, self.info = storage.load_model(self.path)
        self.model_name: str = self.info["name"]
        self._unit = self.vectors / np.maximum(
            np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12)
        self._by_did = {did: i for i, did in enumerate(self.entities["did"])}
        # Entities are ordered by popularity; if two share a handle, the more popular one gets it.
        self._by_handle: dict[str, int] = {}
        for i, handle in enumerate(self.entities["handle"]):
            if handle and handle != "handle.invalid":
                self._by_handle.setdefault(handle.lower(), i)
        self.classifier = Classifiers(self.path / "classifiers")

    def __len__(self) -> int:
        return len(self.vectors)

    def __contains__(self, account: object) -> bool:
        try:
            self._index(account)
        except (InvalidAccountError, AccountNotFoundError):
            return False
        return True

    def __repr__(self) -> str:
        return f"SocialVec({self.model_name!r}: {len(self):,} accounts, {self.dim} dimensions)"

    @property
    def dim(self) -> int:
        return self.vectors.shape[1]

    # --- accounts -------------------------------------------------------------------------

    def _index(self, account: object) -> int:
        if not isinstance(account, str) or not account.strip().lstrip("@"):
            raise InvalidAccountError(f"Expected a handle or a DID, got {account!r}")
        text = account.strip()
        if text.startswith("did:"):
            index = self._by_did.get(text)
        else:
            handle = text.lstrip("@").lower()
            index = self._by_handle.get(handle)
            if index is None and "." not in handle:
                index = self._by_handle.get(f"{handle}.bsky.social")
        if index is None:
            raise AccountNotFoundError(f"{account} is not in SocialVec model {self.model_name}")
        return index

    def get_userid(self, handle: Account) -> str:
        """The DID of an account."""
        return self.entities["did"].iat[self._index(handle)]

    def get_handle(self, did: Account) -> str:
        """The handle of an account."""
        return self.entities["handle"].iat[self._index(did)]

    def search(self, text: str, topn: int = 10) -> pd.DataFrame:
        """Entities whose handle or name contains ``text``, most followed first."""
        match = (self.entities["handle"].str.contains(text, case=False, regex=False)
                 | self.entities["name"].str.contains(text, case=False, regex=False))
        return self.entities[match].head(topn).reset_index(drop=True)

    # --- embeddings -----------------------------------------------------------------------

    def __getitem__(self, account: Account) -> np.ndarray:
        return self.vectors[self._index(account)].copy()

    def get_embeddings(self, account: Account) -> np.ndarray:
        """Same as ``sv[account]``."""
        return self[account]

    def get_average_embeddings(self, accounts: Iterable[Account]) -> tuple[np.ndarray, int]:
        """Represent a user by the accounts they follow.

        Returns the average embedding and how many of the accounts it is based on. Accounts
        without an embedding are skipped; if none is left the vector is all zeros.
        """
        if isinstance(accounts, str):
            raise InvalidAccountError("Expected a list of accounts, got a single string")
        found = [self._index(a) for a in accounts if a in self]
        if not found:
            return np.zeros(self.dim, dtype=np.float32), 0
        return self.vectors[found].mean(axis=0), len(found)

    def get_user_embedding(self, user: Account) -> tuple[np.ndarray, int]:
        """The same for any Bluesky user, whose follows are looked up online now."""
        if not isinstance(user, str) or not user.strip().lstrip("@"):
            raise InvalidAccountError(f"Expected a handle or a DID, got {user!r}")
        return self.get_average_embeddings(bluesky.get_follows(user.strip().lstrip("@")))

    def _direction(self, entity: Entity) -> np.ndarray:
        if isinstance(entity, np.ndarray):
            if entity.shape != (self.dim,):
                raise InvalidAccountError(f"Expected a vector of {self.dim} numbers, got shape {entity.shape}")
            return entity / max(float(np.linalg.norm(entity)), 1e-12)
        return self._unit[self._index(entity)]

    # --- similarity -----------------------------------------------------------------------

    def get_similarity(self, entity1: Entity, entity2: Entity) -> float:
        """Cosine similarity of two accounts or vectors."""
        return float(self._direction(entity1) @ self._direction(entity2))

    def get_orientation(self, entity: Entity, toward: Entity, away_from: Entity) -> float:
        """Which of two anchor accounts ``entity`` is socially closer to.

        The paper's political orientation score, sim(toward) - sim(away_from): with a Republican
        and a Democratic anchor, positive means a more Republican audience.
        """
        return self.get_similarity(entity, toward) - self.get_similarity(entity, away_from)

    def get_similar(self, entity: Entity | Sequence[Entity], topn: int = 10,
                    min_followers: int = 0) -> pd.DataFrame:
        """The accounts most similar to an account, a vector, or a list of them (averaged).

        The accounts asked about are left out. ``min_followers`` hides accounts followed by fewer
        of the sampled users.
        """
        several = isinstance(entity, (list, tuple))
        parts = list(entity) if several else [entity]
        if not parts:
            raise InvalidAccountError("Expected at least one account")
        query = self._direction(np.mean([self._direction(p) for p in parts], axis=0))
        scores = self._unit @ query
        scores[[self._index(p) for p in parts if isinstance(p, str)]] = -np.inf
        if min_followers:
            scores[self.entities["sample_followers"].to_numpy() < min_followers] = -np.inf
        topn = max(0, min(topn, int(np.isfinite(scores).sum())))
        best = np.argpartition(-scores, topn - 1)[:topn] if topn else np.array([], dtype=int)
        best = best[np.argsort(-scores[best], kind="stable")]
        result = self.entities.iloc[best].reset_index(drop=True)
        result.insert(1, "similarity", scores[best])
        return result
