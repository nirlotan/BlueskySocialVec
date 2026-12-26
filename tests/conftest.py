import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bluesky_socialvec import storage

N_USERS = 600
PER_GROUP = 30  # popular accounts per community


def make_db(path: Path) -> Path:
    """Users 1..600 each belong to one of two communities and mostly follow its accounts.

    Accounts 1001-1030 are popular in community 0, 1031-1060 in community 1. Everybody follows
    account 1061. Every user also follows one friend nobody else follows.
    """
    rng = np.random.default_rng(0)
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE users (id INTEGER PRIMARY KEY, did TEXT NOT NULL UNIQUE, handle TEXT NOT NULL,
                            status TEXT NOT NULL, follows_count INTEGER);
        CREATE TABLE follows (src INTEGER NOT NULL, dst INTEGER NOT NULL,
                              PRIMARY KEY (src, dst)) WITHOUT ROWID;
        CREATE TABLE walk_visits (id INTEGER PRIMARY KEY, user_id INTEGER, collected INTEGER);
    """)
    follows = []
    for user in range(1, N_USERS + 1):
        group = user % 2
        own = 1001 + group * PER_GROUP + rng.choice(PER_GROUP, 12, replace=False)
        other = 1001 + (1 - group) * PER_GROUP + rng.choice(PER_GROUP, 1)
        follows += [(user, int(d)) for d in (*own, *other, 1061, 5000 + user)]
    accounts = [(i, f"did:plc:{i}", f"user{i}.bsky.social",
                 "collected" if i <= N_USERS else "known", 15) for i in
                (*range(1, N_USERS + 1), *range(1001, 1062), *range(5001, 5001 + N_USERS))]
    # Somebody whose list was never finished: must not be used.
    accounts.append((900, "did:plc:900", "unfinished.bsky.social", "failed", None))
    follows.append((900, 1001))
    conn.executemany("INSERT INTO users VALUES (?,?,?,?,?)", accounts)
    conn.executemany("INSERT INTO follows VALUES (?,?)", follows)
    conn.executemany("INSERT INTO walk_visits (user_id, collected) VALUES (?,?)", [(1, 1), (2, 1), (3, 0)])
    conn.commit()
    conn.close()
    return path


@pytest.fixture(scope="session")
def db(tmp_path_factory) -> Path:
    return make_db(tmp_path_factory.mktemp("db") / "follows.db")


@pytest.fixture
def model_dir(tmp_path) -> Path:
    """A tiny hand-made model: cats and dogs point in different directions."""
    vectors = np.array([[4, 0, 0], [1, 0.1, 0], [0, 2, 0], [0.1, 1, 0], [0, 0, 1]], dtype=np.float32)
    entities = pd.DataFrame({
        "did": [f"did:plc:{n}" for n in ("cat", "kitten", "dog", "puppy", "gone")],
        "handle": ["cat.bsky.social", "Kitten.example.com", "dog.bsky.social", "puppy.bsky.social",
                   "handle.invalid"],
        "sample_followers": [100, 50, 40, 30, 20],
        "name": ["Cat", "Kitten", "Dog", "Puppy", ""],
        "description": "",
        "followers": pd.array([1000, None, 400, 300, None], "Int64"),
    })
    folder = tmp_path / "models" / "tiny"
    storage.save_model(folder, vectors, entities,
                       {"name": "tiny", "data": {"users_used": 5}, "metrics": {"auc": 0.9}})
    storage.set_latest(tmp_path / "models", "tiny")
    return folder


@pytest.fixture
def home(model_dir, monkeypatch) -> Path:
    monkeypatch.setenv(storage.HOME_VARIABLE, str(model_dir.parent))
    return model_dir.parent
