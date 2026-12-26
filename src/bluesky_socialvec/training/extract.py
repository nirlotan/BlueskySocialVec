"""Reads the follow graph out of a skyblue-collect SQLite database, without changing it."""
from __future__ import annotations

import sqlite3
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

READ_CHUNK = 16 * 1024 * 1024


@dataclass
class Follows:
    """Follow lists back to back: user i follows ``dst[offsets[i]:offsets[i + 1]]``."""

    offsets: np.ndarray
    dst: np.ndarray

    @property
    def n_users(self) -> int:
        return len(self.offsets) - 1


def connect(db: str | Path) -> sqlite3.Connection:
    path = Path(db).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No follow database at {path}")
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def warm_cache(db: str | Path) -> None:
    """Read the file once, front to back.

    SQLite reads tables in page order, which is scattered over the file. On a spinning disk
    that takes many minutes; one sequential pass first puts the file in the system's cache.
    """
    with open(db, "rb", buffering=0) as f:
        while f.read(READ_CHUNK):
            pass


def select_users(conn: sqlite3.Connection, users: str = "all",
                 max_follows: int | None = None) -> np.ndarray:
    """Ids (sorted) of the users whose complete follow lists make up the sample."""
    sql = "SELECT id FROM users WHERE status = 'collected'"
    params: list = []
    if users == "walk":
        sql += " AND id IN (SELECT user_id FROM walk_visits WHERE collected = 1)"
    if max_follows is not None:
        sql += " AND follows_count <= ?"
        params.append(max_follows)
    return np.array(sorted(r[0] for r in conn.execute(sql, params)), dtype=np.int64)


def _read_range(db: str, first: int, last: int) -> np.ndarray:
    conn = connect(db)
    try:
        cursor = conn.execute(
            "SELECT src, dst FROM follows WHERE src BETWEEN ? AND ? ORDER BY src, dst", (first, last))
        cursor.arraysize = 100_000
        return np.fromiter(cursor, dtype=np.dtype((np.int32, 2)))
    finally:
        conn.close()


def read_follows(db: str | Path, user_ids: np.ndarray, readers: int = 8) -> Follows:
    """Follow lists of ``user_ids``.

    The collector stores each user in one transaction, so every list is complete even if the
    collector is running: users finished after ``user_ids`` was read are simply left out.
    """
    if len(user_ids) == 0:
        raise ValueError("The database has no collected users that match the settings")
    parts = np.array_split(user_ids, max(1, min(readers * 4, len(user_ids))))
    ranges = [(int(p[0]), int(p[-1])) for p in parts]
    if readers > 1:
        with ProcessPoolExecutor(readers) as pool:
            chunks = list(pool.map(_read_range, [str(db)] * len(ranges), *zip(*ranges)))
    else:
        chunks = [_read_range(str(db), a, b) for a, b in ranges]

    src = np.concatenate([c[:, 0] for c in chunks])
    dst = np.concatenate([c[:, 1] for c in chunks])
    position = np.searchsorted(user_ids, src)
    position[position == len(user_ids)] = 0
    wanted = user_ids[position] == src
    lengths = np.bincount(position[wanted], minlength=len(user_ids))
    return Follows(np.concatenate([[0], np.cumsum(lengths)]), dst[wanted])


def read_accounts(conn: sqlite3.Connection, ids: np.ndarray) -> list[tuple[str, str]]:
    """(did, handle) for every id, in the same order."""
    conn.execute("CREATE TEMP TABLE wanted (id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT INTO wanted VALUES (?)", ((int(i),) for i in ids))
    found = {i: (did, handle) for i, did, handle in conn.execute(
        "SELECT u.id, u.did, u.handle FROM wanted w JOIN users u ON u.id = w.id")}
    conn.execute("DROP TABLE wanted")
    return [found[int(i)] for i in ids]
