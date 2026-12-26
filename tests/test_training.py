import sqlite3
from contextlib import closing

import numpy as np
import pytest
import torch

from bluesky_socialvec.training import extract, sgns
from bluesky_socialvec.training.config import TrainConfig, load_config
from bluesky_socialvec.training.corpus import Corpus, build_corpus, split_users
from bluesky_socialvec.training.evaluate import evaluate


def read(db, readers=1, **options):
    with closing(extract.connect(db)) as conn:
        ids = extract.select_users(conn, **options)
    return ids, extract.read_follows(db, ids, readers)


@pytest.mark.parametrize("readers", [1, 3])
def test_follow_lists_match_the_database(db, readers):
    ids, follows = read(db, readers)
    assert ids.tolist() == list(range(1, 601))  # not the unfinished user 900
    with closing(sqlite3.connect(db)) as conn:
        for i in (0, 1, 299, 599):
            expected = [r[0] for r in conn.execute(
                "SELECT dst FROM follows WHERE src = ? ORDER BY dst", (int(ids[i]),))]
            assert follows.dst[follows.offsets[i]:follows.offsets[i + 1]].tolist() == expected
    assert follows.offsets[-1] == len(follows.dst) == 600 * 15


def test_users_can_be_filtered(db):
    assert read(db, users="walk")[0].tolist() == [1, 2]
    assert len(read(db, max_follows=15)[0]) == 600
    with closing(extract.connect(db)) as conn:
        assert len(extract.select_users(conn, max_follows=14)) == 0


def test_database_is_opened_read_only(db):
    with closing(extract.connect(db)) as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM follows")
    with pytest.raises(FileNotFoundError):
        extract.connect(db.parent / "missing.db")


def test_corpus_keeps_only_popular_accounts_by_popularity():
    follows = extract.Follows(np.array([0, 3, 5, 7, 8]), np.array([10, 20, 30, 10, 20, 10, 40, 30]))
    corpus, entity_ids, counts = build_corpus(follows, min_followers=2)
    assert entity_ids.tolist() == [10, 20, 30] and counts.tolist() == [3, 2, 2]
    # The third and fourth users are left with one entity: nothing to learn from.
    assert sorted(sorted(corpus.user(i).tolist()) for i in range(corpus.n_users)) == [[0, 1], [0, 1, 2]]


def test_corpus_explains_when_nothing_is_popular():
    with pytest.raises(ValueError, match="min_followers"):
        build_corpus(extract.Follows(np.array([0, 1]), np.array([1])), min_followers=2)


def test_split_and_save(tmp_path, db):
    corpus, _, _ = build_corpus(read(db)[1], 20)
    training, heldout = split_users(corpus, 0.1)
    assert (training.n_users, heldout.n_users) == (540, 60)
    assert np.array_equal(np.concatenate([heldout.items, training.items]), corpus.items)
    corpus.save(tmp_path / "c.npz")
    loaded = Corpus.load(tmp_path / "c.npz")
    assert np.array_equal(loaded.items, corpus.items) and np.array_equal(loaded.offsets, corpus.offsets)


def test_partners_are_uniform_over_the_rest_of_the_users_list():
    lengths = torch.tensor([3, 0, 2, 4])
    offsets = lengths.cumsum(0) - lengths
    position = torch.arange(9)
    user = torch.repeat_interleave(torch.arange(4), lengths)
    partner = sgns.sample_partners(offsets, lengths, user, position, 4000,
                                   torch.Generator().manual_seed(0))
    for p in range(9):
        same_user = set(torch.nonzero(user == user[p]).flatten().tolist()) - {p}
        values, counts = partner[p].unique(return_counts=True)
        assert set(values.tolist()) == same_user
        assert counts.min() > 0.85 * 4000 / len(same_user)


def test_frequent_accounts_are_kept_less_often():
    keep = sgns.keep_probability(torch.tensor([10_000, 100, 1]), 1e-3)
    assert keep[0] < keep[1] <= keep[2] == 1
    assert (sgns.keep_probability(torch.tensor([5, 1]), 0) == 1).all()


def test_training_is_repeatable(db):
    corpus, _, _ = build_corpus(read(db)[1], 20)
    config = TrainConfig(dim=8, epochs=1, batch_size=512, shared_negatives=64, device="cpu", subsample=0)
    assert np.array_equal(sgns.train(corpus, config), sgns.train(corpus, config))


def test_evaluation_tells_good_vectors_from_random_ones():
    rng = np.random.default_rng(0)
    group = np.arange(400) % 2
    lists = [rng.permutation(np.flatnonzero(group == u % 2))[:40] for u in range(200)]
    heldout = Corpus(np.arange(201) * 40, np.concatenate(lists), 400)
    counts = np.arange(400, 0, -1)
    good = np.stack([group, 1 - group], axis=1) + rng.normal(0, 0.1, (400, 2))
    good_result = evaluate(good, counts, heldout, k=50)
    random_result = evaluate(rng.normal(size=(400, 16)), counts, heldout, k=50)
    assert good_result["recall_at_k"] > good_result["recall_at_k_popularity"]
    assert good_result["auc"] > random_result["auc"] + 0.1
    assert abs(random_result["auc"] - 0.5) < 0.1


def test_config_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("train:\n  subsample: 1e-5\n")
    config = load_config(path, ["train.epochs=3", "data.max_follows=100"])
    assert (config.train.subsample, config.train.epochs, config.data.max_follows) == (1e-5, 3, 100)
    for bad in ("train.epoch=3", "epochs=3", "other.x=1", "data.users=some"):
        with pytest.raises(ValueError):
            load_config(path, [bad])


def test_shipped_config_is_valid():
    load_config("config/training.yaml")
