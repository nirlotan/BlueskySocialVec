import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from bluesky_socialvec import SocialVec, bluesky
from bluesky_socialvec.exceptions import SocialVecError
from bluesky_socialvec.training import metadata
from bluesky_socialvec.training.pipeline import main


@pytest.fixture
def settings(tmp_path, db):
    path = tmp_path / "training.yaml"
    path.write_text(json.dumps({
        "data": {"db": str(db), "readers": 1},
        "corpus": {"min_followers": 20, "holdout": 0.1},
        "train": {"dim": 16, "epochs": 30, "batch_size": 256, "shared_negatives": 32, "negatives": 5,
                  "lr": 0.02, "subsample": 1e-2, "device": "cpu"},
        "metadata": {"fetch": False},
        "output": {"models": str(tmp_path / "models"), "work": str(tmp_path / "work"), "min_auc": 0.0},
    }))
    return path


def train(settings, *args):
    return CliRunner().invoke(main, ["--config", str(settings), *args], catch_exceptions=False)


def test_a_run_finds_the_communities(settings, tmp_path):
    result = train(settings, "--name", "one")
    assert result.exit_code == 0, result.output
    sv = SocialVec(tmp_path / "models" / "one")
    assert len(sv) == 61
    assert (tmp_path / "models" / "latest.txt").read_text() == "one"

    vectors = sv.vectors / np.linalg.norm(sv.vectors, axis=1, keepdims=True)
    number = sv.entities["did"].str.removeprefix("did:plc:").astype(int).to_numpy()
    first, second = vectors[number <= 1030], vectors[(number > 1030) & (number <= 1060)]
    assert (first @ first.T).mean() > (first @ second.T).mean() + 0.5
    neighbours = sv.get_similar("user1001", topn=10)["did"].str.removeprefix("did:plc:").astype(int)
    assert (neighbours <= 1030).sum() >= 9
    # No trace of the sampled users.
    assert not set(sv.entities["did"]) & {f"did:plc:{i}" for i in range(1, 601)}


def test_reuse_data_and_existing_names(settings, tmp_path, db):
    assert train(settings, "--name", "one", "--set", "train.epochs=1").exit_code == 0
    again = train(settings, "--name", "one")
    assert again.exit_code == 1 and "already exists" in again.output
    second = train(settings, "--name", "two", "--reuse-data", "one", "--set", "train.epochs=1",
                   "--set", "data.db=missing.db")
    assert second.exit_code == 0, second.output
    missing = train(settings, "--name", "three", "--reuse-data", "nope")
    assert missing.exit_code == 1 and "No prepared data" in missing.output


def test_a_poor_model_does_not_become_latest(settings, tmp_path):
    result = train(settings, "--name", "bad", "--set", "output.min_auc=1.1", "--set", "train.epochs=1")
    assert result.exit_code == 0
    assert (tmp_path / "models" / "bad" / "model.json").exists()
    assert not (tmp_path / "models" / "latest.txt").exists()


def test_profiles_are_cached_and_merged(tmp_path, monkeypatch):
    calls = []

    def get_profiles(actors):
        calls.append(list(actors))
        return [{"did": a, "handle": f"new-{a}", "displayName": "N", "followersCount": 7}
                for a in actors if a != "gone"]

    monkeypatch.setattr(bluesky, "get_profiles", get_profiles)
    cache = tmp_path / "work" / "profiles.parquet"
    dids = [f"d{i}" for i in range(59)] + ["gone"]
    profiles = metadata.fetch_metadata(dids, cache)
    assert sorted(len(c) for c in calls) == [10, 25, 25] and len(profiles) == 60
    metadata.fetch_metadata(dids + ["extra"], cache)
    assert calls[3:] == [["extra"]]

    entities = pd.DataFrame({"did": ["gone", "d1"], "handle": ["old-gone", "old-d1"], "sample_followers": [9, 8]})
    merged = metadata.merge_metadata(entities, profiles)
    assert merged["handle"].tolist() == ["old-gone", "new-d1"]
    assert merged["did"].tolist() == ["gone", "d1"]
    assert merged["followers"].tolist() == [pd.NA, 7]


def test_a_failed_lookup_does_not_lose_the_model(settings, tmp_path, monkeypatch):
    def offline(actors):
        raise SocialVecError("offline")

    monkeypatch.setattr(bluesky, "get_profiles", offline)
    result = train(settings, "--name", "one", "--set", "metadata.fetch=true", "--set", "train.epochs=1")
    assert result.exit_code == 0, result.output
    assert SocialVec(tmp_path / "models" / "one").get_handle("did:plc:1001") == "user1001.bsky.social"
