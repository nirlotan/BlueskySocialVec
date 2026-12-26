"""The whole training run, start to finish: ``run.bat`` / ``run.sh`` call this."""
from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import click
import numpy as np
import pandas as pd

from .. import storage
from ..exceptions import SocialVecError
from . import extract, sgns
from .config import Config, load_config
from .corpus import Corpus, build_corpus, split_users
from .evaluate import evaluate
from .metadata import fetch_metadata, merge_metadata

log = logging.getLogger(__name__)
DEFAULT_CONFIG = Path("config/training.yaml")


def prepare(config: Config, work: Path) -> tuple[Corpus, pd.DataFrame, dict]:
    """Database -> corpus of entity lists. The result is saved in ``work``."""
    db = config.data.db
    log.info("Reading %s", db)
    extract.warm_cache(db)
    with closing(extract.connect(db)) as conn:
        user_ids = extract.select_users(conn, config.data.users, config.data.max_follows)
        follows = extract.read_follows(db, user_ids, config.data.readers)
        log.info("%s users, %s follows", f"{follows.n_users:,}", f"{len(follows.dst):,}")
        corpus, entity_ids, counts = build_corpus(
            follows, config.corpus.min_followers, config.train.seed)
        accounts = extract.read_accounts(conn, entity_ids)
    entities = pd.DataFrame(accounts, columns=["did", "handle"])
    entities["sample_followers"] = counts
    stats = {
        "users_collected": follows.n_users,
        "follows": len(follows.dst),
        "users_used": corpus.n_users,
        "entities": corpus.n_entities,
        "entity_follows": len(corpus.items),
        "median_entities_per_user": float(np.median(np.diff(corpus.offsets))),
    }
    work.mkdir(parents=True, exist_ok=True)
    corpus.save(work / "corpus.npz")
    entities.to_parquet(work / "entities.parquet", index=False)
    # Written last: its presence means the other two are complete.
    (work / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return corpus, entities, stats


def load_prepared(work: Path) -> tuple[Corpus, pd.DataFrame, dict]:
    stats = work / "stats.json"
    if not stats.exists():
        raise SocialVecError(f"No prepared data in {work}; run without --reuse-data first")
    return (Corpus.load(work / "corpus.npz"), pd.read_parquet(work / "entities.parquet"),
            json.loads(stats.read_text(encoding="utf-8")))


def _profiles(config: Config, dids: list[str]) -> pd.DataFrame | None:
    """Metadata is nice to have: without it the model still works, with the collector's handles."""
    cache = Path(config.output.work) / "profiles.parquet"
    try:
        return fetch_metadata(dids, cache, workers=config.metadata.workers,
                              max_age_days=config.metadata.max_age_days)
    except SocialVecError as e:
        log.warning("Profile lookup stopped: %s. Using what was fetched so far; "
                    "`--reuse-data` continues it.", e)
        return pd.read_parquet(cache) if cache.exists() else None


def run(config: Config, name: str, reuse_data: str | None = None) -> Path:
    """Train the model called ``name`` and return its folder."""
    started = time.time()
    models = Path(config.output.models)
    target = models / name
    if target.exists():
        raise SocialVecError(f"{target} already exists; choose another --name")

    if reuse_data:
        corpus, entities, stats = load_prepared(Path(config.output.work) / reuse_data)
    else:
        corpus, entities, stats = prepare(config, Path(config.output.work) / name)
    log.info("%s entities, %s users with a median of %.0f entities each",
             f"{corpus.n_entities:,}", f"{corpus.n_users:,}", stats["median_entities_per_user"])

    # Profiles come over the network while the GPU trains.
    with ThreadPoolExecutor(1) as background:
        profiles = (background.submit(_profiles, config, entities["did"].tolist())
                    if config.metadata.fetch else None)
        training, heldout = split_users(corpus, config.corpus.holdout)
        log.info("Training on %s", sgns.pick_device(config.train.device))
        history = []

        def report(epoch: int, loss: float, seconds: float) -> None:
            history.append(loss)
            log.info("Epoch %d/%d  loss %.4f  %.1fs", epoch, config.train.epochs, loss, seconds)

        vectors = sgns.train(training, config.train, report)
        metrics = evaluate(vectors, entities["sample_followers"].to_numpy(), heldout)
        log.info("Held-out users: %s", json.dumps(metrics))
        if profiles is not None and not profiles.done():
            log.info("Waiting for the profile lookup to finish")
        table = merge_metadata(entities, profiles.result() if profiles else None)

    info = {
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": stats,
        "metrics": metrics,
        "loss": history,
        "config": config.to_dict(),
        "seconds": round(time.time() - started),
    }
    storage.save_model(target, vectors, table, info)
    auc = metrics.get("auc")
    if auc is not None and auc >= config.output.min_auc:
        storage.set_latest(models, name)
        log.info("Saved %s; it is now the latest model", target)
    else:
        log.warning("Saved %s, but NOT made the latest model: held-out AUC %s is below %s",
                    target, auc, config.output.min_auc)
    return target


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--config", "config_file", default=DEFAULT_CONFIG, show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--name", help="Name of the model (default: the date and time).")
@click.option("--set", "overrides", multiple=True, metavar="SECTION.KEY=VALUE",
              help="Change a setting for this run, e.g. --set train.epochs=5. Repeatable.")
@click.option("--reuse-data", metavar="NAME",
              help="Don't read the database again; use the data prepared for run NAME.")
@click.option("--clean", is_flag=True, help="Delete this run's prepared data afterwards.")
def main(config_file: Path, name: str | None, overrides: tuple[str, ...],
         reuse_data: str | None, clean: bool) -> None:
    """Build Bluesky social embeddings from a skyblue-collect database."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)
    name = name or datetime.now().strftime("%Y-%m-%d-%H%M")
    try:
        config = load_config(config_file, overrides)
        storage.check_name(name)
        target = run(config, name, reuse_data)
    except (SocialVecError, ValueError, FileNotFoundError) as e:
        raise click.ClickException(str(e)) from e
    if clean and not reuse_data:
        shutil.rmtree(Path(config.output.work) / name)
    click.echo(f"Done: {target}")


if __name__ == "__main__":
    main()
