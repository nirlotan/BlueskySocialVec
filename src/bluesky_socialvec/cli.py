"""Command line: ``bluesky-socialvec``."""
from __future__ import annotations

import csv
import socket
import sys
import webbrowser
from pathlib import Path

import click

from . import __version__
from .exceptions import SocialVecError
from .socialvec import SocialVec
from .storage import LATEST, list_models
from .web import export


class Group(click.Group):
    """Shows our own errors as a message instead of a traceback."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except SocialVecError as e:
            raise click.ClickException(str(e)) from e


min_followers_option = click.option("--min-followers", default=0,
                                    help="Hide accounts with fewer followers in the sample.")
model_option = click.option("--model", default=LATEST, show_default=True, help="Model name or folder.")
topn_option = click.option("--topn", "-n", default=10, show_default=True, type=click.IntRange(1, 1000))


def _show(table, columns) -> None:
    table = table[columns].copy()
    table["name"] = table["name"].str.replace(r"\s+", " ", regex=True).str.slice(0, 40)
    click.echo(table.to_string(index=False))


@click.group(cls=Group, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="bluesky-socialvec")
def main() -> None:
    """Social embeddings of popular Bluesky accounts."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # names with emoji on old Windows consoles


@main.command()
@click.argument("accounts", nargs=-1, required=True)
@topn_option
@min_followers_option
@model_option
def similar(accounts, topn, min_followers, model) -> None:
    """Accounts most similar to ACCOUNTS (several are averaged)."""
    result = SocialVec(model).get_similar(list(accounts), topn, min_followers)
    _show(result, ["similarity", "handle", "name", "sample_followers"])


@main.command()
@click.argument("account1")
@click.argument("account2")
@model_option
def similarity(account1, account2, model) -> None:
    """Cosine similarity of two accounts."""
    click.echo(f"{SocialVec(model).get_similarity(account1, account2):.4f}")


@main.command()
@click.argument("text")
@topn_option
@model_option
def search(text, topn, model) -> None:
    """Find entities by handle or name."""
    _show(SocialVec(model).search(text, topn), ["handle", "name", "sample_followers"])


@main.command()
@click.argument("handle")
@topn_option
@min_followers_option
@model_option
def user(handle, topn, min_followers, model) -> None:
    """Accounts closest to any Bluesky user, from who they follow (looked up online)."""
    sv = SocialVec(model)
    vector, count = sv.get_user_embedding(handle)
    if not count:
        raise click.ClickException(f"{handle} follows no account that is in the model")
    click.echo(f"Based on {count} followed accounts")
    _show(sv.get_similar(vector, topn, min_followers), ["similarity", "handle", "name", "sample_followers"])


def _in_use(port: int) -> bool:
    # Windows lets two programs listen on one port, so binding wouldn't tell.
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


@main.command()
@click.option("--port", default=8000, show_default=True, help="The next free one is used if it is taken.")
@click.option("--browser/--no-browser", default=True, help="Open the page.")
@model_option
def explore(port, browser, model) -> None:
    """Explore accounts and their similarities in the browser."""
    try:
        from werkzeug.serving import make_server

        from .api import create_app
    except ImportError as e:
        raise click.ClickException("The explorer needs Flask: uv run --extra api bluesky-socialvec explore") from e
    app = create_app(model)
    while _in_use(port):
        port += 1
    server = make_server("127.0.0.1", port, app, threaded=True)
    url = f"http://127.0.0.1:{port}/"
    click.echo(f"SocialVec explorer: {url}\nPress Ctrl+C to stop.")
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


@main.command("export-web")
@click.argument("folder", type=click.Path(file_okay=False, path_type=Path))
@model_option
def export_web(folder, model) -> None:
    """Write the explorer to FOLDER as a website that needs no server."""
    size = export(SocialVec(model), folder)
    click.echo(f"Wrote {folder} ({size / 1e6:.0f} MB)")


@main.command("train-classifier")
@click.argument("name")
@click.argument("labels", type=click.Path(exists=True, dir_okay=False))
@click.option("--entities", is_flag=True,
              help="The labelled accounts are entities: use their own embeddings, not their follows.")
@model_option
def train_classifier(name, labels, entities, model) -> None:
    """Train trait classifier NAME from LABELS, a CSV with the columns account and label."""
    sv = SocialVec(model)
    with open(labels, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"account", "label"} <= set(rows[0]):
        raise click.ClickException("The CSV needs a header with the columns account and label")
    vectors, kept = [], []
    for row in rows:
        try:
            vector, count = (sv[row["account"]], 1) if entities else sv.get_user_embedding(row["account"])
        except SocialVecError as e:
            click.echo(f"Skipped {row['account']}: {e}", err=True)
            continue
        if count:
            vectors.append(vector)
            kept.append(row["label"])
    result = sv.classifier.train(name, vectors, kept)
    click.echo(f"Trained {name} on {result['examples']} accounts, "
               f"cross-validated AUC {result['cross_validated_auc']:.3f}")


@main.command()
@click.argument("classifier")
@click.argument("account")
@click.option("--user", "as_user", is_flag=True, help="Classify by who ACCOUNT follows (online).")
@model_option
def predict(classifier, account, as_user, model) -> None:
    """Predict a trait of ACCOUNT with a trained CLASSIFIER."""
    sv = SocialVec(model)
    vector = sv.get_user_embedding(account)[0] if as_user else sv[account]
    label, confidence = sv.classifier.predict(classifier, vector)
    click.echo(f"{label}\t(confidence {confidence:.3f})")


@main.command()
@model_option
def info(model) -> None:
    """Show a model's data, quality and location, and which models exist."""
    sv = SocialVec(model)
    click.echo(f"{sv!r}\n{sv.path.resolve()}")
    for section in ("data", "metrics"):
        for key, value in sv.info[section].items():
            click.echo(f"  {key}: {value}")
    click.echo("Models: " + ", ".join(p.name for p in list_models()))


if __name__ == "__main__":
    main()
