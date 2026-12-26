"""HTTP API and explorer page: ``python -m bluesky_socialvec.api`` (needs the ``api`` extra).

SOCIALVEC_MODEL (default latest), SOCIALVEC_HOST (default 127.0.0.1) and PORT (default 8000)
configure it. Under a WSGI server use ``bluesky_socialvec.api:create_app()``.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import BadRequest

from .exceptions import AccountNotFoundError, ModelNotFoundError, SocialVecError
from .socialvec import SocialVec
from .storage import LATEST

MAX_TOPN = 100
MAX_PICKED = 20
FOLLOWS = "follows:"  # marks a user to be represented by the accounts they follow


def _argument(name: str) -> str:
    value = request.args.get(name, "").strip()
    if not value:
        raise BadRequest(f"Missing query parameter {name!r}")
    return value


def _number(name: str, default: int) -> int:
    try:
        return int(request.args.get(name, default))
    except ValueError:
        raise BadRequest(f"{name!r} must be a whole number") from None


def _circle_order(vectors: np.ndarray, center: np.ndarray) -> list[int]:
    """Position of each vector on a circle around ``center``, with similar ones side by side."""
    if not len(vectors):
        return []
    around = vectors - np.outer(vectors @ center, center)
    _, _, axes = np.linalg.svd(around, full_matrices=False)
    flat = around @ axes[:2].T
    angle = np.arctan2(flat[:, -1], flat[:, 0])
    return np.argsort(np.argsort(angle, kind="stable")).tolist()


def _body(name: str, kind: type):
    value = (request.get_json(silent=True) or {})
    value = value.get(name) if isinstance(value, dict) else None
    if not isinstance(value, kind) or not value:
        raise BadRequest(f"The JSON body needs {name!r}")
    return value


def create_app(model: SocialVec | str | None = None) -> Flask:
    app = Flask(__name__)
    sv = model if isinstance(model, SocialVec) else SocialVec(
        model or os.environ.get("SOCIALVEC_MODEL", LATEST))

    @app.errorhandler(BadRequest)
    def bad_request(e):
        return jsonify(error=e.description), 400

    @app.errorhandler(SocialVecError)
    def library_error(e):
        return jsonify(error=str(e)), 404 if isinstance(e, AccountNotFoundError) else 400

    @app.get("/info")
    def info():
        return jsonify(model=sv.model_name, accounts=len(sv), dimensions=sv.dim,
                       metrics=sv.info["metrics"], classifiers=sv.classifier.classifier_names)

    # --- the explorer page ------------------------------------------------------------------

    def records(table) -> list[dict]:
        """Rows as JSON values, with the shortest name that identifies each account."""
        rows = json.loads(table.to_json(orient="records"))
        for row in rows:
            handle = row["handle"]
            row["key"] = handle if handle in sv and sv.get_userid(handle) == row["did"] else row["did"]
        return rows

    follows_vector = lru_cache(maxsize=256)(sv.get_user_embedding)

    @app.get("/")
    def explorer():
        return send_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "explorer.html"))

    @app.get("/search")
    def search():
        text = request.args.get("text", "").strip().lstrip("@")
        topn = max(1, min(MAX_TOPN, _number("topn", 10)))
        rows = records(sv.search(text, topn))
        if text in sv:  # an exact handle goes first, however few follow it
            did = sv.get_userid(text)
            exact = records(sv.entities[sv.entities["did"] == did])
            rows = (exact + [r for r in rows if r["did"] != did])[:topn]
        return jsonify(rows)

    @app.get("/explore")
    def explore():
        """Neighbours of one or more accounts together, and how similar those are to each other."""
        names = [n.strip() for n in request.args.getlist("account") if n.strip()]
        if not 1 <= len(names) <= MAX_PICKED:
            raise BadRequest(f"Choose between 1 and {MAX_PICKED} accounts")
        picked, entities = [], []
        for name in names:
            if name.startswith(FOLLOWS):
                user = name[len(FOLLOWS):]
                vector, count = follows_vector(user)
                if not count:
                    raise BadRequest(f"{user} follows no account that is in the model")
                picked.append({"key": name, "handle": user, "name": user, "based_on": count})
                entities.append(vector)
            else:
                did = sv.get_userid(name)
                picked += records(sv.entities[sv.entities["did"] == did])
                entities.append(did)
        table = sv.get_similar(entities, max(1, min(MAX_TOPN, _number("topn", 10))),
                               max(0, _number("min_followers", 0)))
        unit = np.array([(v := e if isinstance(e, np.ndarray) else sv[e]) / max(np.linalg.norm(v), 1e-12)
                         for e in entities])
        center = unit.mean(axis=0)
        center /= max(np.linalg.norm(center), 1e-12)
        near = np.array([sv[d] / max(np.linalg.norm(sv[d]), 1e-12) for d in table["did"]])
        similar = records(table)
        for row, position in zip(similar, _circle_order(near, center)):
            row["position"] = position
        return jsonify(picked=picked, similar=similar, matrix=(unit @ unit.T).tolist())

    # --- the library over HTTP --------------------------------------------------------------

    @app.get("/get_userid")
    def get_userid():
        return jsonify(userid=sv.get_userid(_argument("handle")))

    @app.get("/get_handle")
    def get_handle():
        return jsonify(handle=sv.get_handle(_argument("userid")))

    @app.get("/get_similar")
    def get_similar():
        table = sv.get_similar(_argument("input"), max(1, min(MAX_TOPN, _number("topn", 10))))
        return app.response_class(table.to_json(orient="records"), mimetype="application/json")

    @app.get("/get_embeddings")
    def get_embeddings():
        return jsonify(embeddings=sv[_argument("entity")].tolist())

    @app.get("/get_similarity")
    def get_similarity():
        return jsonify(similarity=sv.get_similarity(_argument("entity1"), _argument("entity2")))

    @app.post("/get_average_embeddings")
    def get_average_embeddings():
        vector, count = sv.get_average_embeddings(_body("entity_list", list))
        return jsonify(embeddings=vector.tolist(), count=count)

    @app.post("/predict")
    def predict():
        label, confidence = sv.classifier.predict(_body("classifier_name", str), sv[_body("entity", str)])
        return jsonify(prediction=label, confidence=confidence)

    return app


if __name__ == "__main__":
    try:
        application = create_app()
    except ModelNotFoundError as e:
        raise SystemExit(str(e))
    application.run(host=os.environ.get("SOCIALVEC_HOST", "127.0.0.1"),
                    port=int(os.environ.get("PORT", 8000)))
