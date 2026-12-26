"""Writes the explorer as a website that needs no server: the model runs in the visitor's browser."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .socialvec import SocialVec

HERE = Path(__file__).parent
DATA_PATTERNS = ("accounts-*.bin", "vectors-*.bin")
MARK = "<!-- website -->"
NOTE = """<footer class="muted">
  <p>Based on which accounts a sample of Bluesky users follow. Following is not endorsing, and the sample is not all of
  Bluesky. Everything is computed in your browser; only &ldquo;Use who &hellip; follows&rdquo; asks Bluesky.
  The method is <a href="https://arxiv.org/abs/2111.03514">SocialVec</a>.</p>
</footer>"""


def pack(sv: SocialVec) -> tuple[bytes, bytes]:
    """The accounts as text, and the vectors as their length (float32) and direction (int8)."""
    columns = [sv.entities[c].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
               for c in ("did", "handle", "name", "sample_followers")]
    table = "\n".join("\t".join(row) for row in zip(*columns)).encode()
    largest = np.maximum(np.abs(sv.vectors).max(axis=1, keepdims=True), 1e-12)
    numbers = np.rint(sv.vectors / largest * 127).astype(np.int8)
    lengths = np.linalg.norm(sv.vectors, axis=1).astype("<f4")
    return table, lengths.tobytes() + numbers.tobytes()


def export(sv: SocialVec, folder: Path) -> int:
    """Write the website to ``folder`` and return its size in bytes."""
    folder.mkdir(parents=True, exist_ok=True)
    for pattern in DATA_PATTERNS:
        for old in folder.glob(pattern):
            old.unlink()
    files, size = [], 0
    for name, data in zip(("accounts", "vectors"), pack(sv)):
        packed = gzip.compress(data, 9, mtime=0)
        # The name changes with the content, so browsers can keep a file for good.
        file = f"{name}-{hashlib.sha256(packed).hexdigest()[:12]}.bin"
        (folder / file).write_bytes(packed)
        files.append(file)
        size += len(packed)
    config = {"info": {"model": sv.model_name, "accounts": len(sv), "dimensions": sv.dim},
              "files": files, "bytes": size}
    script = (HERE / "web_model.js").read_bytes()
    version = hashlib.sha256(script).hexdigest()[:12]
    page = (HERE / "explorer.html").read_text(encoding="utf-8")
    if page.count(MARK) != 1:
        raise RuntimeError(f"explorer.html needs exactly one {MARK}")
    setup = json.dumps(config).replace("<", "\\u003c")
    page = page.replace(MARK, f'{NOTE}\n<script src="web_model.js?v={version}"></script>\n'
                              f"<script>window.WEBSITE = {setup};</script>")
    (folder / "index.html").write_text(page, encoding="utf-8", newline="\n")
    (folder / "web_model.js").write_bytes(script)
    (folder / "vercel.json").write_text(json.dumps({"headers": [
        {"source": "/(.*)\\.bin", "headers": [
            {"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}]},
        {"source": "/(.*)", "headers": [{"key": "X-Content-Type-Options", "value": "nosniff"}]},
    ]}, indent=2), encoding="utf-8")
    return sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
