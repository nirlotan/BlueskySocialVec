#!/usr/bin/env bash
# Builds new embeddings from the current contents of follows.db.
# Settings: config/training.yaml. Options: ./run.sh --help
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "This needs uv: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
exec uv run --extra train bluesky-socialvec-train "$@"
