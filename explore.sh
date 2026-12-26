#!/usr/bin/env bash
# Opens the explorer page for the latest model. Options: ./explore.sh --help
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "This needs uv: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
exec uv run --extra api bluesky-socialvec explore "$@"
