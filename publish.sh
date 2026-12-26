#!/usr/bin/env bash
# Publishes the explorer with the latest model as a public website on Vercel.
# Sign in once first: npx vercel login. Options: --model NAME
set -euo pipefail
cd "$(dirname "$0")"
npx --yes vercel@latest whoami >/dev/null 2>&1 || { echo "Sign in to Vercel first: npx vercel login" >&2; exit 1; }
uv run bluesky-socialvec export-web web "$@"
[ -f web/.vercel/project.json ] || npx --yes vercel@latest link --yes --project bluesky-socialvec --cwd web
npx --yes vercel@latest deploy --prod --yes --cwd web
