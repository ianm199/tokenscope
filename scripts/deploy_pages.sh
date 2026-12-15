#!/usr/bin/env bash
# Build the static site and prepare a fast-forward update for git push origin gh-pages.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -d webgpu/replay-model ]]; then
  python3 -m scripts.pack_browser "${TS_MODEL_DIR:-$HOME/.cache/tokenscope/12fd25f7}" --download
fi
node scripts/test_replay.mjs
node scripts/build_pages.mjs

source_commit=$(git rev-parse --short HEAD)
tmp=$(mktemp -d)
git worktree add "$tmp" gh-pages
trap 'git worktree remove --force "$tmp"' EXIT
(
  cd "$tmp"
  git merge --ff-only origin/gh-pages
  # Keep published WebGPU chunks when the optional WebGPU checkpoint is absent.
  if [[ ! -f "$ROOT/_site/demo/model/manifest.json" && -d demo/model ]]; then
    cp -a demo/model "$ROOT/_site/demo/"
  fi
  git rm -qr -- .
  cp -a "$ROOT/_site/." .
  git add -A
  if ! git diff --cached --quiet; then
    git commit -m "Publish TokenScope from $source_commit"
  fi
)
