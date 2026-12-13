#!/usr/bin/env bash
# Builds _site/ and updates the local orphan gh-pages branch for GitHub Pages deployment.
# To publish live on https://ianm199.github.io/tokenscope/:
#   git push -f origin gh-pages
# Then enable GitHub Pages -> Source: Deploy from a branch -> Branch: gh-pages / (root).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

node scripts/build_pages.mjs

TMP_WT="$(mktemp -d /tmp/tokenscope-ghpages-XXXXXX)"
trap 'git worktree remove -f "$TMP_WT" 2>/dev/null || rm -rf "$TMP_WT"' EXIT

if git show-ref --verify --quiet refs/heads/gh-pages; then
  git branch -D gh-pages >/dev/null
fi

git worktree add --orphan -b gh-pages "$TMP_WT" >/dev/null
cp -a _site/. "$TMP_WT/"
(
  cd "$TMP_WT"
  git add -A
  git commit --author="Ian McLaughlin <50029473+ianm199@users.noreply.github.com>" \
    -m "Deploy TokenScope GitHub Pages site (demo, auditor, formal paper)" >/dev/null
)
echo "Updated local orphan branch 'gh-pages' cleanly ($(git rev-parse --short gh-pages))."
