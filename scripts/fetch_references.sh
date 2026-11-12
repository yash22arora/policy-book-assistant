#!/usr/bin/env bash
# Fetch the public challenge repo at the pinned commit into vendor/ (gitignored).
# Pinned so every run uses identical corpus, questions and grader bytes.
set -euo pipefail
REPO_URL="https://github.com/Deployment-inc/Deployment.inc-Hiring-Problems.git"
PINNED_SHA="d87699bb97de6504b33f681eed66918a4d433ba0"
DEST="vendor/hiring-problems"

cd "$(dirname "$0")/.."
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet "$REPO_URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$PINNED_SHA"
echo "references at $(git -C "$DEST" rev-parse HEAD)"
