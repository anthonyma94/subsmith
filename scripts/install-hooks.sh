#!/usr/bin/env bash
# Point this clone at the versioned hooks. Run once per clone.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
chmod +x .githooks/commit-msg 2>/dev/null || true
git config core.hooksPath .githooks

echo "hooks installed: core.hooksPath -> .githooks"
echo "try: git commit --allow-empty -m 'bad message'   (should be rejected)"
