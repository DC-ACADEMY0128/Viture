#!/usr/bin/env bash
# Push the V1.0 line (this checkout) to a brand-new empty GitHub repo as main.
#
# Prerequisites (do these in the GitHub UI — this agent cannot create repos):
#   1. https://github.com/new
#   2. Owner: DC-ACADEMY0128
#   3. Name:  Viture-V1   (or pass your own URL below)
#   4. Visibility: Private (recommended)
#   5. Do NOT add README / .gitignore / license (empty repo)
#
# Usage:
#   ./scripts/push-v1-to-new-repo.sh
#   ./scripts/push-v1-to-new-repo.sh https://github.com/DC-ACADEMY0128/MyOtherName.git

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

NEW_REMOTE_URL="${1:-https://github.com/DC-ACADEMY0128/Viture-V1.git}"

echo "Source tip: $(git rev-parse --short HEAD) ($(git log -1 --pretty=%s))"
echo "Target:     $NEW_REMOTE_URL"
echo

if ! git remote get-url new-v1 >/dev/null 2>&1; then
  git remote add new-v1 "$NEW_REMOTE_URL"
else
  git remote set-url new-v1 "$NEW_REMOTE_URL"
fi

# Push current HEAD as main on the new repo (preserves full V1 history).
git push -u new-v1 HEAD:main

echo
echo "Done. Clone with:"
echo "  git clone $NEW_REMOTE_URL"
echo "  cd \$(basename \"$NEW_REMOTE_URL\" .git)"
echo "  git submodule update --init --recursive"
