#!/usr/bin/env bash
# Fetch IRCoT at the pinned commit into ./upstream (run from baselines/ircot). Never edit upstream/.
set -euo pipefail
cd "$(dirname "$0")"
REPO=https://github.com/StonyBrookNLP/ircot.git
COMMIT=3c1820f698eea5eeddb4fba3c56b64c961e063e4
if [ -d upstream/.git ]; then
  echo "upstream/ exists"; git -C upstream fetch --quiet origin
else
  git clone --quiet "$REPO" upstream
fi
git -C upstream checkout --quiet "$COMMIT"
test "$(git -C upstream rev-parse HEAD)" = "$COMMIT" || { echo "commit mismatch"; exit 1; }
test -z "$(git -C upstream status --porcelain)" || { echo "upstream/ has local changes"; exit 1; }
echo "upstream at $COMMIT"
