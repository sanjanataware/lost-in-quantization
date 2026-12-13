#!/usr/bin/env bash
# Download the Revision 2 raw outputs from the GitHub Release and check them. Not needed for `make revision2`,
# which runs from committed uid-level scores. Needed to rerun the Task 5 analysis or to re-score Revision 2 from text.
#   responses_revision2/<task>/...            raw generations (Tasks 3, 4, 7, 8, 10) and Task 5 judge outputs
#   data/revision2/task5/                     Task 5 unblinding key, salt, judge inputs, annotation packet
#   data/revision2/task8_confirmatory.jsonl   Task 8 stage-3 input set (also read by the Task 5 analysis)
# Set ASSET_FILE=<path> to use an archive you already have instead of downloading it.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${REPO:-sanjanataware/lost-in-quantization}
TAG=${TAG:-v1.2}
ASSET=revision2-responses.tar.gz
URL="https://github.com/$REPO/releases/download/$TAG/$ASSET"

if [ -n "${ASSET_FILE:-}" ]; then
  cp "$ASSET_FILE" "$ASSET" && cp "$ASSET_FILE.sha256" "$ASSET.sha256"
elif command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  gh release download "$TAG" --repo "$REPO" --pattern "$ASSET" --pattern "$ASSET.sha256" --clobber
else
  curl -fL -o "$ASSET" "$URL" && curl -fL -o "$ASSET.sha256" "$URL.sha256"
fi
shasum -a 256 -c "$ASSET.sha256"
tar -xzf "$ASSET"
rm "$ASSET" "$ASSET.sha256"

# the committed sha256 manifests pin the raw files the Task 5 and Task 8 stage-3 results were computed from
(cd responses_revision2/task5 && shasum -a 256 -c --quiet ../../results/revision2/task5_raw_sha256.txt) \
  && echo "Task 5 judge outputs match results/revision2/task5_raw_sha256.txt"
(cd responses_revision2/task8_stage3 && shasum -a 256 -c --quiet ../../results/revision2/task8_stage3_raw_sha256.txt) \
  && echo "Task 8 stage-3 responses match results/revision2/task8_stage3_raw_sha256.txt"
find responses_revision2 -name '*.jsonl' | wc -l | xargs echo "Revision 2 response files:"
