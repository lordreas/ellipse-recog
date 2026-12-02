#!/usr/bin/env bash
# Download third-party code as a tarball of one commit (no git clone; no login) into
#   <main>/data/work/demos/spires_baselines/third_party/<name>/  and record the commit in commits.txt.
#   scripts/spires_baselines/fetch_code.sh <owner/repo> [ref]
set -euo pipefail
main="${MAIN_CHECKOUT:-/home/leonard/git/ellipse-recog}"
tp="$main/data/work/demos/spires_baselines/third_party"
repo="$1"; ref="${2:-HEAD}"
name="${repo#*/}"
sha=$(curl -sf "https://api.github.com/repos/$repo/commits/$ref" | python3 -I -c "import json,sys; print(json.load(sys.stdin)['sha'])")
info=$(curl -sf "https://api.github.com/repos/$repo" | python3 -I -c "import json,sys; d=json.load(sys.stdin); print((d.get('license') or {}).get('spdx_id'), d['default_branch'])")
mkdir -p "$tp/$name"
if [ -z "$(ls -A "$tp/$name")" ]; then
  curl -sfL "https://codeload.github.com/$repo/tar.gz/$sha" | tar -xz -C "$tp/$name" --strip-components=1
fi
echo "$repo $sha licence/branch: $info" | tee -a "$tp/commits.txt"
