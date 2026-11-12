#!/usr/bin/env bash
# Download the labelled 3D clouds of the WildScenes collection (CSIRO, doi 10.25919/aetq-q420) from a list of
# signed links (the "list of file download links" of the data portal). Only WildScenes3d: Clouds (.bin),
# Labels (.label) and the per-sequence pose file; no images, no histograms, no full clouds.
# Usage: scripts/forest/fetch_wildscenes.sh <link list> [sequence pattern, default 'V-0[123]|K-0[13]']
# Files go to data/datasets/wildscenes/<path below WildScenes/>; existing files are skipped; 6 at a time.
LIST="$1"; SEQ="${2:-V-0[123]|K-0[13]}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; OUT="$REPO/data/datasets/wildscenes"
grep '^https://s3.data.csiro.au/' "$LIST" \
  | grep -E "/WildScenes3d/($SEQ)/(Clouds/[^/]*\.bin|Labels/[^/]*\.label|[^/]*\.csv)(\?|$)" \
  | while read -r url; do
      rel="${url%%\?*}"; rel="${rel#*/data/WildScenes/}"
      [ -s "$OUT/$rel" ] || printf '%s\n%s\n' "$url" "$OUT/$rel"
    done \
  | xargs -r -d '\n' -n 2 -P 6 sh -c 'curl -s -f --retry 3 --create-dirs -o "$1" "$0" || echo "FAILED $1"'
echo "done $(date '+%F %T'): $(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1)"
