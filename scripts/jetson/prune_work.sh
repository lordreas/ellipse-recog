#!/usr/bin/env bash
# Runs ON the Jetson: delete every file of ~/ellipse-recog-bench/work that is not in the keep list (stdin, paths
# relative to work/), then empty folders. Used once after a wrong rsync call copied more than the copy list.
#   (cat copy_list.txt) | ssh jetson 'bash -s' < prune_work.sh   -- see docs/jetson_runtime.md
set -euo pipefail
W=~/ellipse-recog-bench/work
T=~/ellipse-recog-bench/tmp
mkdir -p $T
sort -u $T/keep.txt > $T/keep_s.txt
cd $W
echo "before: $(du -sh . | cut -f1)"
find . -type f -printf '%P\n' | sort > $T/have.txt
comm -23 $T/have.txt $T/keep_s.txt > $T/extra.txt
echo "extra files: $(wc -l < $T/extra.txt)"
cut -d/ -f1-2 $T/extra.txt | sort | uniq -c | sort -rn | head -15
if [ "${1:-}" = "--delete" ]; then
    while IFS= read -r f; do rm -f -- "$W/$f"; done < $T/extra.txt
    find $W -mindepth 1 -type d -empty -delete
    echo "after: $(du -sh . | cut -f1)"
fi
