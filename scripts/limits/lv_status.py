"""Status counts (ok / error / ...) of the per-query records of runs (brief "levels"): a query whose method raised (for
example out of GPU memory) is counted as unanswered in the tables, so the errors are listed here.

    env -u PYTHONPATH uv run python scripts/limits/lv_status.py lv-cross-all5bu lv-gs-val ...
"""
from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402


def main():
    for run in sys.argv[1:]:
        files = glob.glob(str(work_root() / 'runs' / run / 'results' / '*.jsonl')) + \
            glob.glob(str(work_root() / 'runs' / run / 'results' / '*' / '*.jsonl'))
        per = collections.defaultdict(collections.Counter)
        for f in files:
            for line in open(f):
                if line.strip():
                    per[Path(f).stem][json.loads(line)['status']] += 1
        for m, c in sorted(per.items()):
            print(run, m, dict(c))


if __name__ == '__main__':
    main()
