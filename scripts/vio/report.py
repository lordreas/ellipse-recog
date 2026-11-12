"""Table of all result summaries (data/work/demos/euroc/results/*.summary.json) in markdown.

Columns per part: in-map found / n (strict), wrong, not-in-map answered / n, cross-session found / n, median pose
error of the found, median time (under load).

Usage: env -u PYTHONPATH uv run python scripts/vio/report.py [variant ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402


def main():
    names = sys.argv[1:] or sorted(p.name[:-len('.summary.json')] for p in (E.WORK / 'results').glob('*.summary.json'))
    print('| variant | part | in map: found (strict) / n | wrong | not in map: answered / n | cross: found / n, wrong | '
          'te / re median (found) | time ms | line |')
    print('|---|---|---|---|---|---|---|---|---|')
    for v in names:
        s = json.loads((E.WORK / 'results' / f'{v}.summary.json').read_text())
        for part in ('tune', 'report'):
            p = s[part]
            im, nm, cr = p['in_map'], p['not_in_map'], p['cross']
            wrong = im['wrong'] + nm['wrong']
            te = f"{im.get('te_median', float('nan')):.3f} / {im.get('re_median', float('nan')):.2f}"
            print(f"| {v} | {part} | {im['found']} ({im['found_strict']}) / {im['n']} | {wrong} | {nm['answered']} / "
                  f"{nm['n']} | {cr['found']} / {cr['n']}, {cr['wrong']} | {te} | {p['time_ms_median']:.0f} | "
                  f"{s['line']['accept_count']:.1f} + {s['line']['accept_slope']:.2f} n |")


if __name__ == '__main__':
    main()
