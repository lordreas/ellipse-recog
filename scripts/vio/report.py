"""Table of result summaries (data/work/demos/euroc/results/*.summary.json) in markdown, one row per variant.

Per room: in-map found (strict 0.1 m / 2 deg) / n and wrong; tune = V1 queries, report = V2 and Machine Hall
queries (shown separately). Cross-session (V1 <-> V2) found / n and wrong, per part. Not in map: answered / n.

Usage: env -u PYTHONPATH uv run python scripts/vio/report.py [variant ...]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402


def cell(c: dict) -> str:
    return f"{c['found']} ({c['found_strict']}) / {c['n']}, {c['wrong']} w"


def main():
    names = sys.argv[1:] or sorted(p.name[:-len('.summary.json')] for p in (E.WORK / 'results').glob('*.summary.json'))
    print('| variant | T | V1 tune: found (strict) / n, wrong | V2 report | MH report | cross tune | cross report | '
          'not in map tune / report answered | decision |')
    print('|---|---|---|---|---|---|---|---|---|')
    for v in names:
        s = json.loads((E.WORK / 'results' / f'{v}.summary.json').read_text())
        br = s.get('report_by_room', {})
        t, r = s['tune'], s['report']
        ln = s['line']
        dec = ('engine (llr)' if ln['accept_count'] is None or (isinstance(ln['accept_count'], float)
                                                                and math.isnan(ln['accept_count']))
               else f"{ln['accept_count']:.1f} + {ln['accept_slope']:.2f} n"
               + (f", ratio {ln['min_ratio']:.1f}" if ln.get('min_ratio') else ''))
        v2 = cell(br['V2']['in_map']) if 'V2' in br else '-'
        mh = cell(br['MH']['in_map']) if 'MH' in br else '-'
        crt, crr = t['cross'], r['cross']
        print(f"| {v} | {s['T']:g} | {cell(t['in_map'])} | {v2} | {mh} | {crt['found']} / {crt['n']}, {crt['wrong']} w | "
              f"{crr['found']} / {crr['n']}, {crr['wrong']} w | {t['not_in_map']['answered']} / {t['not_in_map']['n']}, "
              f"{r['not_in_map']['answered']} / {r['not_in_map']['n']} | {dec} |")


if __name__ == '__main__':
    main()
