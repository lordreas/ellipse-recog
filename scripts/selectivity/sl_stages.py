"""Stage times of the timing runs (tag _ex, exclusive lock): medians over the queries of the whole call, the query codes,
the lookup, the candidate test and the rest (whole call minus the three), in ms.

  sl_stages.py [--tag _ex]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='_ex')
a = ap.parse_args()
print('| query set | step | variant | queries | whole call median (p90) | query codes | lookup | test | rest | candidates | kept |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for qs in ('n0526', 'k13'):
    for st in ('100', 'own'):
        for f in sorted((C.OUT / 'sl_runs' / qs / st).glob(f'*{a.tag}.jsonl')):
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            w = np.array([r['wall_s'] for r in rows]) * 1e3
            t = {k: np.array([r['timing'].get(k, 0.0) for r in rows]) * 1e3 for k in ('attr_codes_s', 'lookup_s', 'attr_s')}
            rest = w - t['attr_codes_s'] - t['lookup_s'] - t['attr_s']
            md = lambda v: float(np.median(v))  # noqa: E731
            cand = md([r['counts'].get('candidates', 0) for r in rows])
            kept = md([r['counts'].get('candidates_kept', -1) for r in rows])
            print(f"| {qs} | {st} | {f.stem[:-len(a.tag)]} | {len(rows)} | {md(w):.1f} ({np.percentile(w, 90):.1f}) | "
                  f"{md(t['attr_codes_s']):.1f} | {md(t['lookup_s']):.1f} | {md(t['attr_s']):.1f} | {md(rest):.1f} | "
                  f"{cand:,.0f} | {'-' if kept < 0 else f'{kept:,.0f}'} |")
