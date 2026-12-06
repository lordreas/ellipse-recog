"""Time per stage and kept candidates of the size bench runs (medians over the queries).

  sl_times.py [--tag _k]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='')
a = ap.parse_args()
root = C.OUT / 'sl_runs' / 'k13'
keys = ('attr_codes_s', 'pool_s', 'desc_s', 'lookup_s', 'attr_s', 'fit_vote_s', 'vote_s', 'pool_pairs_s', 'regroup_s',
        'group_s', 'lmrule_s')
print('| step | variant | ms whole call | ' + ' | '.join(k[:-2] for k in keys) + ' | candidates | kept |')
print('|---|---|---|' + '---|' * len(keys) + '---|---|')
for st in ('own', '10', '30', '100'):
    for f in sorted((root / st).glob(f'*{a.tag}.jsonl')):
        if a.tag == '' and f.stem.endswith('_k'):
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        med = lambda v: float(np.median(v)) if len(v) else float('nan')  # noqa: E731
        t = [med([r['timing'].get(k, 0.0) for r in rows]) * 1e3 for k in keys]
        cand = med([r['counts'].get('candidates', 0) for r in rows])
        kept = med([r['counts'].get('candidates_kept', -1) for r in rows])
        print(f"| {st} | {f.stem} | {med([r['wall_s'] for r in rows]) * 1e3:.1f} | " + ' | '.join(f'{v:.1f}' for v in t)
              + f' | {cand:,.0f} | {kept:,.0f} |')
