"""First answer of every method without its threshold (docs/baseline_imlpr.md, last section), from the stored test rows
through the loader of the stored tables (scripts/unilgl/eval_unilgl.py frame). Positives = the papers' rule (a map scan
within 5 m; 3 m for the MulRan loop closure). place = positives whose first answer is within that distance; pose =
within 2 m and 5 deg; place_thr = the same count at the method's threshold (the stored table); has = positives with
an answer. Last block: all queries without a threshold, found / wrong beyond 15 m.

  first_answer_table.py out.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
R = Path(__file__).resolve().parents[2]
for p in ('scripts/unilgl', 'scripts/lidar_benchmarks', 'scripts/kitti_baselines'):
    sys.path.insert(0, str(R / p))
import eval_unilgl as E
M = ('ours_ufa', 'ours_uf', 'bevplace', 'unilgl', 'imlpr', 'egonn', 'sc', 'std', 'btc')
out = {}
for b in E.SETS:
    for m in M:
        try:
            d = E.frame(b, m)
        except Exception as e:
            print(b, m, 'ERR', type(e).__name__, str(e)[:120]); continue
        if d is None or not d['own'].any():
            print(b, m, 'no rows'); continue
        own = d['own'].to_numpy(bool); pos = d['pos'].to_numpy(bool) & own
        te, re, Rr = d['te'].to_numpy(float), d['re'].to_numpy(float), d['R'].to_numpy(float)
        acc = d['acc'].to_numpy(bool); has = np.isfinite(te)
        with np.errstate(invalid='ignore'):
            out[f'{b}/{m}'] = dict(pos=int(pos.sum()), has=int((pos & has).sum()), place=int((pos & has & (te <= Rr)).sum()),
                                   pose=int((pos & has & (te <= 2.0) & (re <= 5.0)).sum()),
                                   place_thr=int((acc & pos & (te <= Rr)).sum()),
                                   all_found=int((own & has & (te <= 2.0) & (re <= 5.0)).sum()), all_wrong=int((own & has & (te > 15.0)).sum()),
                                   queries=int(own.sum()))
for key in ('place', 'pose', 'place_thr', 'has'):
    print(f'--- {key} (count; % of positives)')
    print('positives   ' + ' '.join(f"{out.get(f'{b}/bevplace', {}).get('pos', 0):>14d}" for b in E.SETS))
    for m in M:
        print(f'{m:11s} ' + ' '.join((f"{out[k][key]:6d} {100*out[k][key]/out[k]['pos']:5.1f}%".rjust(14) if (k := f'{b}/{m}') in out else '-'.rjust(14)) for b in E.SETS))
print('--- all queries without a threshold: found / wrong beyond 15 m / queries')
for m in M:
    print(f'{m:11s} ' + ' '.join((f"{out[k]['all_found']}/{out[k]['all_wrong']}".rjust(14) if (k := f'{b}/{m}') in out else '-'.rjust(14)) for b in E.SETS))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
