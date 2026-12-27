"""Road Trip development routes with the third test F: single scan, accumulated query (repair A), union (single scan
first, the accumulated query only where the single scan refuses), per route and direction; out-of-map line (more than
200 m from the map drive). Stored rows only (final_f/rows/rt_ours_uf3.parquet, fp_audit/frames.pkl, final_f/rt_acc)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

W = Path('/home/leonard/git/ellipse-recog/data/work/demos')
s = pd.read_parquet(W / 'final_f/rows/rt_ours_uf3.parquet')
s = s[s['set'].isin(['rt_glen', 'rt_short'])]
fr = pd.read_pickle(W / 'fp_audit/frames.pkl')
fr = fr[fr['set'].isin(['rt_glen', 'rt_short']) & (fr['row'] == 'ours_uf')][['set', 'seq', 'frame', 'stamp']]
s = s.merge(fr, on=['set', 'seq', 'frame'], how='left', validate='one_to_one')
rows = []
for f in sorted((W / 'final_f/rt_acc').glob('rt_*_map__*.jsonl')):
    st = {'rt_glen_map': 'rt_glen', 'rt_short_map': 'rt_short'}.get(f.name.split('__')[0])
    if st:
        rows += [dict(json.loads(x), set=st) for x in f.read_text().splitlines()]
a = pd.DataFrame(rows)
a['stamp'] = a['stamp'].astype('int64')
s['stamp'] = s['stamp'].astype('int64')
m = s.merge(a[['set', 'seq', 'stamp', 'accept3', 'label3', 'accept2', 'label2']], on=['set', 'seq', 'stamp'], how='left')
print('single rows', len(s), 'with accumulated row', int(m['accept3'].notna().sum()))
m['accept3'] = m['accept3'].fillna(False).astype(bool)
m['accept2'] = m['accept2'].fillna(False).astype(bool)


def lab(te, re):
    return np.where((te <= 2) & (re <= 5), 'found', np.where(te <= 15, 'near', 'wrong'))


m['lab_s'] = lab(m['te'], m['re'])
out = {}
for (st, dr), x in m.groupby(['set', 'direction']):
    oom = x['d_map'] > 200
    res = {}
    for nm, (acc, lb) in {'single (F)': (x['acc3'], x['lab_s']),
                          'accumulated A (F)': (x['accept3'], x['label3'].where(x['accept3'], 'none')),
                          'union (F)': (x['acc3'] | x['accept3'], np.where(x['acc3'], x['lab_s'], x['label3']))}.items():
        acc = np.asarray(acc, bool)
        lb = np.asarray(lb)
        res[nm] = dict(found=int((acc & (lb == 'found') & ~oom).sum()), near=int((acc & (lb == 'near') & ~oom).sum()),
                       wrong=int((acc & (lb == 'wrong') & ~oom).sum()), refused=int((~acc & ~oom).sum()),
                       oom=int((acc & oom).sum()), n_oom=int(oom.sum()))
    out[f'{st}/{dr}'] = res
    for k, c in res.items():
        print(st, dr, k, c)
Path('/media/leonard/T9/ellipse-recog/acc_rule/rt_union.json').write_text(json.dumps(out, indent=1))
