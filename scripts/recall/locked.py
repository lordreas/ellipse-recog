"""Recall study (docs/recall_study.md): the frozen variants on the locked sets, computed once after the freeze
(data/work/demos/recall/choice.json). Offline from the stored rows of the test runs: single scan (count, lead, S, G of
the stored rows; object count o of the false-answer audit's re-runs, fp_audit/obj) and the accumulated row (stored
rows, its frozen rule S, G >= 3 of docs/map_null.md section 15; its object count was not re-run on the locked sets).

  locked.py run      NCLT (six test sessions), KITTI loop closure (00, 02, 05, 06, 08), Road Trip freeway (single
                     scan; per direction)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fp_audit'))
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import fp_table as FT  # noqa: E402
import obj_rule as O  # noqa: E402

CHOICE = Path('/home/leonard/git/ellipse-recog/data/work/demos/recall/choice.json')


def pick_lab(d):
    te, re_ = d['te'].to_numpy(float), d['re'].to_numpy(float)
    lab = np.where(~np.isfinite(te), 'none', np.where((te <= 2) & (re_ <= 5), 'found',
                                                     np.where(te <= 15, 'near', 'wrong')))
    return np.where(~d['own'].to_numpy(bool) & (lab != 'none'), 'control', lab)


def acc_map(st):
    """Stored accumulated rows of a set: key -> (accepted by S, G; label at the pick)."""
    f = O.F.load()
    f = f[(f['set'] == st) & (f['row'] == 'ours_ufa')]
    lab = pick_lab(f)
    key = [(str(s), int(x)) for s, x in zip(f['seq'], f['stamp'] if st.startswith('rt_') else f['frame'])]
    return dict(zip(key, zip(f['acc'].to_numpy(bool), lab)))


def rules(d, A, st):
    S, G, Ob = (d[c].to_numpy(float) for c in ('S', 'G', 'O'))
    F = O.fisher(S, Ob)
    ok = np.isfinite(d['s'].to_numpy(float))
    base = ok & (S >= 3) & (G >= 3) & (F >= 3.7)
    lab = pick_lab(d)
    out = {'final': np.where(base, lab, 'none')}
    free = base | (ok & (S >= 3) & (F >= 6.25) & (F >= 3.7))
    out['free: G waived when F >= 6.25'] = np.where(free, lab, 'none')
    key = [(str(s), int(x)) for s, x in zip(d['seq'], d['stamp'] if st.startswith('rt_') else d['frame'])]
    a = [A.get(k) for k in key]
    alab = np.array(['none' if x is None or not x[0] else x[1] for x in a], object)
    out['second look: accumulated query if refused'] = np.where(base, lab, alab)
    out['_missing_acc'] = int(sum(x is None for x in a))
    return out


def cmd_run():
    ch = json.loads(CHOICE.read_text())
    print('choice fixed', ch['fixed'])
    sets = []
    x = FT.xs_locked('nclt')
    sets.append(('NCLT, six test sessions', 'nclt', x))
    x = FT.lc_locked('klc', 'kitti')
    sets.append(('KITTI loop closure (' + ', '.join(map(str, sorted(x['seq'].unique()))) + ')', 'klc', x))
    T = O.tails_of([O.OBJ / 'rt_freeway_map_views.npz'])
    x = O.rt_rows('rt_freeway_map')
    x = x[x['set'] == 'rt_freeway'].copy()
    x['O'] = O.O(x['o'].fillna(-np.inf), T['o'])
    for dr in ('same', 'opposite'):
        sets.append((f'Road Trip freeway, {dr} direction', 'rt_freeway', x[x['direction'] == dr]))
    res = {}
    print('| Set | queries | rule | found / near / wrong / control |')
    print('|---|---|---|---|')
    for name, st, d in sets:
        A = acc_map(st)
        r = rules(d, A, st)
        miss = r.pop('_missing_acc')
        for k, lab in r.items():
            c = {q: int((lab == q).sum()) for q in ('found', 'near', 'wrong', 'control')}
            res.setdefault(name, {})[k] = c
            print(f"| {name} | {len(d)} | {k} | {c['found']} / {c['near']} / {c['wrong']} / {c['control']} |"
                  + (f' (no stored acc row: {miss})' if miss and k.startswith('second') else ''))
    out = CHOICE.parent / 'locked.json'
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    cmd_run()
