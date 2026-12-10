"""One acceptance threshold per baseline for all data sets (docs/unified_method.md, item C): the strictest of its
development thresholds (KITTI loop closure, MulRan loop closure, MulRan multi-session, NCLT), applied to the stored
test results; beside the per-data-set thresholds. Offline, no new run. Two forms: (1) the papers' positives (a map
entry or an earlier frame within 5 m; 3 m for MulRan loop closure): true positives by place and by pose, answers,
wrong; (2) all queries: found / near / wrong, control answers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import lc_eval as LE  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402

BASE = ('bevplace', 'egonn', 'sc', 'std', 'btc', 'imlpr')
SETS = {'KITTI loop closure': ('kitti', 'lc'), 'MulRan loop closure': ('mulran', 'lc'),
        'MulRan multi-session': ('mulran', 'xs'), 'NCLT': ('nclt', 'xs')}


def thr(name, part):
    root = L.out_root(name) if part == 'lc' else X.out_root(name)
    return json.loads((root / 'thresholds.json').read_text())


def runs(name, part, m, dev=False):
    D = Dm.dataset(name)
    out = []
    if part == 'lc':
        root = L.out_root(name)
        for s in (LE.dev_seqs(D) if dev else LE.test_seqs(D)):
            d = LE.load(root, m, s, 'lc', 'main')
            if d is not None:
                out.append(('own', LE.score_rows(D, d), LE))
            c = LE.control_run(D, root, m, s)
            if c is not None:
                out.append(('control', LE.score_rows(D, c, 'main'), LE))
    else:
        root = X.out_root(name)
        pairs = XE.dev_pairs(D) if dev else XE.test_pairs(D)
        for _, s in pairs:
            for kind in ('own', 'control'):
                d = XE.load(root, m, s, kind)
                if d is not None:
                    d = XE.score_rows(D, d)
                    if 'pos5' in d:
                        d['pos'] = d['pos5']
                    out.append(('own' if kind == 'own' else 'control', d, XE))
    return out


def count(rs, t):
    o = dict(found=0, near=0, wrong=0, control=0, positives=0, answers=0, tp_place=0, tp_pose=0, p_wrong=0)
    for kind, d, E in rs:
        c = E.classes(d, t)
        if kind == 'control':
            o['control'] += int((c != 'none').sum())
            continue
        for k in ('found', 'near', 'wrong'):
            o[k] += int((c == k).sum())
        pos = d['pos'].astype(bool) if 'pos' in d else pd.Series(False, index=d.index)
        acc = (c != 'none') & pos
        R = float(d['R'].iloc[0]) if 'R' in d else 5.0
        o['positives'] += int(pos.sum())
        o['answers'] += int(acc.sum())
        o['tp_place'] += int((acc & (d['te'] <= R)).sum())
        o['tp_pose'] += int((acc & (c == 'found')).sum())
        o['p_wrong'] += int((acc & (d['te'] > R)).sum())
    return o


def main():
    T = {k: thr(*v) for k, v in SETS.items()}
    res = {}
    for m in BASE + ('ours',):
        vals = [T[k][m]['threshold'] for k in SETS if m in T[k] and T[k][m]['threshold'] is not None]
        common = float(max(vals)) if vals else None
        res[m] = dict(common=common)
        for k, (name, part) in SETS.items():
            rs = runs(name, part, m)
            if not rs:
                continue
            res[m][k] = dict(own_thr=T[k][m]['threshold'], own=count(rs, T[k][m]['threshold']),
                             common=count(rs, common), dev_own=count(runs(name, part, m, True),
                                                                     T[k][m]['threshold']))
        print(m, json.dumps(res[m]), flush=True)
    (Dm.OUT / 'common_thresholds.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
