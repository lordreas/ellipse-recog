"""Test tables of U (docs/unified_method.md): every row in two forms, control answers, time, recall at 100% precision.

(a) papers' rule: queries with a map frame within R (5 m; 3 m MulRan loop closure): true positives by place
(answer within R) and by pose (2 m, 5 deg), answers, wrong (answer beyond R). (b) all queries: found / near / wrong.
Recall at 100% precision: the score swept; (a) right = within R, false = beyond R, over the positives; (b) right =
2 m and 5 deg, false = beyond 15 m or a control answer, over all queries. Ours (U): frozen pair (theta, delta) of
unified_frozen.json; the score of the sweep is the test2 score of the queries whose lead reaches delta. Evaluation
only (reads the ground truth).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import lc_eval as LE  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402

FROZEN = json.loads((Dm.OUT / 'unified_frozen.json').read_text())
import os  # noqa: E402
COMMON = bool(os.environ.get('U_COMMON'))
BASE = ('bevplace', 'egonn', 'sc', 'std', 'btc', 'kiss_cpp', 'imlpr', 'unilgl', 'unilgl_j10', 'segmap_j10', 'segmap')
KEY = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran_lc', 'mxs': 'mulran_xs', 'nclt': 'nclt'}


def u_cols(d, m, bench):
    f = FROZEN[f'{m}/{KEY[bench]}']
    if COMMON:                       # one setting for all data sets: the largest theta and the largest delta
        v = [x for k, x in FROZEN.items() if k.startswith(m + '/')]
        f = dict(theta=max(x['theta'] for x in v), delta=max(x['delta'] for x in v))
    s = np.array([(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
                   else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])])
    g = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    d['acc'] = d['est'].notna().to_numpy() & (s >= f['theta']) & (g >= f['delta'])
    d['sc'] = np.where(g >= f['delta'], s, -np.inf)
    return d


def frames(bench, m):
    """List of scored DataFrames (own and control) of a benchmark; columns own, pos, te, re, acc, sc, R, wall_s."""
    out, thr = [], None
    if bench == 'kgl':
        import eval_kitti as EK
        import kitti as K
        thr = json.loads(EK.THR.read_text()).get(m, {}).get('threshold') if m in BASE + ('ours',) else None
        for s in K.TEST:
            for kind in ('own', 'control'):
                d = EK.load(m, s, kind)
                if d is not None:
                    d = EK.score_rows(d)
                    d['R'] = 5.0
                    out.append((kind, d))
    elif bench in ('klc', 'mlc'):
        name = 'kitti' if bench == 'klc' else 'mulran'
        D = Dm.dataset(name)
        root = L.out_root(name)
        thr = json.loads((root / 'thresholds.json').read_text()).get(m, {}).get('threshold')
        for s in LE.test_seqs(D):
            d = LE.load(root, m, s, 'lc', 'main')
            if d is not None:
                out.append(('own', LE.score_rows(D, d)))
            c = LE.control_run(D, root, m, s)
            if c is not None and bench == 'klc':
                out.append(('control', LE.score_rows(D, c, 'main')))
        if bench == 'mlc':                                   # MulRan control: xs.py --control of the query sequences
            for q in ('KAIST01', 'KAIST02', 'KAIST03', 'DCC03', 'Riverside02'):
                c = XE.load(X.out_root('mulran'), m, q, 'control')
                if c is not None:
                    out.append(('control', XE.score_rows(D, c)))
    else:
        name = 'nclt' if bench == 'nclt' else 'mulran'
        D = Dm.dataset(name)
        root = X.out_root(name)
        thr = json.loads((root / 'thresholds.json').read_text()).get(m, {}).get('threshold')
        qs = [s for _, s in XE.test_pairs(D)]
        for s in qs:
            d = XE.load(root, m, s, 'own')
            if d is not None:
                d = XE.score_rows(D, d)
                d['pos'], d['R'] = d['pos5'], 5.0
                out.append(('own', d))
            if bench == 'nclt':
                c = XE.load(root, m, s, 'control')
                if c is not None:
                    out.append(('control', XE.score_rows(D, c)))
        if bench == 'mxs':
            for q in ('DCC02', 'Riverside02'):
                c = XE.load(root, m, q, 'control')
                if c is not None:
                    out.append(('control', XE.score_rows(D, c)))
    res = []
    for kind, d in out:
        d = d.copy()
        if m in ('ours_u', 'ours_ua'):
            d = u_cols(d, m, bench)
        elif thr is not None:
            d['acc'] = d['acc'] & (d['sc'] > thr)
        d['own'] = kind == 'own'
        if 'pos' not in d:
            d['pos'] = False
        if 'R' not in d:
            d['R'] = 5.0
        d['sc'] = pd.to_numeric(d['sc'], errors='coerce').fillna(-np.inf)
        res.append(d)
    return res


def r100(right, false, sc, total):
    """Largest recall with no false answer when the score is swept (ties: a group at one score)."""
    if total == 0:
        return None
    o = np.argsort(-sc, kind='stable')
    sc, right, false = sc[o], right[o], false[o]
    best, tp, i = 0, 0, 0
    while i < len(sc) and np.isfinite(sc[i]):
        j = i
        while j < len(sc) and sc[j] == sc[i]:
            j += 1
        if false[i:j].any():
            break
        tp += int(right[i:j].sum())
        best = tp
        i = j
    return round(100 * best / total, 1)


def table(bench, m):
    fs = frames(bench, m)
    if not fs:
        return None
    d = pd.concat(fs, ignore_index=True)
    own, acc = d['own'].to_numpy(bool), d['acc'].to_numpy(bool)
    pos = d['pos'].to_numpy(bool) & own
    te, re, R = d['te'].to_numpy(float), d['re'].to_numpy(float), d['R'].to_numpy(float)
    pose = (te <= 2.0) & (re <= 5.0)
    a = dict(positives=int(pos.sum()), place=int((acc & pos & (te <= R)).sum()), pose=int((acc & pos & pose).sum()),
             answers=int((acc & pos).sum()), wrong=int((acc & pos & (te > R)).sum()))
    b = dict(queries=int(own.sum()), found=int((acc & own & pose).sum()),
             wrong=int((acc & own & (te > 15.0)).sum()), control=int((acc & ~own).sum()))
    b['near'] = int((acc & own).sum()) - b['found'] - b['wrong']
    sc = d['sc'].to_numpy(float)
    ra = r100((te <= R)[pos], (te > R)[pos], sc[pos], int(pos.sum()))
    rb = r100(own & pose, (own & (te > 15.0)) | ~own, sc, int(own.sum()))
    w = d.loc[own, 'wall_s']
    t = dict(ms=round(1e3 * float(w.median()), 1))
    for k in ('t_desc', 't_pose'):
        if k in d:
            v = pd.to_numeric(d.loc[own, k], errors='coerce')
            if v.notna().any():
                t[k] = round(1e3 * float(v.median()), 1)
    return dict(a=a, b=b, r100_a=ra, r100_b=rb, time=t)


def main():
    res = {}
    kgl_only = bool(os.environ.get('KGL_ONLY'))         # KITTI global localisation alone (KITTI_POSES=semantic)
    for bench in (('kgl',) if kgl_only else ('kgl', 'klc', 'mlc', 'mxs', 'nclt')):
        for m in (('ours_u', 'ours_ua') if COMMON else ('ours_u', 'ours_ua', 'ours') + BASE):
            try:
                r = table(bench, m)
            except Exception as e:                       # recorded, the table goes on
                r = dict(error=f'{type(e).__name__}: {e}'[:200])
            if r:
                res[f'{bench}/{m}'] = r
                print(bench, m, json.dumps(r), flush=True)
    name = ('unified_test_common' if COMMON else 'unified_test') + (f"_kgl_{os.environ.get('KITTI_POSES', 'kitti')}" if kgl_only else '')
    (Dm.OUT / f'{name}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
