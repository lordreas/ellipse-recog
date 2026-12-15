"""Evaluation of the multi-session runs of xs.py (docs/lidar_benchmarks.md parts B and C). Reads ground truth.

  xs_eval.py thresholds --data nclt [--pairs MAP:Q,...]   thresholds from the development runs (0 wrong places, 0
                                                         control answers)
  xs_eval.py tables --data nclt                          tables of the test sessions (OUT/<data>_xs/tables.md)

Labels: found = within 2 m and 5 deg; wrong place = beyond 15 m; near = between. Retrieval (BEVPlace++ Table IV,
HOTFLoc++): a query is a positive if a map entry lies within 5 m (20 m); recall@1 = the first candidate within 5 m
(20 m), over the positives (methods with a ranked list). Success = found. Ours and STD / BTC: the answer's position
stands for the first candidate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402
import xs as X  # noqa: E402
from lc_eval import NAMES, classes, fnw, rot_deg, WRONG_M  # noqa: E402

METHODS = ('ours', 'ours_scanner', 'bevplace', 'egonn', 'sc', 'std', 'btc', 'kiss_cpp', 'imlpr', 'unilgl', 'unilgl_j10', 'segmap_j10', 'segmap')
NAMES = dict(NAMES, kiss_cpp='KISS-Matcher (C++)', ours='ours (objects, triples)')


def load(root, method, seq, kind, tag=''):
    p = root / 'runs' / method / f'{seq}_{kind}{tag}.jsonl'
    if not p.exists():
        return None
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])


def score_rows(D, d):
    qseq, mseq, kind, method = d['seq'].iloc[0], d['map'].iloc[0], d['kind'].iloc[0], d['method'].iloc[0]
    P = D.poses(qseq)
    te, re = [], []
    for r in d.itertuples():
        Tg = P[r.frame]
        est = None if r.est is None or (isinstance(r.est, float) and np.isnan(r.est)) else np.asarray(r.est).reshape(4, 4)
        if est is None:
            te.append(np.inf)
            re.append(np.inf)
        else:
            te.append(float(np.linalg.norm(est[:3, 3] - Tg[:3, 3])))
            re.append(rot_deg(est[:3, :3].T @ Tg[:3, :3]))
    d = d.copy()
    d['te'], d['re'] = te, re
    d['kind'] = np.where(d['kind'] == 'own', 'lc', 'control')       # the label rules of lc_eval.classes
    if kind == 'own':
        from scipy.spatial import cKDTree
        PM = D.poses(mseq)
        ent = D.sampled(mseq)
        tree = cKDTree(PM[ent, :3, 3])
        dist = tree.query(P[d['frame'].to_numpy(), :3, 3])[0]
        d['pos5'], d['pos20'] = dist <= 5.0, dist <= 20.0
        r1_5, r1_20 = [], []
        for r in d.itertuples():
            c = list(r.cand) if isinstance(r.cand, list) else []
            if c and method not in ('ours', 'ours_scanner', 'std', 'btc', 'kiss_cpp'):
                dc = np.linalg.norm(PM[c[0], :3, 3] - P[r.frame][:3, 3])
            else:
                dc = r.te
            r1_5.append(dc <= 5.0)
            r1_20.append(dc <= 20.0)
        d['r1_5'], d['r1_20'] = r1_5, r1_20
    if method in ('ours', 'ours_scanner'):
        cnt = pd.to_numeric(d.get('count'), errors='coerce')
        far = pd.to_numeric(d.get('count_far'), errors='coerce').fillna(0)
        nfa = pd.to_numeric(d.get('log10_nfa'), errors='coerce')
        d['sc'] = np.where(cnt.notna() & (cnt > 0) & (nfa < -2), cnt / np.maximum(far, 1), np.nan)
        d['acc'] = d['est'].notna()
    else:
        d['sc'] = pd.to_numeric(d['score'], errors='coerce')
        d['acc'] = d['est'].notna() & d['sc'].notna()
    return d


def thr_file(root):
    return root / 'thresholds.json'


def dev_pairs(D):
    if D.name == 'nclt':
        return [(D.MAP, s) for s in D.DEV]
    return list(D.XS_DEV)


def test_pairs(D):
    if D.name == 'nclt':
        return [(D.MAP, s) for s in D.TEST]
    return list(D.XS_TEST)


def cmd_thresholds(a):
    D = Dm.dataset(a.data)
    root = X.out_root(a.data)
    res = {}
    for m in a.methods.split(','):
        runs = []
        for _, s in dev_pairs(D):
            for kind in ('own', 'control'):
                d = load(root, m, s, kind)
                if d is not None:
                    runs.append(score_rows(D, d))
        if not runs:
            continue
        bad = pd.concat([r.loc[r['acc'] & ((r['kind'] != 'lc') | (r['te'] > WRONG_M)), 'sc'] for r in runs])
        if m in ('ours', 'ours_scanner'):
            thr = None if not len(bad) else float(bad.max())
        else:
            thr = float(bad.max()) if len(bad) else -np.inf
        own = [r for r in runs if r['kind'].iloc[0] == 'lc']
        c = pd.concat([classes(r, thr) for r in own])
        ctl = sum(int((classes(r, thr) == 'wrong').sum()) for r in runs if r['kind'].iloc[0] != 'lc')
        res[m] = dict(threshold=thr, dev=fnw(c), dev_queries=int(len(c)), dev_control_answers=ctl,
                      bad_without_ratio=bool(len(bad) and bad.isna().any()))
        print(m, res[m], flush=True)
    f = thr_file(root)
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(res)
    f.write_text(json.dumps(old, indent=1))


def cmd_tables(a):
    D = Dm.dataset(a.data)
    root = X.out_root(a.data)
    thr = json.loads(thr_file(root).read_text())
    pairs = dev_pairs(D) if a.dev else test_pairs(D)
    if a.spare:                                   # NCLT spare session (docs/nclt_diagnosis.md follow-up)
        pairs = [(D.MAP, a.spare)]
    out = ['| method | map -> query | queries (positives 5 m) | found / near / wrong | control answers | recall@1 5 m / 20 m '
           '| found: median error (m, deg) | ms per query (median) |', '|---|---|---|---|---|---|---|---|']
    for m in METHODS:
        t = thr.get(m, {}).get('threshold')
        for ms, s in pairs:
            d = load(root, m, s, 'own')
            if d is None:
                continue
            d = score_rows(D, d)
            c = classes(d, t)
            ctl = load(root, m, s, 'control')
            cc = '-' if ctl is None else f"{(classes(score_rows(D, ctl), t) == 'wrong').sum()} of {len(ctl)}"
            f = d[c == 'found']
            err = f"{f['te'].median():.2f}, {f['re'].median():.2f}" if len(f) else '-'
            r1 = (f"{100 * d.loc[d['pos5'], 'r1_5'].mean():.1f} / {100 * d.loc[d['pos20'], 'r1_20'].mean():.1f}")
            out.append(f"| {NAMES.get(m, m)} | {ms} -> {s} | {len(d)} ({int(d['pos5'].sum())}) | {fnw(c)} | {cc} | {r1} | "
                       f"{err} | {1e3 * d['wall_s'].median():.1f} |")
    txt = '\n'.join(out) + '\n'
    (root / ('tables_spare.md' if a.spare else 'tables_dev.md' if a.dev else 'tables.md')).write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['thresholds', 'tables'])
    ap.add_argument('--data', default='nclt')
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--dev', action='store_true')
    ap.add_argument('--spare', default='')
    a = ap.parse_args()
    {'thresholds': cmd_thresholds, 'tables': cmd_tables}[a.cmd](a)


if __name__ == '__main__':
    main()
