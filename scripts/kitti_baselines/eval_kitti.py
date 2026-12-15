"""Evaluation of the stage-1 KITTI runs (docs/kitti_baselines.md). The only reader of ground truth besides the map
builder.

  eval_kitti.py thresholds        accept threshold of each baseline from the development runs (0 wrong places on the
                                  development queries, 0 answers on their control and negative queries)
  eval_kitti.py tables            per-sequence tables of the test sequences (OUT/tables.md)

Labels: found = within 2 m and 5 deg; wrong place = beyond 15 m; near = between (primary truth: the pose file of the
split, kitti.gt_source). Secondary truth (test sequences): SemanticKITTI poses, with the answer re-anchored to its
nearest map frame (T_sem = S_m A_m^-1 T_est), because the map is built with the primary poses. Retrieval: a query is a
positive if a map frame lies within 5 m; recall@N over the positives (BEVPlace++ definition). Precision-recall over
the own queries: answered = score at least the threshold value of the sweep, true positive = answered with a position
within 5 m. Ours: its own decision (no threshold); its curve uses the ratio count / max(count far, 1) where the bound
holds (log10 NFA < -2), and the first hypothesis.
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
import kitti as K  # noqa: E402

METHODS = ('ours', 'kiss_cpp', 'bevplace', 'egonn', 'sc', 'std', 'btc', 'imlpr', 'unilgl', 'unilgl_j10', 'segmap_j10', 'segmap')
NAMES = {'ours': 'ours (objects, triples)', 'kiss_cpp': 'KISS-Matcher (C++)', 'bevplace': 'BEVPlace++', 'egonn': 'EgoNN',
         'sc': 'Scan Context', 'std': 'STD', 'btc': 'BTC', 'imlpr': 'ImLPR', 'unilgl': 'UniLGL', 'unilgl_j10': 'UniLGL, 10 joined scans',
         'segmap_j10': 'SegMap, 10 joined scans', 'segmap': 'SegMap'}
THR = K.OUT / 'thresholds.json'
FOUND_M, FOUND_DEG, WRONG_M, POS_M = 2.0, 5.0, 15.0, 5.0


def load(method, seq, kind):
    p = K.OUT / 'runs' / method / f'{seq}_{kind}.jsonl'
    if not p.exists():
        return None
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def score_rows(d: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """te, re (answer), pos (query has a map frame within 5 m), r1 / r5 (ranked map frames within 5 m), top_ok (the
    answer or the first hypothesis within 5 m), sc (score for the curve)."""
    seq, mseq, kind = d['seq'].iloc[0], d['map'].iloc[0], d['kind'].iloc[0]
    P = K.poses(seq, source)
    A = K.poses(mseq)                                     # poses the map was built with
    M = K.poses(mseq, source)
    mf = K.map_frames(mseq)
    from scipy.spatial import cKDTree
    tree_a = cKDTree(A[mf, :3, 3])
    tree_m = cKDTree(M[mf, :3, 3])
    te, re, pos, r1, r5, top_ok = [], [], [], [], [], []
    for r in d.itertuples():
        Tg = P[r.frame]
        est = None if r.est is None or (isinstance(r.est, float) and np.isnan(r.est)) else np.asarray(r.est).reshape(4, 4)
        if est is not None and source is not None and source != K.gt_source(mseq):
            m = mf[tree_a.query(est[:3, 3])[1]]               # re-anchor to the nearest map frame
            est = M[m] @ np.linalg.inv(A[m]) @ est
        if est is None:
            te.append(np.inf)
            re.append(np.inf)
        else:
            te.append(float(np.linalg.norm(est[:3, 3] - Tg[:3, 3])))
            re.append(rot_deg(est[:3, :3].T @ Tg[:3, :3]))
        own = kind == 'own'
        pos.append(own and tree_m.query(Tg[:3, 3])[0] <= POS_M)
        cand = list(r.cand) if isinstance(r.cand, list) else []
        dc = np.linalg.norm(M[cand, :3, 3] - Tg[:3, 3], axis=1) if (cand and own) else np.zeros(0)
        r1.append(len(dc) > 0 and dc[0] <= POS_M)
        r5.append(len(dc) > 0 and (dc[:5] <= POS_M).any())
        t = getattr(r, 'top_t', None)
        if own and isinstance(t, list):
            t = np.asarray(t, np.float64)
            if source is not None and source != K.gt_source(mseq):      # re-anchor the first hypothesis as well
                m = mf[tree_a.query(t)[1]]
                t = (M[m] @ np.linalg.inv(A[m]) @ np.r_[t, 1.0])[:3]
            top_ok.append(np.linalg.norm(t - Tg[:3, 3]) <= POS_M)
        else:
            top_ok.append(own and te[-1] <= POS_M)
    d = d.copy()
    d['te'], d['re'], d['pos'], d['r1'], d['r5'], d['top_ok'] = te, re, pos, r1, r5, top_ok
    if d['method'].iloc[0] == 'ours':
        cnt = pd.to_numeric(d.get('count'), errors='coerce')
        far = pd.to_numeric(d.get('count_far'), errors='coerce').fillna(0)
        nfa = pd.to_numeric(d.get('log10_nfa'), errors='coerce')
        d['sc'] = np.where(cnt.notna() & (cnt > 0) & (nfa < -2), cnt / np.maximum(far, 1), np.nan)
        d['acc'] = d['est'].notna()
    else:
        d['sc'] = pd.to_numeric(d['score'], errors='coerce')
        d['acc'] = d['est'].notna() & d['sc'].notna()
    return d


def classes(d, thr=None):
    acc = d['acc'] & ((d['sc'] > thr) if thr is not None else True)
    if d['kind'].iloc[0] != 'own':
        return pd.Series(np.where(acc, 'wrong', 'none'), index=d.index)
    found = acc & (d['te'] <= FOUND_M) & (d['re'] <= FOUND_DEG)
    wrong = acc & (d['te'] > WRONG_M)
    return pd.Series(np.select([found, wrong, acc], ['found', 'wrong', 'near'], 'none'), index=d.index)


def fnw(c):
    return f"{(c == 'found').sum()} / {(c == 'near').sum()} / {(c == 'wrong').sum()}"


def dev_runs(method):
    out = []
    for s in K.DEV:
        for kind in ('own', 'control'):
            d = load(method, s, kind)
            if d is not None:
                out.append(score_rows(d))
    for s in K.NEG:
        d = load(method, s, 'neg')
        if d is not None:
            out.append(score_rows(d))
    return out


def cmd_thresholds(a):
    res = {}
    for m in METHODS:
        runs = dev_runs(m)
        if not runs:
            continue
        if m == 'ours':
            res[m] = dict(threshold=None, note='own decision')
            bad = [classes(r) for r in runs]
        else:
            bad = pd.concat([r.loc[r['acc'] & ((r['kind'] != 'own') | (r['te'] > WRONG_M)), 'sc'] for r in runs])
            thr = float(bad.max()) if len(bad) else -np.inf
            res[m] = dict(threshold=thr)
        own = [r for r in runs if r['kind'].iloc[0] == 'own']
        c = pd.concat([classes(r, res[m]['threshold']) for r in own])
        ctl = sum(int((classes(r, res[m]['threshold']) == 'wrong').sum()) for r in runs if r['kind'].iloc[0] != 'own')
        npos = int(sum(r['pos'].sum() for r in own))
        res[m].update(dev=fnw(c), dev_queries=int(len(c)), dev_positives=npos, dev_control_neg_answers=ctl)
        print(m, res[m], flush=True)
    THR.write_text(json.dumps(res, indent=1))


def pr(d):
    """Own queries: precision-recall over the score (answers only); positives = queries with a map frame within 5 m."""
    n_pos = int(d['pos'].sum())
    s = d['sc'].to_numpy(float)
    ok = d['top_ok'].to_numpy(bool) if d['method'].iloc[0] == 'ours' else (d['te'] <= POS_M).to_numpy()
    pos = d['pos'].to_numpy(bool)
    sel = np.isfinite(s) & (d['acc'].to_numpy() | (d['method'].iloc[0] == 'ours'))
    sel &= ~(ok & ~pos)                 # a right answer to a query without a map frame within 5 m: not counted
    s, ok = s[sel], ok[sel]
    if not len(s) or n_pos == 0:
        return dict(f1=0.0, ap=0.0, r100=0.0)
    o = np.argsort(-s, kind='stable')
    s, ok = s[o], ok[o]
    tp, fp = np.cumsum(ok), np.cumsum(~ok)
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp = tp[last], fp[last]
    prec, rec = tp / np.maximum(tp + fp, 1), tp / n_pos
    f1 = np.max(np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0))
    return dict(f1=float(f1), ap=float(np.sum(np.diff(np.r_[0.0, rec]) * prec)),
                r100=float(rec[fp == 0].max()) if (fp == 0).any() else 0.0)


def cmd_tables(a):
    thr = json.loads(THR.read_text())
    out = []
    for s in K.TEST:
        out += [f'## {s}', '', '| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI '
                'poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | '
                'SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | '
                'found: median error (m, deg) | ms per query (median) |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for m in METHODS:
            d = load(m, s, 'own')
            if d is None:
                continue
            t = thr.get(m, {}).get('threshold')
            d1 = score_rows(d)
            c = classes(d1, t)
            d2 = score_rows(d, 'semantic')
            c2 = classes(d2, t)
            ctl = load(m, s, 'control')
            cc = '-' if ctl is None else f"{(classes(score_rows(ctl), t) == 'wrong').sum()} of {len(ctl)}"
            npos = int(d1['pos'].sum())
            r = '-' if m in ('ours', 'kiss_cpp') else (f"{100 * d1.loc[d1['pos'], 'r1'].mean():.1f} / "
                                                       f"{100 * d1.loc[d1['pos'], 'r5'].mean():.1f}")
            if m in ('std', 'btc') and r != '-':
                r = r.split(' / ')[0] + ' / -'
            k = pr(d1)
            k2 = pr(d2)
            r2 = '-' if m in ('ours', 'kiss_cpp') else f"{100 * d2.loc[d2['pos'], 'r1'].mean():.1f}"
            f = d1[c == 'found']
            err = f"{f['te'].median():.2f}, {f['re'].median():.2f}" if len(f) else '-'
            out.append(f"| {NAMES[m]} | {len(d1)} ({npos}) | {fnw(c)} | {(c2 == 'found').sum()} | {cc} | {r} | "
                       f"{k['f1']:.3f} / {k['ap']:.3f} / {100 * k['r100']:.1f}% | {r2} | "
                       f"{k2['f1']:.3f} / {k2['ap']:.3f} / {100 * k2['r100']:.1f}% | {err} | "
                       f"{1e3 * d1['wall_s'].median():.1f} |")
        out.append('')
    txt = '\n'.join(out) + '\n'
    (K.OUT / 'tables.md').write_text(txt)
    print(txt)


def cmd_cost(a):
    """Stage medians (ms) over the own test queries of all sequences, load at the start / end of the runs, map build
    time (s) and map size (MB) per test map."""
    out = ['| method | descriptor / front-end | retrieval | pose / engine | whole call | load average (1 min) during the runs | '
           'map build 00 / 02 / 05 / 06 / 08 (s) | map size 00 / 02 / 05 / 06 / 08 (MB) |', '|---|---|---|---|---|---|---|---|']
    for m in METHODS:
        ds, loads = [], []
        for s in K.TEST:
            d = load(m, s, 'own')
            if d is None:
                continue
            ds.append(d)
            mt = K.OUT / 'runs' / m / f'{s}_own.meta.json'
            if mt.exists():
                z = json.loads(mt.read_text())
                loads += [z['load_start'][0], z['load_end'][0]]
        if not ds:
            continue
        d = pd.concat(ds)
        med = lambda k: f"{1e3 * pd.to_numeric(d[k], errors='coerce').median():.1f}" if k in d and pd.to_numeric(d[k], errors='coerce').notna().any() else '-'  # noqa: E731
        bt, sz = [], []
        for s in K.TEST:
            c = K.OUT / 'maps' / m / s / ('map/cost.json' if m == 'ours' else 'cost.json')
            z = json.loads(c.read_text()) if c.exists() else None
            bt.append('-' if z is None else f"{z['build_s']:.0f}")
            sz.append('-' if z is None else f"{z['bytes'] / 1e6:.0f}")
        native = med('t_native') if m in ('std', 'btc') else None
        out.append(f"| {NAMES[m]} | {med('t_desc')} | {med('t_retr')} | {med('t_pose')} | "
                   f"{med('wall_s')}{' (native ' + native + ')' if native else ''} | "
                   f"{min(loads):.1f}-{max(loads):.1f} | {' / '.join(bt)} | {' / '.join(sz)} |")
    txt = '\n'.join(out) + '\n'
    (K.OUT / 'cost.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['thresholds', 'tables', 'cost'])
    a = ap.parse_args()
    {'thresholds': cmd_thresholds, 'tables': cmd_tables, 'cost': cmd_cost}[a.cmd](a)


if __name__ == '__main__':
    main()
