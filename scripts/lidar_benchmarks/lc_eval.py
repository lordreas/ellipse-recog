"""Evaluation of the loop-closure runs of lc.py (docs/lidar_benchmarks.md, part A). Reads ground truth.

  lc_eval.py thresholds --data kitti     accept thresholds from the development runs (0 wrong places, 0 control answers)
  lc_eval.py tables --data kitti         tables of the test sequences (OUT/<data>_lc/tables.md)
  lc_eval.py show --data kitti --method M --seq S [--rule R]   one run

Labels: found = within 2 m and 5 deg of the truth; wrong place = beyond 15 m; near = between. Revisit (positive): an
earlier frame outside the exclusion of the rule within the revisit distance (main: 100 frames, 5 m; paper rows: Scan
Context 50 frames, 4 m; STD / BTC: key frames, 10 / 50 key frames, 5 / 20 m). Precision-recall as stage 1
(scripts/kitti_baselines/eval_kitti.py): answered = score at or above the sweep value; true positive = answered
within the revisit distance; right answers to queries without a revisit are not counted. Ours: its own decision; its
curve uses count / max(count far, 1) where log10 NFA < -2 (stage 1).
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
import lc as L  # noqa: E402

FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
REVISIT = {'main': 5.0, 'paper': {'sc': 4.0, 'std': 20.0, 'btc': 20.0}}
REVISIT_MULRAN = 3.0                       # LoGG3D-Net (MulRan loop closure: revisit 3 m, the last 90 s excluded)
METHODS = ('ours', 'bevplace', 'egonn', 'sc', 'std', 'btc', 'imlpr', 'unilgl', 'unilgl_j10', 'segmap_j10', 'segmap')
NAMES = {'ours': 'ours (objects, triples; block-causal map)', 'ours_cpufe': 'ours, processor front-end',
         'bevplace': 'BEVPlace++', 'egonn': 'EgoNN', 'sc': 'Scan Context', 'std': 'STD', 'btc': 'BTC', 'imlpr': 'ImLPR',
         'unilgl': 'UniLGL', 'unilgl_j10': 'UniLGL, 10 joined scans',
         'segmap_j10': 'SegMap, 10 joined scans', 'segmap': 'SegMap'}


def load(root, method, seq, kind, rule):
    p = root / 'runs' / method / f'{seq}_{kind}_{rule}.jsonl'
    if not p.exists():
        return None
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def revisit_dist(D, seq, frames, method, rule):
    """Distance from each query to its nearest earlier frame outside the exclusion (key frames for STD / BTC; MulRan:
    the 1 m entries older than 90 s)."""
    P = D.poses(seq)[:, :3, 3]
    base = method.split('_')[0]
    if D.name == 'mulran':
        ent = D.sampled(seq)
        t = D.times(seq)
        te = t[ent]
        out = []
        for i in frames:
            n = int(np.searchsorted(te, t[i] - L.EXCL_S, 'left'))
            out.append(np.linalg.norm(P[ent[:n]] - P[i], axis=1).min() if n > 0 else np.inf)
        return np.asarray(out)
    if base in ('std', 'btc'):
        kfp = P[L.SUB - 1::L.SUB][:D.n(seq) // L.SUB]
        E = L.EXCL_KF[rule]
        out = []
        for f in frames:
            k = (f - L.SUB + 1) // L.SUB
            out.append(np.linalg.norm(kfp[:k - E] - kfp[k], axis=1).min() if k - E > 0 else np.inf)
        return np.asarray(out)
    E = L.EXCL[rule]
    out = []
    for i in frames:
        out.append(np.linalg.norm(P[:i - E] - P[i], axis=1).min() if i - E > 0 else np.inf)
    return np.asarray(out)


def score_rows(D, d, rule=None):
    seq, kind, method = d['seq'].iloc[0], d['kind'].iloc[0], d['method'].iloc[0]
    rule = rule or d['rule'].iloc[0]
    P = D.poses(seq)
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
    R = REVISIT['main'] if rule == 'main' else REVISIT['paper'][method.split('_')[0]]
    if D.name == 'mulran':
        R = REVISIT_MULRAN
    d['R'] = R
    if kind == 'lc':
        rd = revisit_dist(D, seq, d['frame'].to_numpy(), method, rule)
        d['pos'] = rd <= R
    else:
        d['pos'] = False
    if method.startswith('ours'):
        cnt = pd.to_numeric(d.get('count'), errors='coerce')
        far = pd.to_numeric(d.get('count_far'), errors='coerce').fillna(0)
        nfa = pd.to_numeric(d.get('log10_nfa'), errors='coerce')
        d['sc'] = np.where(cnt.notna() & (cnt > 0) & (nfa < -2), cnt / np.maximum(far, 1), np.nan)
        d['acc'] = d['est'].notna()
        top = []
        for r in d.itertuples():
            t = getattr(r, 'top_t', None)
            top.append(isinstance(t, list) and kind == 'lc' and np.linalg.norm(np.asarray(t) - P[r.frame][:3, 3]) <= R)
        d['top_ok'] = top
    else:
        d['sc'] = pd.to_numeric(d['score'], errors='coerce')
        d['acc'] = d['est'].notna() & d['sc'].notna()
        d['top_ok'] = (d['te'] <= R) & (kind == 'lc')
    return d


def classes(d, thr=None):
    acc = d['acc'] & ((d['sc'] > thr) if thr is not None else True)
    if d['kind'].iloc[0] != 'lc':
        return pd.Series(np.where(acc, 'wrong', 'none'), index=d.index)
    found = acc & (d['te'] <= FOUND_M) & (d['re'] <= FOUND_DEG)
    wrong = acc & (d['te'] > WRONG_M)
    return pd.Series(np.select([found, wrong, acc], ['found', 'wrong', 'near'], 'none'), index=d.index)


def fnw(c):
    return f"{(c == 'found').sum()} / {(c == 'near').sum()} / {(c == 'wrong').sum()}"


def pr(d):
    n_pos = int(d['pos'].sum())
    s = d['sc'].to_numpy(float)
    ok = d['top_ok'].to_numpy(bool)
    pos = d['pos'].to_numpy(bool)
    sel = np.isfinite(s) & (d['acc'].to_numpy() | d['method'].iloc[0].startswith('ours'))
    sel &= ~(ok & ~pos)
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


def thr_file(root):
    return root / 'thresholds.json'


def dev_seqs(D):
    return tuple(D.DEV) + tuple(D.NEG) if D.name == 'kitti' else tuple(D.LC_DEV)


def test_seqs(D):
    return D.TEST if D.name == 'kitti' else D.LC_TEST


def control_run(D, root, m, s):
    """The control run of a sequence: part A (lc.py --kind control); MulRan: xs.py --control (another place)."""
    if D.name == 'kitti':
        return load(root, m, s, 'control', 'main')
    import xs
    p = xs.out_root(D.name) / 'runs' / m / f'{s}_control.jsonl'
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()]) if p.exists() else None


def cmd_thresholds(a):
    D = Dm.dataset(a.data)
    root = L.out_root(a.data)
    res = {}
    for m in a.methods.split(','):
        runs = []
        for s in dev_seqs(D):
            d = load(root, m, s, 'lc', 'main')
            if d is not None:
                runs.append(score_rows(D, d))
            c = control_run(D, root, m, s)
            if c is not None:
                runs.append(score_rows(D, c, 'main'))
        if not runs:
            continue
        bad = pd.concat([r.loc[r['acc'] & ((r['kind'] != 'lc') | (r['te'] > WRONG_M)), 'sc'] for r in runs])
        if m.startswith('ours'):
            thr = None if not len(bad) else float(bad.max())
            note = 'own decision' + ('' if thr is None else ' plus ratio threshold')
            if len(bad) and bad.isna().any():
                note += '; a bad answer without ratio'
        else:
            thr = float(bad.max()) if len(bad) else -np.inf
            note = ''
        lc = [r for r in runs if r['kind'].iloc[0] == 'lc']
        c = pd.concat([classes(r, thr) for r in lc])
        ctl = sum(int((classes(r, thr) == 'wrong').sum()) for r in runs if r['kind'].iloc[0] != 'lc')
        res[m] = dict(threshold=thr, note=note, dev=fnw(c), dev_queries=int(len(c)),
                      dev_positives=int(sum(r['pos'].sum() for r in lc)), dev_control_answers=ctl,
                      runs=len(runs))
        print(m, res[m], flush=True)
    f = thr_file(root)
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(res)
    f.write_text(json.dumps(old, indent=1))


def summary(D, root, m, s, rule, thr):
    d = load(root, m, s, 'lc', rule)
    if d is None:
        return None
    d1 = score_rows(D, d)
    c = classes(d1, thr)
    ctl = load(root, m, s, 'control', 'main')
    cc = '-' if ctl is None else f"{(classes(score_rows(D, ctl), thr) == 'wrong').sum()} of {len(ctl)}"
    if D.name != 'kitti':
        ctl = control_run(D, root, m, s)
        cc = '-' if ctl is None else f"{(classes(score_rows(D, ctl, 'main'), thr) == 'wrong').sum()} of {len(ctl)}"
    k = pr(d1)
    f = d1[c == 'found']
    return dict(d=d1, c=c, queries=len(d1), pos=int(d1['pos'].sum()), fnw=fnw(c), found=int((c == 'found').sum()),
                wrong=int((c == 'wrong').sum()), ctl=cc, pr=k,
                err=f"{f['te'].median():.2f}, {f['re'].median():.2f}" if len(f) else '-',
                ms=1e3 * d1['wall_s'].median())


def cmd_tables(a):
    D = Dm.dataset(a.data)
    root = L.out_root(a.data)
    thr = json.loads(thr_file(root).read_text())
    out = []
    for rule in (('main', 'paper') if D.name == 'kitti' else ('main',)):
        out += [f'### Rule {rule}', '', '| method | sequence | queries (revisits) | found / near / wrong | control answers | '
                'max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |',
                '|---|---|---|---|---|---|---|---|']
        for m in METHODS:
            t = thr.get(m, {}).get('threshold')
            for s in test_seqs(D):
                z = summary(D, root, m, s, rule, t)
                if z is None:
                    continue
                k = z['pr']
                out.append(f"| {NAMES[m]} | {s} | {z['queries']} ({z['pos']}) | {z['fnw']} | {z['ctl']} | "
                           f"{k['f1']:.3f} / {k['ap']:.3f} / {100 * k['r100']:.1f}% | {z['err']} | {z['ms']:.1f} |")
        out.append('')
    txt = '\n'.join(out) + '\n'
    (root / 'tables.md').write_text(txt)
    print(txt)


def cmd_cost(a):
    """Stage medians (ms) over the test runs (main rule): descriptor or detection, retrieval, pose or engine, whole
    call; ours: map builds per block (median / max s) and map loads; load average at the start / end of the runs."""
    D = Dm.dataset(a.data)
    root = L.out_root(a.data)
    out = ['| method | descriptor / detection | retrieval | pose / engine | whole call | map builds: count, median / max s '
           '| load average during the runs |', '|---|---|---|---|---|---|---|']
    for m in METHODS:
        ds, loads, builds = [], [], []
        for s in test_seqs(D):
            d = load(root, m, s, 'lc', 'main')
            if d is None:
                continue
            if m == 'ours':                  # rows of blocks 0 and 1 have no map and no times
                d = d[pd.to_numeric(d.get('t_desc'), errors='coerce').notna()]
            ds.append(d)
            z = json.loads((root / 'runs' / m / f'{s}_lc_main.meta.json').read_text())
            loads += [z['load_start'][0], z['load_end'][0]]
            builds += [b['build_s'] for b in (z.get('map_builds') or [])]
        if not ds:
            continue
        d = pd.concat(ds)

        def med(k):
            v = pd.to_numeric(d[k], errors='coerce') if k in d else pd.Series(dtype=float)
            return f'{1e3 * v.median():.1f}' if v.notna().any() else '-'
        b = f"{len(builds)}, {np.median(builds):.1f} / {np.max(builds):.1f}" if builds else '-'
        out.append(f"| {NAMES[m]} | {med('t_desc')} | {med('t_retr')} | {med('t_pose')} | {med('wall_s')} | {b} | "
                   f"{min(loads):.1f}-{max(loads):.1f} |")
    txt = '\n'.join(out) + '\n'
    (root / 'cost.md').write_text(txt)
    print(txt)


def cmd_show(a):
    D = Dm.dataset(a.data)
    root = L.out_root(a.data)
    f = thr_file(root)
    thr = json.loads(f.read_text()).get(a.method, {}).get('threshold') if f.exists() else None
    for s in a.seq.split(','):
        z = summary(D, root, a.method, s, a.rule, thr if a.thr else None)
        if z is None:
            print(s, 'no run')
            continue
        d = z['d']
        bad = d[d['acc'] & (d['te'] > WRONG_M)]
        print(f"{a.method} {s} {a.rule}: queries {z['queries']} (revisits {z['pos']}), f/n/w {z['fnw']}, control "
              f"{z['ctl']}, F1 {z['pr']['f1']:.3f} AP {z['pr']['ap']:.3f} R100 {100 * z['pr']['r100']:.1f}%, err "
              f"{z['err']}, {z['ms']:.1f} ms; wrong scores {np.round(bad['sc'].to_numpy(), 3).tolist()[:10]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['thresholds', 'tables', 'show', 'cost'])
    ap.add_argument('--data', default='kitti')
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--method', default='ours')
    ap.add_argument('--seq', default='07')
    ap.add_argument('--rule', default='main')
    ap.add_argument('--thr', action='store_true', help='show: apply the stored threshold')
    a = ap.parse_args()
    {'thresholds': cmd_thresholds, 'tables': cmd_tables, 'show': cmd_show, 'cost': cmd_cost}[a.cmd](a)


if __name__ == '__main__':
    main()
