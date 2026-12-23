"""Evaluation of EgoNN + SpectralGV (egonn_sgv.py) beside EgoNN: thresholds from the development runs, then the six
car test sets once (docs/baselines_extra.md section 1). The only reader of ground truth besides the map builders.

  sgv_eval.py [--methods egonn,egonn_sgv,egonn_sgvd,egonn_sgvi]

Thresholds (per data set and score): the largest score of a false development answer (beyond 15 m or a control /
negative answer); accept if the score is above it (the rule of eval_kitti.py, lc_eval.py, xs_eval.py). Development:
KITTI global localisation 07, 09, 13, 15, 16, 18 own and control, negatives 03, 04, 10 (KITTI poses for 07 / 09, as
the stored EgoNN threshold); KITTI loop closure 07-18 and 03, 04, 10 with controls; MulRan loop closure Riverside03
with its control; MulRan across sessions Riverside01 -> 03 with its control; NCLT 2012-05-26 and 2012-08-20 with their
controls; Sejong: the MulRan across-sessions value (as the other rows of docs/baseline_scale.md section 5). EgoNN keeps
its stored thresholds (recomputed here as a check). Test tables: u_test_eval.frames / the counting of u_test_eval.table
(forms (a) and (b), control answers, recall at 100% precision over the score); Sejong: the own and control runs of
sejong_eval.frame. Output: OUT/baselines_extra/sgv_eval.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCR = HERE.parent
for s in ('lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'spires_baselines'):
    sys.path.insert(0, str(SCR / s))
import data as Dm  # noqa: E402
import kitti as K  # noqa: E402
import eval_kitti as EK  # noqa: E402
import lc as L  # noqa: E402
import lc_eval as LE  # noqa: E402
import xs as X  # noqa: E402
import xs_eval as XE  # noqa: E402
import u_test_eval as U  # noqa: E402

KB = Dm.MAIN / 'data' / 'work' / 'demos' / 'kitti_baselines'
OUT = Dm.OUT / 'baselines_extra'
WRONG = 15.0
ENTRY_BYTES = 256 * 4 + 128 * 3 * 4 + 128 * 128 * 4      # EgoNN map entry: global, 128 key points and descriptors


def kitti_mode(sem: bool):
    K.POSES = 'semantic' if sem else 'kitti'
    K.OUT = KB / ('sem' if sem else '')
    K.poses.cache_clear()


def bad_max(runs, own_kind):
    v = [r.loc[r['acc'] & ((r['kind'] != own_kind) | (r['te'] > WRONG)), 'sc'] for r in runs]
    v = pd.concat(v) if v else pd.Series(dtype=float)
    return float(v.max()) if len(v) else -np.inf


def dev(bench, m):
    """(threshold, development counts found / near / wrong, control answers) of one method on one data set."""
    if bench == 'kgl':
        kitti_mode(False)
        runs = EK.dev_runs(m)
        thr = bad_max(runs, 'own')
        own = [r for r in runs if r['kind'].iloc[0] == 'own']
        c = pd.concat([EK.classes(r, thr) for r in own])
        ctl = sum(int((EK.classes(r, thr) == 'wrong').sum()) for r in runs if r['kind'].iloc[0] != 'own')
        return thr, EK.fnw(c), ctl, len(c)
    if bench in ('klc', 'mlc'):
        D = Dm.dataset('kitti' if bench == 'klc' else 'mulran')
        root = L.out_root(D.name)
        runs = []
        for s in LE.dev_seqs(D):
            d = LE.load(root, m, s, 'lc', 'main')
            if d is not None:
                runs.append(LE.score_rows(D, d))
            c = LE.control_run(D, root, m, s)
            if c is not None:
                runs.append(LE.score_rows(D, c, 'main') if D.name == 'kitti' else XE.score_rows(D, c))
        own_kind = 'lc'
    else:
        D = Dm.dataset('nclt' if bench == 'nclt' else 'mulran')
        root = X.out_root(D.name)
        runs = []
        for _, s in XE.dev_pairs(D):
            for kind in ('own', 'control'):
                d = XE.load(root, m, s, kind)
                if d is not None:
                    runs.append(XE.score_rows(D, d))
        own_kind = 'lc'
    thr = bad_max(runs, own_kind)
    own = [r for r in runs if r['kind'].iloc[0] == own_kind]
    c = pd.concat([LE.classes(r, thr) for r in own])
    ctl = sum(int((LE.classes(r, thr) == 'wrong').sum()) for r in runs if r['kind'].iloc[0] != own_kind)
    return thr, LE.fnw(c), ctl, len(c)


def sejong_frames(m):
    """Own rows Sejong02 -> Sejong01 and control rows (Sejong02 -> DCC01, every 10th DCC02 -> Sejong01)."""
    from scipy.spatial import cKDTree
    D = Dm.dataset('mulran')
    root = X.out_root('mulran')
    out = []
    tree = cKDTree(D.poses('Sejong01')[D.sampled('Sejong01'), :3, 3])
    for seq, kind, tag, own in (('Sejong02', 'own', '', True), ('Sejong02', 'control', '', False),
                                ('DCC02', 'own', '_ctlSejong01', False)):
        d = XE.load(root, m, seq, kind, tag)
        if d is None:
            continue
        d = XE.score_rows(D, d)
        d['own'], d['R'] = own, 5.0
        d['pos'] = (tree.query(D.poses(seq)[d['frame'].to_numpy(), :3, 3])[0] <= 5.0) if own else False
        out.append(d)
    return out


def test(bench, m, thr):
    fs = sejong_frames(m) if bench == 'sejong' else U.frames(bench, m)
    if not fs:
        return None
    d = pd.concat(fs, ignore_index=True)
    d['sc'] = pd.to_numeric(d['sc'], errors='coerce').fillna(-np.inf)
    acc = d['acc'].to_numpy(bool) & np.isfinite(d['sc'].to_numpy(float))
    if thr is not None:
        acc &= d['sc'].to_numpy(float) > thr
    own = d['own'].to_numpy(bool)
    pos = d['pos'].to_numpy(bool) & own
    te, re, R = d['te'].to_numpy(float), d['re'].to_numpy(float), d['R'].to_numpy(float)
    pose = (te <= 2.0) & (re <= 5.0)
    a = dict(positives=int(pos.sum()), place=int((acc & pos & (te <= R)).sum()), pose=int((acc & pos & pose).sum()),
             answers=int((acc & pos).sum()), wrong=int((acc & pos & (te > R)).sum()))
    b = dict(queries=int(own.sum()), found=int((acc & own & pose).sum()),
             wrong=int((acc & own & (te > WRONG)).sum()), control=int((acc & ~own).sum()), n_control=int((~own).sum()))
    b['near'] = int((acc & own).sum()) - b['found'] - b['wrong']
    sc = d['sc'].to_numpy(float)
    ra = U.r100((te <= R)[pos], (te > R)[pos], sc[pos], int(pos.sum()))
    rb = U.r100(own & pose, (own & (te > WRONG)) | ~own, sc, int(own.sum()))
    t = {}
    for k in ('wall_s', 't_desc', 't_retr', 't_sgv', 't_pose'):
        if k in d:
            v = pd.to_numeric(d.loc[own, k], errors='coerce')
            if v.notna().any():
                t[k] = round(1e3 * float(v.median()), 2)
    ent = pd.to_numeric(d.loc[own, 'map_entries'] if 'map_entries' in d else pd.Series(dtype=float), errors='coerce')
    return dict(a=a, b=b, r100_a=ra, r100_b=rb, time_ms=t,
                recall_all=round(100 * b['found'] / max(b['queries'], 1), 1),
                recall_pos=round(100 * a['pose'] / max(a['positives'], 1), 1),
                map_entries=int(ent.max()) if ent.notna().any() else None)


STORED = {'kgl': KB / 'thresholds.json', 'klc': Dm.OUT / 'kitti_lc' / 'thresholds.json',
          'mlc': Dm.OUT / 'mulran_lc' / 'thresholds.json', 'mxs': Dm.OUT / 'mulran_xs' / 'thresholds.json',
          'nclt': Dm.OUT / 'nclt_xs' / 'thresholds.json', 'sejong': Dm.OUT / 'mulran_xs' / 'thresholds.json'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', default='egonn,egonn_sgv,egonn_sgvd,egonn_sgvi')
    ap.add_argument('--benches', default='kgl,klc,mlc,mxs,nclt,sejong')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / 'sgv_eval.json'
    res = json.loads(f.read_text()) if f.exists() else {}
    for bench in a.benches.split(','):
        for m in a.methods.split(','):
            key = f'{bench}/{m}'
            r = {}
            if bench != 'sejong':
                thr, devc, ctl, nq = dev(bench, m)
                r['dev'] = dict(threshold=thr, found_near_wrong=devc, control_answers=ctl, queries=nq)
            else:
                thr = res.get(f'mxs/{m}', {}).get('dev', {}).get('threshold')
                r['dev'] = dict(threshold=thr, note='MulRan across-sessions value')
            stored = json.loads(STORED[bench].read_text()).get(m, {}).get('threshold') if m == 'egonn' else None
            r['stored_threshold'] = stored
            use = stored if m == 'egonn' else thr
            if bench == 'kgl':
                kitti_mode(True)
            if m == 'egonn' and bench != 'sejong':        # u_test_eval.frames applies the stored threshold itself
                r['test'] = test(bench, m, None)
            else:
                r['test'] = test(bench, m, use)
            r['threshold_used'] = use
            res[key] = r
            print(key, json.dumps(r), flush=True)
            f.write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
