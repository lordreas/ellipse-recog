"""Evaluation of the MapClosures runs (docs/baseline_mapclosures.md); reads the ground truth. Runs in the repository
environment (main checkout's .venv) with the readers of the stored baselines: the rule, count forms and tables of
scripts/unilgl/eval_unilgl.py (imported, the method name set to MapClosures').

  eval_mc.py devrule --method M        threshold B per task by the stored rule (the largest inlier count of a false
                                       answer on development: wrong place beyond 15 m, control or negative answer;
                                       accept above it); found / near / wrong at B and at A (more than 5 inliers)
  eval_mc.py thresholds --method M     B written under M into each task's thresholds.json (other keys untouched)
  eval_mc.py freeze --method M         configs/lidar_benchmarks/<M>_frozen.json (A, B, code, values); commit before test
  eval_mc.py tables --method M         test tables at A and at B beside the stored rows (forms a, b, c), R100
  eval_mc.py perseq --method M         per test sequence at B, and the answers without a threshold
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'unilgl'))
import eval_unilgl as EU  # noqa: E402
import u_test_eval as UT  # noqa: E402

Dm, LE = EU.Dm, EU.LE
OWN = Dm.OUT.parent / 'mapclosures'
METHODS = ('mapclosures_native', 'mapclosures_same')
UT.BASE = tuple(UT.BASE) + METHODS                      # the KITTI stage-1 reader applies the threshold of BASE only
INLIERS_A = 5                                           # published rule: a closure if inliers > 5 (pipeline.py)
EU.ROWS.update({'mapclosures_native': 'MapClosures, native', 'mapclosures_same': 'MapClosures, same data as ours',
                'segmap_native': 'SegMap, native', 'segmap_same': 'SegMap, same data'})
TASKS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt')


def use(m):
    EU.M = m
    EU.OWN = OWN


def at(runs, thr):
    """found / near / wrong of the own queries and control answers at an accept rule score > thr."""
    c = pd.concat([cl(EU.with_score(d, 'score'), thr) for k, d, cl in runs if k == 'own'])
    ctl = sum(int((cl(EU.with_score(d, 'score'), thr) == 'wrong').sum()) for k, d, cl in runs if k != 'own')
    return dict(found=int((c == 'found').sum()), near=int((c == 'near').sum()), wrong=int((c == 'wrong').sum()),
                control=ctl, queries=int(len(c)))


def cmd_devrule(a):
    use(a.method)
    res = {}
    for task in TASKS:
        runs = EU.dev_runs(task)
        if not runs:
            print(task, 'no development runs', flush=True)
            continue
        b = EU.rule(runs, 'score')
        res[task] = dict(B=b, A=dict(threshold=INLIERS_A, **at(runs, INLIERS_A)))
        print(task, json.dumps(res[task], default=float), flush=True)
    OWN.mkdir(parents=True, exist_ok=True)
    (OWN / f'devrule_{a.method}.json').write_text(json.dumps(res, indent=1, default=float))


def cmd_thresholds(a):
    use(a.method)
    EU.cmd_thresholds(a)


def cmd_freeze(a):
    f = OWN / f'thresholds_{a.method}.json'
    t = json.loads(f.read_text())
    z = dict(method=a.method, written=datetime.date.today().isoformat(),
             code='github.com/PRBonn/MapClosures v2.2.0 (95920fa549326a9a04a5b1efc4441e5071a5b835), PyPI map_closures 2.2.0',
             values=dict(density_map_resolution=0.5, density_threshold=0.05, hamming_distance_threshold=50,
                         inliers_threshold=INLIERS_A, max_range_m=100.0, local_map_travel_m=100.0, voxel_m=0.5,
                         max_points_per_voxel=20, orb_features=500, self_similarity_bits=35,
                         ransac_inlier_pixels=3.0),
             score='RANSAC inliers of the best reference local map',
             threshold_A=INLIERS_A, thresholds_B={k: (v or {}).get('threshold') for k, v in t.items()})
    out = REPO / 'configs' / 'lidar_benchmarks' / f'{a.method}_frozen.json'
    out.write_text(json.dumps(z, indent=1, default=float) + '\n')
    print(out.read_text(), flush=True)


BENCH_DATA = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt', 'sejong': 'mulran',
              'helipr': 'helipr'}


def planar(bench, d):
    """Planar reading (evaluator only): the answer's error in the truth frame of the query, counted as horizontal
    distance and yaw (te = |dx, dy|, re = |dyaw|); height, roll and pitch of the answer are ignored, as the method
    estimates x, y and yaw (its roll, pitch and height come from the two ground fits). Rows without a finite te
    (no answer; control rows) are left as they are."""
    D = Dm.dataset(BENCH_DATA[bench])
    d = d.copy()
    if 'est' not in d:                     # Sejong reader: the answers from the stored own rows (query Sejong02)
        f = Dm.OUT / 'mulran_xs' / 'runs' / d.attrs['method'] / 'Sejong02_own.jsonl'
        est = {int(x['frame']): x['est'] for x in map(json.loads, f.read_text().splitlines())}
        d['est'] = [est.get(int(fr)) if (o and q == 'Sejong02') else None
                    for fr, o, q in zip(d['frame'], d['own'], d['seq'])]
    te, re = d['te'].to_numpy(float).copy(), d['re'].to_numpy(float).copy()
    P = {}
    for k, r in enumerate(d.itertuples()):
        if not (bool(r.own) and np.isfinite(te[k]) and r.est is not None):
            continue
        if r.seq not in P:
            P[r.seq] = D.poses(r.seq)
        G = P[r.seq][int(r.frame)]
        T = np.asarray(r.est, float).reshape(4, 4)
        dl = np.linalg.inv(G) @ T
        te[k] = float(np.hypot(dl[0, 3], dl[1, 3]))
        re[k] = float(abs(np.degrees(np.arctan2(dl[1, 0], dl[0, 0]))))
    d['te'], d['re'] = te, re
    return d


def frame_at(bench, m, rule):
    if rule.endswith('p'):
        d = frame_at(bench, m, rule[:-1])
        if d is not None:
            d.attrs['method'] = m
        return None if d is None else planar(bench, d)
    """Stored-layout frame of a method; rule 'B' = the frozen per-task threshold (thresholds.json), 'A' = more than 5
    inliers, 'none' = every answer."""
    d = EU.frame(bench, m)
    if d is None:
        return None
    if rule in ('A', 'none') and m in METHODS:
        te = d['te'].to_numpy(float)
        sc = d['sc'].to_numpy(float)
        has = np.isfinite(te) & np.isfinite(sc)
        d = d.copy()
        d['acc'] = has & (sc > INLIERS_A) if rule == 'A' else has
    return d


def cmd_tables(a):
    import map_null as MN
    res = {}
    for bench in EU.SETS:
        for m in a.methods.split(','):
            for rule in (('B', 'A', 'Bp', 'Ap') if m in METHODS else ('B',)):
                try:
                    d = frame_at(bench, m, rule)
                except Exception as e:                                       # noqa: BLE001
                    print(bench, m, 'no rows:', type(e).__name__, str(e)[:100], flush=True)
                    continue
                if d is None or not d['own'].any():
                    print(bench, m, 'no rows', flush=True)
                    continue
                r = MN.test_table(d, d['acc'].to_numpy(bool), d['sc'].to_numpy(float))
                r['c'] = EU.overlap_form(bench, d)
                w = pd.to_numeric(d.loc[d['own'], 'wall_s'], errors='coerce') if 'wall_s' in d else pd.Series(dtype=float)
                r['ms_bulk_median'] = round(1e3 * float(w.median()), 1) if w.notna().any() else None
                if m in METHODS:
                    r['revisits'] = revisit_recall(d)
                key = f'{bench}/{m}' + ('' if rule == 'B' else f'@{rule}')
                res[key] = r
                print(key, json.dumps(r, default=float), flush=True)
    OWN.mkdir(parents=True, exist_ok=True)
    tag = a.tag or '_mc'
    (OWN / f'tables{tag}.json').write_text(json.dumps(res, indent=1, default=float))
    rows = []
    for m in a.methods.split(','):
        rows.append(m)
        if m in METHODS:
            rows += [f'{m}@A', f'{m}@Bp', f'{m}@Ap']
    md = EU.markdown({k: v for k, v in res.items()}, rows)
    (OWN / f'tables{tag}.md').write_text(md)
    print(md, flush=True)


def revisit_recall(d):
    """Found over the own queries with a map entry within R (form (a) positives), at the frame's decision."""
    own = d['own'].to_numpy(bool)
    pos = d['pos'].to_numpy(bool) & own
    te, re = d['te'].to_numpy(float), d['re'].to_numpy(float)
    found = d['acc'].to_numpy(bool) & (te <= 2.0) & (re <= 5.0)
    return dict(positives=int(pos.sum()), found_pos=int((found & pos).sum()),
                recall_pos=round(100.0 * float((found & pos).sum()) / max(int(pos.sum()), 1), 1),
                recall_all=round(100.0 * float((found & own).sum()) / max(int(own.sum()), 1), 1))


def cmd_perseq(a):
    use(a.method)
    EU.cmd_perseq(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['devrule', 'thresholds', 'freeze', 'tables', 'perseq'])
    ap.add_argument('--method', default='mapclosures_native')
    ap.add_argument('--methods', default='ours_ufa,ours_uf,bevplace,segmap_native,segmap_same,mapclosures_native,'
                                         'mapclosures_same')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    {'devrule': cmd_devrule, 'thresholds': cmd_thresholds, 'freeze': cmd_freeze, 'tables': cmd_tables,
     'perseq': cmd_perseq}[a.cmd](a)


if __name__ == '__main__':
    main()
