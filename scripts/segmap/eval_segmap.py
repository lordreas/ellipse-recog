"""Evaluation of the SegMap runs (docs/baseline_segmap.md); reads the ground truth. Runs in the repository environment
(main checkout's .venv) with the readers of the stored baselines; the rule, count forms and tables are those of
scripts/unilgl/eval_unilgl.py (imported, with the method name set to SegMap's).

  eval_segmap.py choice --root choice_s1 --root choice_s9   step of the input filter and pose form: top-1 found
                                                            (2 m, 5 deg) on the KITTI stage-1 development queries
  eval_segmap.py devrule                                    threshold by the stored rule per task, found / near / wrong
  eval_segmap.py thresholds                                 written under the method into each task's thresholds.json
  eval_segmap.py freeze --step kitti=1,mulran=1,nclt=1 --pose ransac [--with-thresholds]
  eval_segmap.py sanity                                     KITTI 07: odometry query, ORACLE query, stored rows
  eval_segmap.py tables | perseq                            test tables beside the stored rows (form a, b, c)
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

Dm, EK, K, L, LE, X, XE = EU.Dm, EU.EK, EU.K, EU.L, EU.LE, EU.X, EU.XE
OWN = Dm.OUT.parent / 'segmap'
FROZEN = REPO / 'configs' / 'lidar_benchmarks' / 'segmap_frozen.json'
EU.ROWS.update({'segmap_j10': 'SegMap, 10 joined scans', 'segmap': 'SegMap'})


def use(m):
    EU.M = m
    EU.OWN = OWN


def load_rows(p: Path):
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()]) if p.exists() else None


def cmd_choice(a):
    """KITTI stage-1 development own queries of each choice run: answers, top-1 found (2 m, 5 deg) without a
    threshold with the RANSAC pose (est) and the least-squares pose on the RANSAC inliers (est_alt), wrong (> 15 m)."""
    res = {}
    for root in a.root:
        tot = dict(queries=0, answers=0, found_ransac=0, found_ls=0, wrong=0)
        for s in K.DEV:
            p = OWN / root / K.OUT.relative_to(Dm.OUT.parent) / 'runs' / a.method / f'{s}_own.jsonl'
            d = load_rows(p)
            if d is None:
                continue
            e = EK.score_rows(d)
            alt = d.copy()
            alt['est'] = alt['est_alt']
            e2 = EK.score_rows(alt)
            tot['queries'] += len(d)
            tot['answers'] += int(d['est'].notna().sum())
            tot['found_ransac'] += int((e['est'].notna() & (e['te'] <= 2) & (e['re'] <= 5)).sum())
            tot['found_ls'] += int((e2['est'].notna() & (e2['te'] <= 2) & (e2['re'] <= 5)).sum())
            tot['wrong'] += int((e['est'].notna() & (e['te'] > 15)).sum())
        res[root] = tot
        print(root, tot, flush=True)
    (OWN / 'choice.json').write_text(json.dumps(res, indent=1))


def cmd_devrule(a):
    use(a.method)
    res = {}
    for task in ('kgl', 'klc', 'mlc', 'mxs', 'nclt'):
        runs = EU.dev_runs(task)
        if runs:
            res[task] = EU.rule(runs, 'score')
            print(task, json.dumps(res[task]), flush=True)
    (OWN / f'devrule_{a.method}.json').write_text(json.dumps(res, indent=1, default=float))


def cmd_thresholds(a):
    use(a.method)
    EU.cmd_thresholds(a)


def cmd_freeze(a):
    sys.path.insert(0, str(HERE))
    import hashlib
    fz = FROZEN if a.method == 'segmap_j10' else FROZEN.with_name(f'{a.method}_frozen.json')
    z = json.loads(fz.read_text()) if fz.exists() else {}
    w = Path('/home/leonard/git/ellipse-recog/data/work/envs/segmap/weights/segmap')
    z.update(method=a.method, code='github.com/ethz-asl/segmap@7b9b2581cdf2de92e29df8c8ea7fcb6909acf617',
             weights={f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in sorted(w.glob('*'))},
             score='size of the largest geometrically consistent cluster')
    if a.step:
        z['step'] = {k: int(v) for k, v in (kv.split('=') for kv in a.step.split(','))}
    if a.pose:
        z['pose'] = a.pose
    f = OWN / f'thresholds_{a.method}.json'
    if a.with_thresholds and f.exists():
        z['thresholds'] = {k: (v or {}).get('threshold') for k, v in json.loads(f.read_text()).items()}
    z['written'] = datetime.date.today().isoformat()
    fz.write_text(json.dumps(z, indent=1) + '\n')
    print(fz.read_text(), flush=True)


def cmd_sanity(a):
    """KITTI 07 (development), stage-1 form: recall@1 at 5 m (cand[0]), success (top-1 within 2 m and 5 deg) over the
    queries with a map frame within 5 m, found over all, median error; SegMap with the odometry query (the row), with
    the ORACLE query (ground-truth joining), and the stored UniLGL rows."""
    seq = '07'
    S = K.poses(seq, 'semantic')
    mf = K.map_frames(seq)
    from scipy.spatial import cKDTree
    tree = cKDTree(S[mf, :3, 3])
    files = {'SegMap, 10 joined scans (odometry)': K.OUT / 'runs' / a.method / f'{seq}_own.jsonl',
             'SegMap, ORACLE query (joined with the ground truth)': OWN / 'oracle' / K.OUT.relative_to(Dm.OUT.parent)
             / 'runs' / a.method / f'{seq}_own.jsonl',
             'UniLGL, 10 joined scans (stored row)': K.OUT / 'runs' / 'unilgl_j10' / f'{seq}_own.jsonl',
             'UniLGL, single scan (stored row)': K.OUT / 'runs' / 'unilgl' / f'{seq}_own.jsonl'}
    res = {}
    for name, f in files.items():
        d = load_rows(f)
        if d is None:
            continue
        te, re_, pos, r1 = [], [], [], []
        for _, r in d.iterrows():
            Tg = S[r['frame']]
            pos.append(tree.query(Tg[:3, 3])[0] <= 5.0)
            c = r.get('cand') or []
            r1.append(bool(c) and np.linalg.norm(S[c[0], :3, 3] - Tg[:3, 3]) <= 5.0)
            if r.get('est') is None or (isinstance(r.get('est'), float) and np.isnan(r['est'])):
                te.append(np.inf)
                re_.append(np.inf)
                continue
            T = np.asarray(r['est']).reshape(4, 4)
            te.append(float(np.linalg.norm(T[:3, 3] - Tg[:3, 3])))
            re_.append(LE.rot_deg(T[:3, :3].T @ Tg[:3, :3]))
        te, re_, pos, r1 = map(np.asarray, (te, re_, pos, r1))
        found = (te <= 2.0) & (re_ <= 5.0)
        res[name] = dict(queries=len(d), positives=int(pos.sum()), recall1=round(100 * float(r1[pos].mean()), 1),
                         success=round(100 * float(found[pos].mean()), 1), found_all=int(found.sum()),
                         answers=int(np.isfinite(te).sum()), wrong=int((te > 15).sum() - (~np.isfinite(te)).sum()),
                         median_err_m=round(float(np.median(te[found])), 2) if found.any() else None,
                         median_err_deg=round(float(np.median(re_[found])), 2) if found.any() else None)
        print(name, res[name], flush=True)
    (OWN / 'sanity_07.json').write_text(json.dumps(res, indent=1))


def cmd_tables(a):
    use(a.method)
    a.tag = a.tag or f'_{a.method}'
    EU.cmd_tables(a)
    res = json.loads((OWN / f'tables{a.tag}.json').read_text())
    if all(f'{b}/{a.method}' in res for b in EU.SETS):
        cb = [[res[f'{b}/{a.method}']['b'][k] for k in ('found', 'near', 'wrong', 'control')] for b in EU.SETS]
        (OWN / f'counts_b_{a.method}.json').write_text(json.dumps(cb))


def cmd_perseq(a):
    use(a.method)
    EU.cmd_perseq(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['choice', 'devrule', 'thresholds', 'freeze', 'sanity', 'tables', 'perseq'])
    ap.add_argument('--method', default='segmap_j10')
    ap.add_argument('--root', action='append', default=[])
    ap.add_argument('--step', default='')
    ap.add_argument('--pose', default='')
    ap.add_argument('--with-thresholds', action='store_true')
    ap.add_argument('--methods', default='ours_ufa,ours_uf,bevplace,unilgl,unilgl_j10,segmap_j10')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    {'choice': cmd_choice, 'devrule': cmd_devrule, 'thresholds': cmd_thresholds, 'freeze': cmd_freeze,
     'sanity': cmd_sanity, 'tables': cmd_tables, 'perseq': cmd_perseq}[a.cmd](a)


if __name__ == '__main__':
    main()
