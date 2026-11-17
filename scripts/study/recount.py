"""Count at the refined pose (offline study): does a decision on the count after the final fit find more?

Observation (2026-11-17, night; scripts/study/shift_contrast.py): the engine counts the object matches of a group
at its pooled pose and then refits the pose on the counted matches. At the refitted pose the same query often
matches far more objects (examples of correct freeway answers: 28 -> 80, 50 -> 92, 23 -> 58), so the decision
reads a count that is lower than the evidence at the answer.

Test, per query and per stored group (up to 8): start at the stored final pose; count the unique matches within
the count radius (rule of gpu/vote_ops.match_objects); then ``--passes`` times: fit the pose (6 DoF, as the engine's final fit) on
the matches, count again. Decisions on the stored count (reference) and on the recounts:
  line      count >= 24 + 0.13 N (the line was fitted to the stored counts, so this is information only)
  nfa       decision without a line (core/decision.decide_nfa; chance table, map-view floor)
  nfa_local the same with the local term (counts at the 32 shifted poses of the top group's pose)
Inputs: stored groups of a kernel run (debug files; yaw as float16, so 0.06 deg), the query objects from the
object cache, the map objects. The truth is read for the evaluation only.

    env -u PYTHONPATH OMP_NUM_THREADS=4 uv run python scripts/study/recount.py scale-k-fw-tri-k-noline --split freeway
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts' / 'study'))


def matches(tree: cKDTree, p: np.ndarray, radius: float):
    """Unique matches per pose. p (G, N, 3). Returns per pose (query index, map index): every query object takes
    its nearest map object within the radius, a map object keeps its closest query object."""
    G, N = p.shape[:2]
    d, i = tree.query(p.reshape(-1, 3), distance_upper_bound=radius, workers=4)
    d, i = d.reshape(G, N), i.reshape(G, N)
    out = []
    for g in range(G):
        ok = np.nonzero(np.isfinite(d[g]))[0]
        if not len(ok):
            out.append((ok, ok))
            continue
        o = ok[np.lexsort((d[g, ok], i[g, ok]))]              # by map object, closest first
        first = np.r_[True, i[g, o[1:]] != i[g, o[:-1]]]
        out.append((o[first], i[g, o[first]]))
    return out


def fit_rigid(q: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Rotation and translation that map q onto m (least squares, 6 DoF as the engine's final fit)."""
    cq, cm = q.mean(0), m.mean(0)
    U, _, Vt = np.linalg.svd((m - cm).T @ (q - cq))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    T = np.eye(4)
    T[:3, :3] = U @ D @ Vt
    T[:3, 3] = cm - T[:3, :3] @ cq
    return T


def apply(T: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ T[:3, :3].T + T[:3, 3]


def main():
    from shift_contrast import find_objects, yaw_pose
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core.decision import NFA_SHIFTS, chance_at, decide_nfa
    from ellipse_recog.eval.runner import load_results
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--split', default='freeway')
    ap.add_argument('--radius', type=float, default=0.8)
    ap.add_argument('--passes', type=int, default=2)
    a = ap.parse_args()
    W = work_root()
    lm = LandmarkMap.load(W / 'maps' / a.split / 'ours-681279b46ff1' / 'landmarks.npz')
    z = np.load(W / 'demos' / 'scale' / 'kernels' / 'chance' / f'{a.split}-ours-681279b46ff1-r{a.radius}.npz')
    table = dict(key=z['key'], p=z['p'], cell=float(z['cell']), origin=z['origin'], default=float(z['default']))
    views = len(boreas_views(lm))
    xm = lm.xyz.astype(np.float64)
    tree = cKDTree(xm)
    caches = sorted((W / 'landmarks').glob('objects-*'))
    out = W / 'demos' / 'vote_study'
    sh3 = np.concatenate([NFA_SHIFTS, np.zeros((len(NFA_SHIFTS), 1))], 1)
    levels = ['stored'] + [f'pass{k}' for k in range(a.passes + 1)]
    for run in a.runs:
        run_dir = W / 'runs' / run
        df = load_results(run_dir)
        rows = []
        for r in df.itertuples():
            z = np.load(run_dir / 'debug' / r.method / f'{r.uid}.npz')
            row = dict(run=run, uid=r.uid, set=r.set)
            if 'group_count' not in z.files or not len(z['group_count']) or z['group_count'].max() <= 0:
                rows.append(row)
                continue
            cnt0, vts = z['group_count'].astype(int), z['group_votes'].astype(float)
            t0 = z['group_t_cm'].astype(np.float64) / 100.0
            n, H = int(z['n']), int(z['vote_total'])
            G = len(cnt0)
            gt = np.asarray(r.gt, float).reshape(4, 4)
            x = find_objects(caches, r.uid, z['q_landmarks'])
            T = [yaw_pose(t0[g], float(z['group_yaw'][g])) for g in range(G)]
            if r.est is not None:
                E = np.asarray(r.est, float).reshape(4, 4)
                g = int(np.argmin(np.linalg.norm(t0 - E[:3, 3], axis=1)))
                if np.linalg.norm(t0[g] - E[:3, 3]) < 0.05:
                    T[g] = E                                                    # the stored answer is exact
            live = cnt0 > 0
            counts = {'stored': cnt0.copy()}
            poses = {'stored': list(T)}
            for k in range(a.passes + 1):
                mt = matches(tree, np.stack([apply(Tg, x) for Tg in T]), a.radius)
                counts[f'pass{k}'] = np.array([len(q) if live[g] else 0 for g, (q, _) in enumerate(mt)])
                poses[f'pass{k}'] = list(T)
                if k < a.passes:
                    T = [fit_rigid(x[q], xm[m]) if len(q) >= 6 else Tg for Tg, (q, m) in zip(T, mt)]
            row.update(n=n, H=H)
            for lv in levels:
                c, P = counts[lv], poses[lv]
                tp = np.stack([Tg[:3, 3] for Tg in P])
                top = int(np.lexsort((-vts, -c))[0])
                Tt = P[top]
                dT = np.linalg.inv(gt) @ Tt
                te = float(np.linalg.norm(Tt[:3, 3] - gt[:3, 3]))
                re = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
                pt = chance_at(table, tp[top])
                best, _, det = decide_nfa(c, vts, tp, n, H, pt, None, min_tests=views)
                shc = None
                if c[top] > 0:
                    p0 = apply(Tt, x)
                    shc = np.array([len(q) for q, _ in matches(tree, p0[None] + sh3[:, None], a.radius)])
                bestl, _, detl = decide_nfa(c, vts, tp, n, H, pt, None, min_tests=views, shift_counts=shc)
                row.update({f'{lv}_count': int(c[top]), f'{lv}_far': det['count_far'], f'{lv}_te': te, f'{lv}_re': re,
                            f'{lv}_line': bool(c[top] >= 24 + 0.13 * n), f'{lv}_nfa': best is not None,
                            f'{lv}_nfa_local': bestl is not None, f'{lv}_lnfa': det['log10_nfa'],
                            f'{lv}_shift_max': int(shc.max()) if shc is not None else 0})
            rows.append(row)
        d = pd.DataFrame(rows)
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / f'recount_{run}.csv', index=False)
        print(f'== {run} ({len(d)} queries): right / near / wrong per set (right: 2 m, 5 deg; wrong: beyond 15 m)')
        tab = {}
        for lv in levels:
            right = (d[f'{lv}_te'] <= 2) & (d[f'{lv}_re'] <= 5)
            wrong = d[f'{lv}_te'] > 15
            for rule in ('line', 'nfa', 'nfa_local'):
                k = d[f'{lv}_{rule}'].fillna(False).astype(bool)
                tab[f'{lv} {rule}'] = {s: f'{int((k & right)[d.set == s].sum())} / {int((k & ~right & ~wrong)[d.set == s].sum())}'
                                          f' / {int((k & wrong)[d.set == s].sum())}' for s in sorted(d.set.unique())}
        print(pd.DataFrame(tab).T.to_string())
        ok = d['stored_count'].notna()
        print('count of the top group, median: ' + ', '.join(f'{lv} {d.loc[ok, f"{lv}_count"].median():.0f}' for lv in levels))


if __name__ == '__main__':
    main()
