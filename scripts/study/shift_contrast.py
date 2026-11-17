"""Chance rate measured at the answer: the query placed at shifted poses around the top group (offline study).

Reason (2026-11-17, run scale-k-fw-tri-k-cap4m, FC query 4f2b5e4efc7b677e): a dense band of map objects along
the road matches 40-52 of 178 query objects at every pose that is aligned with the band. The chance table of the
map (random rotations and shifts) gives p = 0.11 there, so the bound of the decision without a line holds for a
count of 49, and the answer is 3.2 km off. The other vote groups do not show it (best far count 15), because the
shifted poses get no votes.

Test: for the top group of every query, count the unique object matches (count radius, rule of
gpu/vote_ops.match_objects) at ``SHIFTS`` poses with the same heading, moved by 6 to 18 m in x and y. Variants of
the decision without a line, all with the same eps and ratio (no new threshold):
  table       p from the chance table (the rule in the engine)
  local_mean  p = max(table, mean share of matched objects at the shifted poses)
  local_max   p = max(table, largest share at a shifted pose)
  local_sum   bound of table plus one test per shifted pose with its own measured rate:
              H P(Bin(n, p table) >= k) + sum over the shifted poses of P(Bin(n, c_s / n) >= k) < eps
The variants can only refuse answers of ``table``. Inputs per query: the stored groups of the run (debug files),
the query objects from the object cache, the map objects. The truth is read for the evaluation only.

    env -u PYTHONPATH OMP_NUM_THREADS=4 uv run python scripts/study/shift_contrast.py scale-k-fw-tri-k-noline --split freeway
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import bdtrc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

RADII = (6.0, 10.0, 14.0, 18.0)          # beyond the 5 m of the ratio rule, inside the 20 m of the chance table
DIRS = 8


def shifts() -> np.ndarray:
    """(32, 2) horizontal shifts: 8 directions on each ring, every second ring turned by half a step."""
    out = []
    for k, r in enumerate(RADII):
        a = (np.arange(DIRS) + 0.5 * (k % 2)) * 2 * np.pi / DIRS
        out.append(r * np.stack([np.cos(a), np.sin(a)], 1))
    return np.concatenate(out)


SHIFTS = shifts()


def unique_count(tree: cKDTree, p: np.ndarray, radius: float, groups: int) -> np.ndarray:
    """Unique matches per pose: p (groups, N, 3). Every query object takes its nearest map object within the
    radius; a map object counts once."""
    d, i = tree.query(p.reshape(-1, 3), distance_upper_bound=radius, workers=4)
    ok = np.isfinite(d).reshape(groups, -1)
    i = i.reshape(groups, -1)
    return np.array([len(np.unique(i[g][ok[g]])) for g in range(groups)])


def yaw_pose(t: np.ndarray, yaw: float) -> np.ndarray:
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = t
    return T


def find_objects(caches: list[Path], uid: str, q16: np.ndarray) -> np.ndarray:
    """Query objects of the run from the object caches: the cache whose objects equal the stored float16 copy."""
    for c in caches:
        p = c / uid[:2] / f'{uid}.npz'
        if not p.exists():
            continue
        x = np.load(p)['xyz'].astype(np.float64)
        if x.shape == q16.shape and np.abs(x - q16).max() < 0.1:
            return x
    return q16.astype(np.float64)


def main():
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core.decision import chance_at, decide_nfa
    from ellipse_recog.eval.runner import load_results
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--split', default='freeway')
    ap.add_argument('--radius', type=float, default=0.8)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    W = work_root()
    lm = LandmarkMap.load(W / 'maps' / a.split / 'ours-681279b46ff1' / 'landmarks.npz')
    z = np.load(W / 'demos' / 'scale' / 'kernels' / 'chance' / f'{a.split}-ours-681279b46ff1-r{a.radius}.npz')
    table = dict(key=z['key'], p=z['p'], cell=float(z['cell']), origin=z['origin'], default=float(z['default']))
    views = len(boreas_views(lm))
    tree = cKDTree(lm.xyz.astype(np.float64))
    caches = sorted((W / 'landmarks').glob('objects-*'))
    out = Path(a.out) if a.out else W / 'demos' / 'vote_study'
    for run in a.runs:
        run_dir = W / 'runs' / run
        df = load_results(run_dir)
        rows = []
        for r in df.itertuples():
            z = np.load(run_dir / 'debug' / r.method / f'{r.uid}.npz')
            row = dict(run=run, uid=r.uid, set=r.set, n=0, count=0)
            if 'group_count' not in z.files or not len(z['group_count']) or z['group_count'].max() <= 0:
                rows.append(row)
                continue
            cnt, vts = z['group_count'].astype(int), z['group_votes'].astype(float)
            t = z['group_t_cm'].astype(np.float64) / 100.0
            n, H = int(z['n']), int(z['vote_total'])
            top = int(np.lexsort((-vts, -cnt))[0])
            T = yaw_pose(t[top], float(z['group_yaw'][top]))
            gt = np.asarray(r.gt, float).reshape(4, 4)
            if r.est is not None and np.linalg.norm(np.asarray(r.est, float).reshape(4, 4)[:3, 3] - t[top]) < 0.05:
                T = np.asarray(r.est, float).reshape(4, 4)                  # the stored answer is exact
            x = find_objects(caches, r.uid, z['q_landmarks'])
            p0 = x @ T[:3, :3].T + T[:3, 3]
            P = np.concatenate([p0[None], p0[None] + np.concatenate([SHIFTS, np.zeros((len(SHIFTS), 1))], 1)[:, None]])
            c = unique_count(tree, P, a.radius, len(P))
            sh = c[1:]
            pt = chance_at(table, t[top])
            dT = np.linalg.inv(gt) @ T
            te = float(np.linalg.norm(T[:3, 3] - gt[:3, 3]))
            re = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
            row.update(n=n, H=H, count=int(cnt[top]), votes=float(vts[top]), recount=int(c[0]), p_table=pt,
                       shift_mean=float(sh.mean()), shift_max=int(sh.max()), shift_p90=float(np.percentile(sh, 90)),
                       te=te, re=re, line=bool(r.status == 'ok'))
            for name, p in [('table', pt), ('local_mean', max(pt, sh.mean() / n)), ('local_max', max(pt, sh.max() / n))]:
                best, score, det = decide_nfa(cnt, vts, t, n, H, p, None, min_tests=views)
                row[name] = best is not None
                row[f'{name}_lnfa'] = det['log10_nfa']
            row['count_far'] = det['count_far']
            best, score, det = decide_nfa(cnt, vts, t, n, H, pt, None, min_tests=views)
            k = int(cnt[top])
            extra = float(bdtrc(k - 1, n, np.clip(sh / n, 1e-4, 1 - 1e-9)).sum())
            row['local_sum_lnfa'] = float(np.log10(10.0 ** min(det['log10_nfa'], 300) + extra + 1e-300))
            row['local_sum'] = bool(det['ratio_ok'] and row['local_sum_lnfa'] < np.log10(0.01))
            rows.append(row)
        d = pd.DataFrame(rows)
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / f'shift_contrast_{run}.csv', index=False)
        d['right'] = (d['te'] <= 2) & (d['re'] <= 5)
        d['wrong'] = d['te'] > 15
        print(f'== {run} ({len(d)} queries, map views {views})')
        tab = []
        for s, g in d.groupby('set'):
            rec = dict(set=s, n=len(g))
            for name in ('table', 'local_mean', 'local_max', 'local_sum'):
                k = g[name].fillna(False).astype(bool)
                rec[f'{name}_right'] = int((k & g['right']).sum())
                rec[f'{name}_near'] = int((k & ~g['right'] & ~g['wrong']).sum())
                rec[f'{name}_wrong'] = int((k & g['wrong']).sum())
            tab.append(rec)
        print(pd.DataFrame(tab).set_index('set').T.to_string())
        k = d['table'].fillna(False).astype(bool)
        for name, sel in [('right answers', k & d['right']), ('wrong answers', k & d['wrong'])]:
            g = d[sel]
            if len(g):
                q = [5, 50, 95]
                print(f'{name} of table ({len(g)}): count / n {np.round(np.percentile(g["count"] / g["n"], q), 3)}, '
                      f'shift mean / n {np.round(np.percentile(g["shift_mean"] / g["n"], q), 3)}, '
                      f'shift max / count {np.round(np.percentile(g["shift_max"] / g["count"], q), 2)}, '
                      f'p table {np.round(np.percentile(g["p_table"], q), 3)}')


if __name__ == '__main__':
    main()
