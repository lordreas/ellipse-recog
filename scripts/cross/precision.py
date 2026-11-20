"""Float32 positions of the match count at large maps (docs/cross_dataset.md, step B).

The count of the kernels (``group_solve``, ``group_solve3``, ``v3`` member count, ``shift_counts``; the CPU twin in
``cpu/engine.object_grid``) works in float32 on positions relative to the map centre: ox = float32(x_map - c),
px = float32(R x + (t - c)), d2 = |ox - px|^2 <= r^2 (r = 0.8 m), nearest map object per query object, every map object
once. In a joint map a place lies far from the centre c (the mean of all map objects): the float32 spacing at D km is
2^(floor(log2 D) - 23), 2 mm at 30 km, 16 mm at 250 km, 31 mm at 500 km.

This script measures the effect offline: for every answered query of an own-map run it recounts the matches at the
answer pose with the positions rounded as the kernels round them when the centre lies D away (D = 0, 30, 125, 250,
500, 1000 km, direction fixed per query), and reports how many counts change and by how much. D = 0 is the float64
count of the same rule (the reference of the comparison).

    env -u PYTHONPATH uv run python scripts/cross/precision.py --runs cross-own-gs:gs-val cross-own-fw:fw --every 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.cross import data as D  # noqa: E402
from ellipse_recog.landmarks.map import LandmarkMap  # noqa: E402

R_COUNT = 0.8


def count(xm_rel: np.ndarray, tree: cKDTree, p_rel: np.ndarray, f32: bool) -> int:
    """The kernels' count rule on positions relative to a centre: nearest map object within r (3D), unique."""
    if f32:
        p = p_rel.astype(np.float32)
        cand = tree.query_ball_point(p.astype(np.float64), R_COUNT + 0.1)
        best = {}
        for i, js in enumerate(cand):
            if not js:
                continue
            js = np.asarray(js)
            d = (xm_rel[js].astype(np.float32) - p[i]).astype(np.float32)
            d2 = (d[:, 0] * d[:, 0] + d[:, 2] * d[:, 2]) + d[:, 1] * d[:, 1]
            ok = d2 <= np.float32(R_COUNT * R_COUNT)
            if ok.any():
                k = int(np.argmin(np.where(ok, d2, np.inf)))
                best[i] = int(js[k])
        return len(set(best.values()))
    d, j = tree.query(p_rel, distance_upper_bound=R_COUNT)
    return len(set(j[np.isfinite(d)].tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='run:pack')
    ap.add_argument('--method', default='v3_quat_nb_q')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--dist-km', nargs='*', type=float, default=[30, 125, 250, 500, 1000])
    ap.add_argument('--out', default='precision.csv')
    a = ap.parse_args()
    rows = []
    for spec in a.runs:
        run, pack = spec.split(':')
        P = D.Pack.load(pack)
        idx = {u: i for i, u in enumerate(P.uid)}
        res = [json.loads(line) for line in (work_root() / 'runs' / run / 'results' / pack / f'{a.method}.jsonl')
               .read_text().splitlines() if line.strip()]
        res = [r for r in res if r['est'] is not None][::a.every]
        lm = LandmarkMap.load(D.MAPS[D.DATASETS[pack].map] / 'landmarks.npz')
        xm = np.asarray(lm.xyz, np.float64)
        rng = np.random.default_rng(0)
        for r in res:
            i = idx[r['uid']]
            T = np.asarray(r['est']).reshape(4, 4)
            L = np.eye(4)
            L[:3, :3] = P.R_in[i]
            Tin = T @ np.linalg.inv(L)                       # input frame -> map (the method's answer)
            q = np.asarray(P.landmarks(i), np.float64) @ Tin[:3, :3].T + Tin[:3, 3]
            near = np.flatnonzero(np.linalg.norm(xm[:, :2] - Tin[:2, 3], axis=1) < 150.0)
            a_ = rng.uniform(0, 2 * np.pi)
            u = np.array([np.cos(a_), np.sin(a_), 0.0])
            row = dict(run=run, pack=pack, uid=r['uid'], cls=r['cls'], count_run=r.get('top_count'))
            for dk in [0.0] + list(a.dist_km):
                c = Tin[:3, 3] - dk * 1000.0 * u              # the centre lies D away from the place
                xm_rel = xm[near] - c
                tree = cKDTree(xm_rel)
                row[f'c{dk:g}'] = count(xm_rel.astype(np.float32).astype(np.float64) if dk else xm_rel, tree,
                                        q - c, f32=dk > 0)
            rows.append(row)
    import pandas as pd
    d = pd.DataFrame(rows)
    out = D.CROSS / 'tables' / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f'{len(d)} answered queries; count at the answer pose, float32 with the centre D away against float64:')
    for dk in a.dist_km:
        diff = d[f'c{dk:g}'] - d['c0']
        print(f'  D = {dk:g} km: changed {int((diff != 0).sum())} of {len(d)}, change min {diff.min()} max {diff.max()}, '
              f'mean |change| {diff.abs().mean():.4f}')
    print(out)


if __name__ == '__main__':
    main()
