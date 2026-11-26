"""D1 (agent "desc", ORACLE): the NUMBER of repeated points per tune image, by point set and density.

Per tune image and point set: the drone points with a map point (flight-area chunks) within r = 2 m / 3 m at the
true pose, without and with the o4 direction test (10 deg, period 90 deg); and the same at K random poses (random
heading, the query centroid on a random map point at least 200 m from the true nadir point): the chance count.
Excess = found - chance. Flight lines: consecutive tune frames (gap 25) with a direction of travel that turns by less
than 30 deg between steps.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_d1.py
Output: results/ds-d1-queries.csv (one row per image and point set), results/ds-d1-summary.csv, ds-d1-lines.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402


def flight_lines(frames, t):
    """Line id per frame: a new line at a frame gap above 25 or a turn of the travel direction above 30 deg."""
    line = np.zeros(len(frames), int)
    prev_dir = None
    for k in range(1, len(frames)):
        d = t[k] - t[k - 1]
        ang = np.arctan2(d[1], d[0])
        new = frames[k] - frames[k - 1] > 25
        if not new and prev_dir is not None:
            new = np.degrees(abs((ang - prev_dir + np.pi) % (2 * np.pi) - np.pi)) > 30
        line[k] = line[k - 1] + int(new)
        prev_dir = None if new else ang
    return line


def counts(P, qdir, rot, tree, mdir, r, tol=np.radians(10.0)):
    """(found, found with the direction test) of points P (map frame) whose query directions turn by rot."""
    near = tree.query_ball_point(P, r)
    f = fd = 0
    for i, nb in enumerate(near):
        if not nb:
            continue
        f += 1
        if np.isfinite(qdir[i]):
            d = D.angdiff(qdir[i] + rot, mdir[np.asarray(nb)], np.pi / 2)
            fd += int(np.any(d <= tol))
    return f, fd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--psets', nargs='+', default=['h5k', 'h12k', 'h30k', 'h100k', 'sp5k', 'sp12k'])
    ap.add_argument('--samples', type=int, default=10)
    a = ap.parse_args()
    frames = D.tune_frames()
    R, t, head = D.truth(frames)
    line = flight_lines(frames, t)
    rows = []
    for ps in a.psets:
        mx, mdir, _ = D.map_points(ps)
        tree = cKDTree(mx)
        lo, hi = mx.min(0), mx.max(0)
        area = len(mx) / D.DENSITY[ps]
        for k, fr in enumerate(frames):
            q, qd = D.drone_points(ps, int(fr))
            rng = np.random.default_rng(int(fr))
            P = q @ R[k].T + t[k]
            # inside the map: a map point within 20 m (the chunk cores tile the flight area; outside there is none)
            inside = int(np.sum(tree.query(P, k=1)[0] <= 20.0))
            row = dict(frame=int(fr), line=int(line[k]), pset=ps, density=D.DENSITY[ps], n=len(q), n_inside=inside,
                       map_points=len(mx))
            for r in (2.0, 3.0):
                f, fd = counts(P, qd, head[k], tree, mdir, r)
                row[f'found{int(r)}'] = f
                row[f'found{int(r)}_dir'] = fd
            cf = {2: [], 3: []}
            cfd = {2: [], 3: []}
            c = q.mean(0)
            for _ in range(a.samples):
                while True:
                    j = rng.integers(len(mx))
                    if np.hypot(*(mx[j] - t[k])) > 200.0:
                        break
                ang = rng.uniform(0, 2 * np.pi)
                Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                Pr = (q - c) @ Rr.T + mx[j]
                for r in (2, 3):
                    f, fd = counts(Pr, qd, ang, tree, mdir, float(r))
                    cf[r].append(f)
                    cfd[r].append(fd)
            for r in (2, 3):
                row[f'chance{r}'] = float(np.mean(cf[r]))
                row[f'chance{r}_dir'] = float(np.mean(cfd[r]))
            rows.append(row)
        print(ps, 'done', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(D.RES, exist_ok=True)
    df.to_csv(f'{D.RES}/ds-d1-queries.csv', index=False)
    summ = []
    for ps, g in df.groupby('pset', sort=False):
        s = dict(pset=ps, density=int(g.density.iloc[0]), queries=len(g), points_median=g.n.median())
        for c in ('found2', 'found2_dir', 'chance2', 'chance2_dir', 'found3', 'found3_dir', 'chance3', 'chance3_dir'):
            s[f'{c}_q25'], s[f'{c}_median'], s[f'{c}_q75'] = np.percentile(g[c], [25, 50, 75])
        for r in (2, 3):
            s[f'excess{r}_median'] = float(np.median(g[f'found{r}'] - g[f'chance{r}']))
            s[f'excess{r}_dir_median'] = float(np.median(g[f'found{r}_dir'] - g[f'chance{r}_dir']))
            s[f'share{r}'] = g[f'found{r}'].sum() / g.n.sum()
            s[f'chance_share{r}'] = g[f'chance{r}'].sum() / g.n.sum()
            s[f'share{r}_dir'] = g[f'found{r}_dir'].sum() / g.n.sum()
            s[f'chance_share{r}_dir'] = g[f'chance{r}_dir'].sum() / g.n.sum()
        summ.append(s)
    sm = pd.DataFrame(summ)
    sm.to_csv(f'{D.RES}/ds-d1-summary.csv', index=False)
    ln = df.groupby(['pset', 'line'], sort=False).agg(frames=('frame', 'size'), first=('frame', 'min'),
                                                       found2=('found2', 'median'), found2_dir=('found2_dir', 'median'),
                                                       chance2=('chance2', 'median'),
                                                       chance2_dir=('chance2_dir', 'median')).reset_index()
    ln.to_csv(f'{D.RES}/ds-d1-lines.csv', index=False)
    cols = ['pset', 'points_median', 'found2_median', 'chance2_median', 'excess2_median', 'found2_dir_median',
            'chance2_dir_median', 'excess2_dir_median', 'share3', 'chance_share3']
    print(sm[cols].to_string(index=False))


if __name__ == '__main__':
    main()
