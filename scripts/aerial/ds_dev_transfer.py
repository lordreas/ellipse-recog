"""ORACLE transfer check of the descriptor variant on a development flight (agent "desc", docs/sat_desc.md 8.4).

Per query (the flight's front-end caches, ``ds_devio``), against the stored 2,460 km2 map corners (5,000 per km2:
the box landmarks with the directions of ``harris05_d5k_ow4``; 12,000 per km2: the dense count set):
- repeated corners (D1): query corners with a map corner within 2 m at the true pose whose o4 direction agrees within
  10 deg; and the same at 10 random poses per query (random heading, the query centroid on a random map corner within
  2 km of the true place but at least 200 m from it): the chance level;
- the code (D2, dense corners only): the true pairs (the nearest map corner within 2 m at the true pose, direction
  within 10 deg) and the chance pairs (the same at the random poses), the cosine of the 32-byte codes (query code of
  the bank nearest the heading of the pose, 12 banks), and the share kept at the thresholds of 1/8 and 1/64 of
  AMtown01. On AMtown01 the chance share kept is 1/8 and 1/64 by construction; a change of it on a new flight says
  that the threshold does not carry.
The same code runs on the AMtown01 tune part (``--seq AMtown01-tune``) for the comparison.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_dev_transfer.py --seq AMtown02
Output: results/ds-dev-transfer-<seq>.csv (one row per query) and a summary line.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
from ds_mapdesc import SETS  # noqa: E402

TOL = math.radians(10.0)


def unit(c):
    x = c.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def window_map(name, lo, hi):
    if name == 'h5k':
        from ellipse_recog.aerial import pieces as PC
        x = np.asarray(np.load(SETS['h5k'], mmap_mode='r'))
        m = np.all((x >= lo) & (x < hi), 1)
        rows = np.flatnonzero(m)
        d = PC.piece_dirs(x[rows], 'big_d_harris05_d5k_z19', 24800.0, 'harris05_d5k_ow4')
        return x[rows], d, rows
    z = np.load(SETS['h12k'])
    x = z['x']
    m = np.all((x >= lo) & (x < hi), 1)
    rows = np.flatnonzero(m)
    return x[rows], z['d'][rows].astype(np.float64), rows


def pairs(P, qd, rot, tree, md):
    """(query index, map index) of the nearest map corner within 2 m with the direction test."""
    dd, jj = tree.query(P, distance_upper_bound=2.0)
    qi = np.flatnonzero(np.isfinite(dd))
    mj = jj[qi]
    ok = np.isfinite(qd[qi]) & np.isfinite(md[mj])
    ok[ok] = D.angdiff(qd[qi][ok] + rot, md[mj][ok], np.pi / 2) <= TOL
    return qi[ok], mj[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--samples', type=int, default=10)
    a = ap.parse_args()
    seq = DV.make_seq(a.seq)
    thr = json.load(open(f'{D.DESC}/thr_sp50_m32.json'))
    t8, t64 = thr['h12k/1/8']['thr'], thr['h12k/1/64']['thr']
    T = {f: seq.truth(int(f)) for f in seq.frames}
    cen = np.array([T[f][1] for f in seq.frames])
    lo, hi = cen.min(0) - 2500.0, cen.max(0) + 2500.0
    maps = {k: window_map(k, lo, hi) for k in ('h5k', 'h12k')}
    trees = {k: cKDTree(v[0]) for k, v in maps.items()}
    mcode = unit(np.asarray(np.load(f'{D.DESC}/map/sp50_m32_h12k.npy', mmap_mode='r')[maps['h12k'][2]]))
    if a.seq == 'AMtown01-tune':
        qc = np.load(f'{D.DESC}/query/sp50_m32_R12_h12k.npz')
    else:
        qc = np.load(f'{DV.DSDEV}/{a.seq}/query_R12_harris05_d12k_ow4.npz')
    rows, sims_t, sims_c = [], [], []
    for f in seq.frames:
        R, t, _ = T[f]
        h = DV.heading(R)
        rng = np.random.default_rng(int(f) + 31337)
        row = dict(frame=int(f), agl=seq.agl(f))
        qcode = unit(qc[f'f{int(f)}'])
        for k, det in (('h5k', 'harris05_d5k_ow4'), ('h12k', 'harris05_d12k_ow4')):
            q80, qd = seq.points(f, det)
            q = q80 * seq.agl(f) / 80.0
            mx, md, _ = maps[k]
            qi, mj = pairs(q @ R.T + t, qd, h, trees[k], md)
            row[f'n_{k}'] = len(q)
            row[f'rep_{k}'] = len(qi)
            if k == 'h12k':
                b = int(np.floor(h / (2 * np.pi / 12) + 0.5)) % 12
                s = (qcode[b, qi] * mcode[mj]).sum(1)
                sims_t.append(s)
                row['true_pairs'] = len(s)
                row['kept8'] = int((s >= t8).sum())
                row['kept64'] = int((s >= t64).sum())
            ch = []
            c = q.mean(0)
            near = np.flatnonzero(np.hypot(*(mx - t).T) < 2000.0)
            near = near[np.hypot(*(mx[near] - t).T) > 200.0]
            for _ in range(a.samples):
                j = near[rng.integers(len(near))]
                psi = rng.uniform(0, 2 * np.pi)
                Rr = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
                qi2, mj2 = pairs((q - c) @ Rr.T + mx[j], qd, psi, trees[k], md)
                ch.append(len(qi2))
                if k == 'h12k':
                    b = int(np.floor(psi / (2 * np.pi / 12) + 0.5)) % 12
                    sims_c.append((qcode[b, qi2] * mcode[mj2]).sum(1))
            row[f'chance_{k}'] = float(np.mean(ch))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-dev-transfer-{a.seq}.csv', index=False)
    st, sc = np.concatenate(sims_t), np.concatenate(sims_c)
    summ = dict(seq=a.seq, queries=len(df), rep5k_med=float(df.rep_h5k.median()), chance5k_med=float(df.chance_h5k.median()),
                rep12k_med=float(df.rep_h12k.median()), chance12k_med=float(df.chance_h12k.median()),
                true_pairs=len(st), true_kept8=float(np.mean(st >= t8)), true_kept64=float(np.mean(st >= t64)),
                chance_pairs=len(sc), chance_kept8=float(np.mean(sc >= t8)), chance_kept64=float(np.mean(sc >= t64)),
                true_median_cos=float(np.median(st)), chance_median_cos=float(np.median(sc)))
    p = f'{D.RES}/ds-dev-transfer-summary.csv'
    old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    if len(old):
        old = old[old.seq != a.seq]
    pd.concat([old, pd.DataFrame([summ])], ignore_index=True).to_csv(p, index=False)
    print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
