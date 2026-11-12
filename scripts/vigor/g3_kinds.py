"""Found-again per landmark kind (the 60-query test): hits only on map landmarks of the same kind.

    env -u PYTHONPATH uv run python scripts/vigor/g3_kinds.py --variant k1 [--n 60] [--gate 1.0]

Per kind: landmarks, share found again at the labelled pose (raw), share after one joint local alignment of
all kinds (shift +-3 m in 0.25 m steps, scale 0.9/1.0/1.1; the alignment maximises the kind-matched count
over all kinds, then each kind is scored at that pose), and the chance level (the same raw share at one
random wrong pose per query: random heading, camera on a random map landmark; 5 poses per query).
Diagnosis with ground truth; writes g3/kinds_<area>_<variant>.json.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.spatial import cKDTree

import data as D
import frontend as FE


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--variant', default='k1')
    ap.add_argument('--part', default='tune')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--gate', type=float, default=1.0)
    a = ap.parse_args()
    M = FE.map_set(a.area, a.variant)
    kinds = np.unique(M['kind'])
    trees = {k: cKDTree(M['x'][M['kind'] == k]) for k in kinds}
    Q = FE.queries(a.area, a.part).iloc[:a.n]
    sh = np.stack(np.meshgrid(np.arange(-3, 3.01, 0.25), np.arange(-3, 3.01, 0.25)), -1).reshape(-1, 2)
    rng = np.random.default_rng(0)
    acc = {k: dict(n=0, raw=0, loc=0, chance=0, chance_n=0, queries=0) for k in kinds}
    allx = M['x']

    def hits(xy, kk, R, t, s=1.0):
        out = np.zeros(len(xy), bool)
        for k in kinds:
            m = kk == k
            if m.any():
                d, _ = trees[k].query(s * xy[m] @ R.T + t, distance_upper_bound=a.gate)
                out[m] = np.isfinite(d)
        return out

    for _, r in Q.iterrows():
        L = FE.query_set(r, a.variant)
        xy, kk = L['x'], L['kind']
        if len(xy) == 0:
            continue
        R, t = rot(float(L['delta'])), np.array([r.x, r.y])
        h_raw = hits(xy, kk, R, t)
        best, bh = -1, None
        for s in (0.9, 1.0, 1.1):
            for d in sh:
                h = hits(xy, kk, R, t + d, s)
                if h.sum() > best:
                    best, bh = h.sum(), h
        for k in kinds:
            m = kk == k
            if not m.any():
                continue
            acc[k]['n'] += int(m.sum())
            acc[k]['queries'] += 1
            acc[k]['raw'] += int(h_raw[m].sum())
            acc[k]['loc'] += int(bh[m].sum())
        for _ in range(5):
            Rw, tw = rot(rng.uniform(0, 2 * np.pi)), allx[rng.integers(len(allx))]
            hw = hits(xy, kk, Rw, tw)
            for k in kinds:
                m = kk == k
                acc[k]['chance'] += int(hw[m].sum())
                acc[k]['chance_n'] += int(m.sum())
    out = {}
    for k in kinds:
        c = acc[k]
        if c['n'] == 0:
            continue
        out[FE.KIND_NAMES.get(int(k), str(k))] = dict(
            map_landmarks=int((M['kind'] == k).sum()), query_landmarks=c['n'], queries_with_kind=c['queries'],
            found_raw=round(c['raw'] / c['n'], 3), found_aligned=round(c['loc'] / c['n'], 3),
            chance=round(c['chance'] / max(c['chance_n'], 1), 3))
    print(json.dumps(out, indent=1))
    (D.OUT / 'g3').mkdir(exist_ok=True)
    json.dump(out, open(D.OUT / 'g3' / f'kinds_{a.area}_{a.variant}_g{a.gate:g}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
