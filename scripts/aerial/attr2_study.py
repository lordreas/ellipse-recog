"""Second attribute of the Harris corners (night 2026-11-23, item 4 of the lead): true matches kept against chance
matches kept (tune, truth side, r = 3 m, nearest map corner), alone and together with the o4 direction (10 deg),
to see whether an attribute is independent of the direction (then the chance shares multiply).

Attributes (detector harris05_d5k_ow4a, aerial/detectors.orientations):
- pol: the corner brighter or darker than its surround (difference of Gaussians, 1 m and 3 m): equal sign;
- qpol: the object quadrant brighter or darker than the other three: equal sign;
- bis: the bisector of the object quadrant (modulo 360 deg) turned by the heading: within --bis-deg;
- rank: the corner-strength rank among the corners within 30 m (0 = strongest, 1 = weakest): within --rank.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/attr2_study.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satmap  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402

FIELDS = ('o4', 'pol', 'qpol', 'bis', 'score')


def wrapd(d, period):
    d = np.mod(d, period)
    return np.minimum(d, period - d)


def local_rank(x, score, r=30.0):
    """Rank of each corner's score among the corners within r (0 = strongest, 1 = weakest)."""
    tree = cKDTree(x)
    out = np.zeros(len(x))
    for i, nb in enumerate(tree.query_ball_point(x, r)):
        nb = np.asarray(nb)
        out[i] = (np.sum(score[nb] > score[i])) / max(len(nb) - 1, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', default='harris05_d5k_ow4a')
    ap.add_argument('--radius', type=float, default=3.0)
    ap.add_argument('--dir-deg', type=float, default=10.0)
    ap.add_argument('--bis-deg', type=float, default=20.0)
    ap.add_argument('--rank', type=float, default=0.25)
    ap.add_argument('--samples', type=int, default=5)
    a = ap.parse_args()
    F, M = Frames(), Mount.load()
    frames = part_frames(F, 'tune', Q.cached_frames())
    X, A = [], {k: [] for k in FIELDS}
    for f in sorted(glob.glob(f'{Q.DET}/sat_z19/{a.det}/*.npz')):
        z = np.load(f)
        X.append(z['x'])
        for k in FIELDS:
            A[k].append(z[k])
    mx = np.concatenate(X)
    if os.path.exists(satmap.SHIFT):
        mx = mx - np.asarray(json.load(open(satmap.SHIFT))['shift_en'])
    ma = {k: np.concatenate(v) for k, v in A.items()}
    ma['rank'] = local_rank(mx, ma['score'])
    tree = cKDTree(mx)
    rng = np.random.default_rng(0)
    tol, btol = np.radians(a.dir_deg), np.radians(a.bis_deg)
    tests = ['dir', 'pol', 'qpol', 'bis', 'rank', 'dir+pol', 'dir+qpol', 'dir+bis', 'dir+rank']
    acc = {kind: dict(n=0, **{t: 0 for t in tests}) for kind in ('true', 'chance')}
    for i in frames:
        z = np.load(f'{Q.DET}/drone/{a.det}/{int(i):06d}.npz')
        q = z['q']
        if len(q) < 4:
            continue
        qa = {k: z[k] for k in FIELDS}
        qa['rank'] = local_rank(q * float(F.agl[i]) / 80.0, qa['score'])
        R, t, s = F.true_similarity(int(i), M, 80.0)
        rot = np.arctan2(R[1, 0], R[0, 0])
        poses = [('true', s * q @ R.T + t, rot)]
        c = q.mean(0)
        for _ in range(a.samples):
            ang = rng.uniform(0, 2 * np.pi)
            Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            poses.append(('chance', s * q @ Rr.T + (mx[rng.integers(len(mx))] - s * Rr @ c), ang))
        for kind, p, h in poses:
            d, j = tree.query(p, distance_upper_bound=a.radius)
            ok = np.isfinite(d)
            if not ok.any():
                continue
            jj = j[ok]
            res = dict(
                dir=wrapd(qa['o4'][ok] + h - ma['o4'][jj], np.pi / 2) <= tol,
                pol=qa['pol'][ok] == ma['pol'][jj],
                qpol=qa['qpol'][ok] == ma['qpol'][jj],
                bis=wrapd(qa['bis'][ok] + h - ma['bis'][jj], 2 * np.pi) <= btol,
                rank=np.abs(qa['rank'][ok] - ma['rank'][jj]) <= a.rank)
            for t2 in ('pol', 'qpol', 'bis', 'rank'):
                res[f'dir+{t2}'] = res['dir'] & res[t2]
            acc[kind]['n'] += int(ok.sum())
            for t2 in tests:
                acc[kind][t2] += int(np.sum(res[t2]))
    out = {}
    for t2 in tests:
        tk, ck = acc['true'][t2] / acc['true']['n'], acc['chance'][t2] / acc['chance']['n']
        out[t2] = dict(true_kept=tk, chance_kept=ck)
        print(f'{t2}: true kept {tk:.2f}, chance kept {ck:.2f}', flush=True)
    print('pairs (nearest within the radius): true', acc['true']['n'], 'chance', acc['chance']['n'])
    json.dump(out, open(f'{Q.WORK}/demos/aerial/diag/attr2_study.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
