"""Package A, step 1 (night 2026-11-23): which edge direction of a Harris corner survives drone to satellite?
Tune part, truth side (diagnosis). At the true pose a drone corner is found again if a satellite corner lies within
``--radius``; with the direction test it must also agree: the drone direction turned by the true heading against the
map direction, modulo the period of the field (o2, oh: pi; o4: pi/2), within ``--tol`` degrees. Chance: the same at
random poses (random heading, the query centroid on a random map landmark), as scripts/aerial/attr_study.py.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/dir_study.py \
        --dets harris05_d5k_o harris05_d5k_ow1 --tol 10 15 20
Output: data/work/demos/aerial/diag/dir_study.json and a table on stdout.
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

PERIOD = dict(o2=np.pi, oh=np.pi, o4=np.pi / 2)


def angdiff(a, b, period):
    d = np.mod(a - b, period)
    return np.minimum(d, period - d)


def map_side(det, zoom=19):
    X, A = [], {k: [] for k in PERIOD}
    for f in sorted(glob.glob(f'{Q.DET}/sat_z{zoom}/{det}/*.npz')):
        z = np.load(f)
        X.append(z['x'])
        for k in PERIOD:
            A[k].append(z[k])
    x = np.concatenate(X)
    if os.path.exists(satmap.SHIFT):
        x = x - np.asarray(json.load(open(satmap.SHIFT))['shift_en'])
    return x, {k: np.concatenate(v) for k, v in A.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dets', nargs='+', default=['harris05_d5k_o'])
    ap.add_argument('--radius', type=float, default=3.0)
    ap.add_argument('--tol', nargs='+', type=float, default=[10.0, 15.0, 20.0])
    ap.add_argument('--samples', type=int, default=5, help='random poses per query (chance)')
    ap.add_argument('--part', default='tune')
    a = ap.parse_args()
    F, M = Frames(), Mount.load()
    frames = part_frames(F, a.part, Q.cached_frames())
    out = {}
    for det in a.dets:
        mx, mdir = map_side(det)
        tree = cKDTree(mx)
        rng = np.random.default_rng(0)
        tols = np.radians(a.tol)
        acc = {k: dict(found=0, chance=0, n=0, nc=0, found_attr=np.zeros(len(tols)), chance_attr=np.zeros(len(tols)))
               for k in PERIOD}
        err = {k: [] for k in PERIOD}                 # direction differences of the found-again pairs (nearest)
        for i in frames:
            z = np.load(f'{Q.DET}/drone/{det}/{int(i):06d}.npz')
            q = z['q'] * float(F.agl[i]) / 80.0       # metres (measured height), as the runs with 'rangefinder'
            if not len(q):
                continue
            R, t, s = F.true_similarity(int(i), M, 80.0)
            s = s * 80.0 / float(F.agl[i])
            rot = np.arctan2(R[1, 0], R[0, 0])

            def test(p, rot_, k, record=False):
                near = tree.query_ball_point(p, a.radius)
                f = 0
                fa = np.zeros(len(tols))
                per = PERIOD[k]
                qd = z[k]
                for j, nb in enumerate(near):
                    if not nb:
                        continue
                    f += 1
                    nb = np.asarray(nb)
                    d = angdiff(qd[j] + rot_, mdir[k][nb], per)
                    fa += np.array([np.any(d <= tl) for tl in tols])
                    if record:
                        jn = nb[np.argmin(np.sum((mx[nb] - p[j]) ** 2, 1))]
                        err[k].append(float(angdiff(qd[j] + rot_, mdir[k][jn], per)))
                return f, fa
            P = s * q @ R.T + t
            poses = []
            c = q.mean(0)
            for _ in range(a.samples):
                ang = rng.uniform(0, 2 * np.pi)
                Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                poses.append((s * q @ Rr.T + (mx[rng.integers(len(mx))] - s * Rr @ c), ang))
            for k in PERIOD:
                f, fa = test(P, rot, k, record=True)
                acc[k]['found'] += f
                acc[k]['found_attr'] += fa
                acc[k]['n'] += len(q)
                for Pr, ang in poses:
                    f, fa = test(Pr, ang, k)
                    acc[k]['chance'] += f
                    acc[k]['chance_attr'] += fa
                    acc[k]['nc'] += len(q)
        out[det] = {}
        for k in PERIOD:
            r = acc[k]
            share, chance = r['found'] / r['n'], r['chance'] / r['nc']
            e = np.degrees(np.array(err[k]))
            out[det][k] = dict(share=share, chance=chance, tol_deg=list(a.tol),
                               share_attr=(r['found_attr'] / r['n']).tolist(),
                               chance_attr=(r['chance_attr'] / r['nc']).tolist(),
                               true_kept=(r['found_attr'] / max(r['found'], 1)).tolist(),
                               chance_kept=(r['chance_attr'] / max(r['chance'], 1)).tolist(),
                               err_median_deg=float(np.median(e)), err_p75_deg=float(np.percentile(e, 75)))
            o = out[det][k]
            print(f"{det} {k}: found again {share:.3f}, chance {chance:.3f}; nearest-pair error median "
                  f"{o['err_median_deg']:.1f} deg, p75 {o['err_p75_deg']:.1f}; " +
                  '; '.join(f"tol {tl:g}: true kept {tk:.2f}, chance kept {ck:.2f}"
                            for tl, tk, ck in zip(a.tol, o['true_kept'], o['chance_kept'])), flush=True)
    os.makedirs(f'{Q.WORK}/demos/aerial/diag', exist_ok=True)
    jp = f'{Q.WORK}/demos/aerial/diag/dir_study.json'
    old = json.load(open(jp)) if os.path.exists(jp) else {}        # merged with the detectors of earlier runs
    old.update(out)
    json.dump(old, open(jp, 'w'), indent=1)


if __name__ == '__main__':
    main()
