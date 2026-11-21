"""Cheap attributes that survive the change of view (tune part, truth side): how many chance matches does an attribute
test remove, and how many true matches does it lose?

At the true pose a query landmark is found again if a map landmark lies within ``--radius``; with the attribute it must
also agree: line direction (LSD landmarks: the direction turned by the true heading, modulo 180 deg, within
``--dir-deg``; junctions: both directions), size (roof segments: area ratio within ``--size-ratio``), kind (unions).
Chance: the same at random poses (random turn, the query centroid on a random map landmark).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/attr_study.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tomllib

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satmap  # noqa: E402
from ellipse_recog.aerial.data import Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def det_side(var, frame=None):
    """Attributes (dir1, dir2, size) of a det variant: drone frame (query order) or the whole satellite map."""
    if frame is not None:
        z = np.load(f"{Q.DET}/drone/{var['det']}/{frame:06d}.npz")
        k = Q.det_select(z, var)
        return z['dir1'][k], z['dir2'][k], z['size'][k]
    D1, D2, SZ = [], [], []
    for f in sorted(glob.glob(f"{Q.DET}/sat_z{int(var.get('zoom', 20))}/{var['det']}/*.npz")):
        z = np.load(f)
        k = Q.det_select(z, var)
        D1.append(z['dir1'][k])
        D2.append(z['dir2'][k])
        SZ.append(z['size'][k])
    return np.concatenate(D1), np.concatenate(D2), np.concatenate(SZ)


def dir_ok(qd1, qd2, md1, md2, rot, tol):
    def diff(a, b):
        d = np.abs(np.mod(a - b, np.pi))
        return np.minimum(d, np.pi - d)
    a1, a2 = np.mod(qd1 + rot, np.pi), np.mod(qd2 + rot, np.pi)
    if np.all(np.isnan(qd2)) or np.all(np.isnan(md2)):
        return diff(a1, md1) <= tol
    straight = np.maximum(diff(a1, md1), diff(a2, md2))
    cross = np.maximum(diff(a1, md2), diff(a2, md1))
    return np.minimum(straight, cross) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=['d_lsd025_j', 'd_lsd025_m', 'seg_roof30', 'u_roof_lsdm'])
    ap.add_argument('--radius', type=float, default=3.0)
    ap.add_argument('--dir-deg', type=float, default=15.0)
    ap.add_argument('--size-ratio', type=float, default=2.0)
    ap.add_argument('--samples', type=int, default=50)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    F, M = Frames(), Mount.load()
    frames = part_frames(F, 'tune', Q.cached_frames())
    tol = np.radians(a.dir_deg)
    rng = np.random.default_rng(0)
    out = {}
    for vn in a.variants:
        var = V[vn]
        mx, msc, mk = satmap.sat_points(var)
        tree = cKDTree(mx)
        kind_attr = var['type'] in ('det', 'segments', 'union')
        if var['type'] == 'det':
            md1, md2, _ = det_side(var)
        acc = dict(found=0, found_attr=0, chance=0, chance_attr=0, n=0, nc=0)
        for i in frames:
            q, sc, qk = Q.frame_points(int(i), var)
            if not len(q):
                continue
            R, t, s = F.true_similarity(int(i), M, 80.0)
            rot = np.arctan2(R[1, 0], R[0, 0])
            if var['type'] == 'det':
                qd1, qd2, _ = det_side(var, int(i))
            agl = float(F.agl[i])

            def test(p, rot_):
                near = tree.query_ball_point(p, a.radius)
                f = fa = 0
                for j, nb in enumerate(near):
                    if not nb:
                        continue
                    f += 1
                    nb = np.asarray(nb)
                    if var['type'] == 'det':
                        ok = dir_ok(np.full(len(nb), qd1[j]), np.full(len(nb), qd2[j]), md1[nb], md2[nb], rot_, tol)
                    elif var['type'] == 'segments':          # sc = area (m2 at the assumed height)
                        qa = sc[j] * (agl / 80.0) ** 2
                        ok = (msc[nb] <= a.size_ratio * qa) & (msc[nb] >= qa / a.size_ratio)
                    else:                                    # union: same kind
                        ok = mk[nb] == qk[j]
                    fa += bool(np.any(ok))
                return f, fa
            f, fa = test(s * q @ R.T + t, rot)
            acc['found'] += f
            acc['found_attr'] += fa
            acc['n'] += len(q)
            c = q.mean(0)
            for _ in range(a.samples // 10):
                ang = rng.uniform(0, 2 * np.pi)
                Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                tr = mx[rng.integers(len(mx))] - s * Rr @ c
                f, fa = test(s * q @ Rr.T + tr, ang)
                acc['chance'] += f
                acc['chance_attr'] += fa
                acc['nc'] += len(q)
        r = {k: v for k, v in acc.items()}
        r.update(share=acc['found'] / acc['n'], share_attr=acc['found_attr'] / acc['n'], chance=acc['chance'] / acc['nc'],
                 chance_attr=acc['chance_attr'] / acc['nc'])
        r['true_lost'] = 1 - r['share_attr'] / max(r['share'], 1e-9)
        r['chance_removed'] = 1 - r['chance_attr'] / max(r['chance'], 1e-9)
        out[vn] = r
        print(f"{vn}: found again {r['share']:.3f} -> {r['share_attr']:.3f} with the attribute (true matches lost "
              f"{r['true_lost']:.0%}); chance {r['chance']:.3f} -> {r['chance_attr']:.3f} (chance matches removed "
              f"{r['chance_removed']:.0%})", flush=True)
    os.makedirs(f'{Q.WORK}/demos/aerial/diag', exist_ok=True)
    json.dump(out, open(f'{Q.WORK}/demos/aerial/diag/attr_study.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
