"""Object corners with two edge directions (night 2026-11-23, item 5 of the lead; tune, truth side, flight area).
The roof-polygon vertices of part 2 (SAM segments with a CLIP roof class, variant cor_roofc: drone images and the
zoom-20 satellite chunks) get the directions of their two polygon edges (modulo 180 deg each). A drone corner is
found again if a map corner lies within 3 m; with the test, both edge directions must agree within --tol deg after
the true heading (either pairing). Chance: random poses, as dir_study.py. Compared with the Harris corners and o4.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/roofcorner_study.py
"""
from __future__ import annotations

import argparse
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
from ellipse_recog.aerial.camera import pixels_to_query  # noqa: E402
from ellipse_recog.aerial.landmarks import radius_nms  # noqa: E402
from ellipse_recog.aerial.queries import FI  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def corners_with_edges(d, variant, prob):
    """(q (N, 2) query frame, e1, e2 (N,) edge directions modulo pi in the query frame) as dict_points 'corners'."""
    seg, g = d['seg'], float(d['gsd'])
    cor = d['corners'] if 'corners' in d else np.zeros((0, 3))
    if not len(seg) or not len(cor):
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    rows = np.flatnonzero(Q.select_segments(seg, g, variant.get('rule', {}), prob))
    if variant.get('seg_nms_m'):
        cq = pixels_to_query(seg[rows][:, [FI['cx'], FI['cy']]], d['nadir'], g)
        rows = rows[radius_nms(cq, seg[rows, FI['area_px']], variant['seg_nms_m'])]
    P, E1, E2, SC = [], [], [], []
    b = variant.get('border_m', 3.0) / g
    h, w = d['shape']
    sid = cor[:, 0].astype(int)
    for r in rows:
        v = cor[sid == r, 1:]
        if len(v) < 3:
            continue
        prev, nxt = np.roll(v, 1, 0), np.roll(v, -1, 0)
        ok = (v[:, 0] > b) & (v[:, 0] < w - 1 - b) & (v[:, 1] > b) & (v[:, 1] < h - 1 - b)
        # image angles of the two edges; the query frame ('up') flips y
        a1 = np.mod(-np.arctan2(prev[:, 1] - v[:, 1], prev[:, 0] - v[:, 0]), np.pi)
        a2 = np.mod(-np.arctan2(nxt[:, 1] - v[:, 1], nxt[:, 0] - v[:, 0]), np.pi)
        P.append(v[ok])
        E1.append(a1[ok])
        E2.append(a2[ok])
        SC.append(np.full(int(ok.sum()), seg[r, FI['area_px']]))
    if not P:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    P, E1, E2, SC = np.concatenate(P), np.concatenate(E1), np.concatenate(E2), np.concatenate(SC)
    q = pixels_to_query(P, d['nadir'], g)
    k = radius_nms(q, SC, variant.get('nms_m', 1.5))
    return q[k], E1[k], E2[k]


def wrap(d, period=np.pi):
    d = np.mod(d, period)
    return np.minimum(d, period - d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='cor_roofc')
    ap.add_argument('--tol', nargs='+', type=float, default=[10.0, 15.0])
    ap.add_argument('--samples', type=int, default=5)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    X, M1, M2 = [], [], []
    for c in Q.cached_frames(satmap.CACHE):
        d = Q._load(int(c), satmap.CACHE)
        q, e1, e2 = corners_with_edges(d, var, Q.clip_prob(int(c), satmap.CACHE))
        if not len(q):
            continue
        p = q + d['centre_en']
        e0, n0, e1_, n1 = d['core']
        inside = (p[:, 0] >= e0) & (p[:, 0] < e1_) & (p[:, 1] >= n0) & (p[:, 1] < n1)
        X.append(p[inside])
        M1.append(e1[inside])
        M2.append(e2[inside])
    mx = np.concatenate(X)
    if os.path.exists(satmap.SHIFT):
        mx = mx - np.asarray(json.load(open(satmap.SHIFT))['shift_en'])
    m1, m2 = np.concatenate(M1), np.concatenate(M2)
    tree = cKDTree(mx)
    F, M = Frames(), Mount.load()
    frames = part_frames(F, 'tune', Q.cached_frames())
    rng = np.random.default_rng(0)
    tols = np.radians(a.tol)
    acc = {k: dict(n=0, found=0, kept=np.zeros(len(tols)), one=np.zeros(len(tols))) for k in ('true', 'chance')}
    nq = []
    for i in frames:
        d = Q._load(int(i))
        q, e1, e2 = corners_with_edges(d, var, Q.clip_prob(int(i)))
        if len(q) < 3:
            continue
        nq.append(len(q))
        R, t, s = F.true_similarity(int(i), M, 80.0)
        rot = np.arctan2(R[1, 0], R[0, 0])
        poses = [('true', s * q @ R.T + t, rot)]
        c = q.mean(0)
        for _ in range(a.samples):
            ang = rng.uniform(0, 2 * np.pi)
            Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            poses.append(('chance', s * q @ Rr.T + (mx[rng.integers(len(mx))] - s * Rr @ c), ang))
        for kind, p, h in poses:
            for j, nb in enumerate(tree.query_ball_point(p, 3.0)):
                acc[kind]['n'] += 1
                if not nb:
                    continue
                nb = np.asarray(nb)
                acc[kind]['found'] += 1
                a1, a2 = e1[j] + h, e2[j] + h
                straight = np.maximum(wrap(a1 - m1[nb]), wrap(a2 - m2[nb]))
                cross = np.maximum(wrap(a1 - m2[nb]), wrap(a2 - m1[nb]))
                both = np.minimum(straight, cross)
                single = np.minimum(np.minimum(wrap(a1 - m1[nb]), wrap(a1 - m2[nb])),
                                    np.minimum(wrap(a2 - m1[nb]), wrap(a2 - m2[nb])))
                acc[kind]['kept'] += np.array([np.any(both <= tl) for tl in tols])
                acc[kind]['one'] += np.array([np.any(single <= tl) for tl in tols])
    print(f'{a.variant}: corners per image median {np.median(nq):.0f}, map {len(mx)} corners')
    for kind in ('true', 'chance'):
        r = acc[kind]
        print(f"{kind}: found again {r['found'] / r['n']:.3f}; " + '; '.join(
            f"tol {tl:g}: both edges kept {r['kept'][k] / max(r['found'], 1):.2f}, one edge {r['one'][k] / max(r['found'], 1):.2f}"
            for k, tl in enumerate(a.tol)), flush=True)


if __name__ == '__main__':
    main()
