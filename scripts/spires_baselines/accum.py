"""Accumulated queries for the baselines (docs/spires_baselines.md section 2.5 item 2): the query cloud joined with the
1 s submaps of earlier views of the same walk, moved by the walk odometry of the bench (scan-to-scan GICP, no ground
truth) into the scan frame of the query.

Variants: ``acc60`` = the views of our growing horizon (tls_e2e._horizon_grow, L_max 60 m, d 10 m); ``dense10`` and
``dense20`` = the views every 1 m over the last 10 m / 20 m of path (nearest view of the 0.5 m grid).
"""
from __future__ import annotations

import time

import numpy as np

import common as C
from common import B

VARIANTS = {'acc60': ('grow', 60.0, 10.0), 'dense10': ('dense', 10.0, 1.0), 'dense20': ('dense', 20.0, 1.0)}


def horizons(split: str, variant: str) -> dict:
    """uid -> (query scan, [(view uid, view scan), ...]) for every query of the split."""
    import tls_e2e
    kind, L, d = VARIANTS[variant]
    Q = C.queries(split)
    V = B.views_items(split)
    if kind == 'grow':
        return {u: (h[0], h[1]) for u, h in tls_e2e._horizon_grow(Q, V, L, d).items()}
    out = {}
    for seqname, g in Q.groupby('sequence'):
        o = B.odometry(seqname)
        v = V[V['sequence'] == seqname].sort_values('path_m')
        vp, vu, vs = v['path_m'].to_numpy(), v['uid'].to_numpy(), v['scan'].to_numpy()
        for r in g.itertuples():
            sq = o['s'][int(r.scan)]
            k = int(np.floor((min(L, max(sq - vp[0], 0.0)) + B.VIEW_STEP / 2) / d))
            sel = []
            for i in range(1, k + 1):
                j = int(np.argmin(np.abs(vp - (sq - i * d))))
                if not sel or sel[-1][0] != vu[j]:
                    sel.append((vu[j], int(vs[j])))
            out[r.uid] = (int(r.scan), sel)
    return out


def view_cloud(uid: str, cloud: str) -> np.ndarray:
    return np.load(C.CACHE / 'view' / cloud / f'{uid}.npz')['points']


_ODO: dict = {}


def odo_T(seqname: str) -> np.ndarray:
    if seqname not in _ODO:
        _ODO[seqname] = B.odometry(seqname)['T']
    return _ODO[seqname]


def accumulate(uid: str, seqname: str, h, cloud: str):
    """Points (N, 3) in the query scan frame (operator points removed per part, 0.05 m voxel centroids), the IMU
    levelling rotation of the query, the number of parts and the time of the transform, join and voxel grid (s)."""
    from ellipse_recog.spires_tls import voxel_thin
    p, R = C.query_cloud(uid, cloud)
    views = [(vu, view_cloud(vu, cloud)) for vu, _ in h[1]]                      # loading: not timed
    T = odo_T(seqname)
    t0 = time.perf_counter()
    parts = [C.min_range(p).astype(np.float64)]
    Tq_inv = np.linalg.inv(T[h[0]])
    for (vu, q), (_, vs) in zip(views, h[1]):
        Tqv = Tq_inv @ T[vs]
        parts.append(C.min_range(q).astype(np.float64) @ Tqv[:3, :3].T + Tqv[:3, 3])
    pts = voxel_thin(np.concatenate(parts), C.SUB_VOXEL) if len(parts) > 1 else parts[0]
    return pts.astype(np.float32), R, len(parts), time.perf_counter() - t0
