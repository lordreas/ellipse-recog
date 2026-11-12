"""Two measurements every demo makes before any hashing (diagnosis with ground truth, never inside a method).

- Found-again share: at the true pose, the share of the query landmarks that have a map landmark inside the
  gate. It says whether the two front-ends detect the same things. Always reported next to the chance level,
  the same share at wrong poses.
- Pose-search bound: the share of queries for which the true pose has the highest ``found_again`` count of all
  poses on a grid over the map. No retrieval on these landmarks can find more, so it is the ceiling for the
  tuple hash. The pose grid depends on the demo, so each demo writes that loop with :func:`found_again`.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .types import LandmarkSet


def transform(x: np.ndarray, R: np.ndarray, t: np.ndarray, s: float = 1.0) -> np.ndarray:
    return s * np.asarray(x) @ np.asarray(R).T + np.asarray(t)


def found_again(query: LandmarkSet, map_: LandmarkSet, R, t, s: float = 1.0, radius: float | None = None,
                n_sigma: float = 3.0, tree: cKDTree | None = None) -> dict:
    """Query landmarks with a map landmark inside the gate at the pose (R, t, s).

    Gate: ``radius`` if given (same unit as the map). Otherwise the Mahalanobis distance of the pair, with the
    query covariance moved by the pose plus the map covariance, must be at most ``n_sigma``; both sets then
    need covariances. Returns the share, the count, the one-to-one count (each map landmark used once) and the
    per-landmark flags and map indices.
    """
    tree = cKDTree(map_.x) if tree is None else tree
    p = transform(query.x, R, t, s)
    n = len(p)
    hit, idx = np.zeros(n, bool), np.full(n, -1)
    if radius is not None:
        d, j = tree.query(p, distance_upper_bound=radius)
        hit = np.isfinite(d)
        idx = np.where(hit, j, -1)
    else:
        if query.cov is None:
            raise ValueError('a covariance gate needs query covariances; give a radius instead')
        R = np.asarray(R)
        Sq = s * s * R @ query.cov @ R.T
        reach = n_sigma * np.sqrt(np.linalg.eigvalsh(Sq)[:, -1])
        if map_.cov is not None:
            reach = reach + n_sigma * np.sqrt(np.linalg.eigvalsh(map_.cov)[:, -1].max())
        for i in range(n):
            near = tree.query_ball_point(p[i], reach[i])
            if not near:
                continue
            near = np.asarray(near)
            S = Sq[i] + (map_.cov[near] if map_.cov is not None else 0.0)
            d = map_.x[near] - p[i]
            m2 = np.einsum('ka,kab,kb->k', d, np.linalg.inv(np.broadcast_to(S, (len(near),) + Sq[i].shape)), d)
            k = int(np.argmin(m2))
            if m2[k] <= n_sigma ** 2:
                hit[i], idx[i] = True, near[k]
    return dict(share=float(hit.mean()) if n else 0.0, count=int(hit.sum()),
                one_to_one=int(len(np.unique(idx[hit]))), hit=hit, index=idx)


def chance_level(query: LandmarkSet, map_: LandmarkSet, radius: float | None = None, n_sigma: float = 3.0,
                 samples: int = 200, seed: int = 0) -> dict:
    """Found-again share at wrong poses: the query is turned about the vertical (2D: in the plane) by a random
    angle and its centroid is put on a random map landmark. Returns the mean and the maximum share."""
    rng = np.random.default_rng(seed)
    tree = cKDTree(map_.x)
    d = query.dim
    c = query.x.mean(0)
    out = np.empty(samples)
    for k in range(samples):
        a = rng.uniform(0, 2 * np.pi)
        R = np.eye(d)
        R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        t = map_.x[rng.integers(len(map_))] - R @ c
        out[k] = found_again(query, map_, R, t, 1.0, radius, n_sigma, tree)['share']
    return dict(mean=float(out.mean()), max=float(out.max()))
