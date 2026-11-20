"""Triples with a known vertical (item L7, option ``extra['tuple'] = 'triple_gravity'``, 3D only).

Both landmark sets are levelled (z up). A triple (A, B, C) has 9 - 4 = 5 invariants under a rotation about z
and a 3D translation; the descriptor holds them in metres:

    h = [L, c_along, c_across, z_B - z_A, z_C - z_A]

with L the horizontal distance of A and B, and C in the horizontal frame of AB (u = horizontal unit vector
from A to B, v = u turned by +90 deg about z; the known vertical fixes the handedness, so c_across is
signed).

Ordering (the rule of the quads in ``tuplehash.descriptors``, on horizontal distances): A, B is the pair
with the largest horizontal distance; A is the end with the smaller sum of horizontal distances to the
other points (that is, the end nearer to C); C is the third point. Query triples take every ordering that
noise can produce: the pair within ``slack`` of the largest, and the A-rule within ``3 * slack`` (the
quads use ``points * slack``), so 6 orderings instead of 24.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

WIDTH = 5
PERM3 = np.array(list(permutations(range(3))))                  # (6, 3)


def _descriptor(P, xp):
    """Descriptor of ordered triples P (..., 3, 3); ``xp`` is numpy or torch."""
    a, b, c = P[..., 0, :], P[..., 1, :], P[..., 2, :]
    d = b[..., :2] - a[..., :2]
    L = (d[..., 0] ** 2 + d[..., 1] ** 2) ** 0.5
    Lc = xp.maximum(L, xp.full_like(L, 1e-30)) if xp is np else L.clamp_min(1e-30)
    ux, uy = d[..., 0] / Lc, d[..., 1] / Lc
    rx, ry = c[..., 0] - a[..., 0], c[..., 1] - a[..., 1]
    along = rx * ux + ry * uy
    across = -rx * uy + ry * ux                                  # v = (-uy, ux)
    return xp.stack([L, along, across, b[..., 2] - a[..., 2], c[..., 2] - a[..., 2]], -1), L


def _hdist(P, xp):
    d = P[..., :, None, :2] - P[..., None, :, :2]
    return ((d ** 2).sum(-1)) ** 0.5


def canonical(P: np.ndarray):
    """Map triples (T, 3, 3) -> descriptors (T, 5), canonical order (T, 3) and validity (T,)."""
    P = np.asarray(P, np.float64)
    if len(P) == 0:
        return np.empty((0, WIDTH)), np.empty((0, 3), int), np.empty(0, bool)
    hd = _hdist(P, np)
    pairs = np.array([[0, 1], [0, 2], [1, 2]])
    row = np.arange(len(P))
    base = pairs[np.argmax(hd[:, pairs[:, 0], pairs[:, 1]], axis=1)].copy()
    third = 3 - base.sum(1)
    flip = hd[row, base[:, 0], third] > hd[row, base[:, 1], third]
    base[flip] = base[flip, ::-1]
    order = np.column_stack([base, third])
    h, L = _descriptor(np.take_along_axis(P, order[:, :, None], axis=1), np)
    valid = np.isfinite(h).all(1) & (L > 1e-6)
    return h, order, valid


def variants(P, slack: float):
    """Query triples P (T, 3, 3) on the GPU: descriptors (V, 5) of every valid ordering, |AB| (V,), triple index
    and ordering index into ``PERM3``."""
    import torch
    perm = torch.as_tensor(PERM3, device=P.device)
    pp = P[:, perm]                                              # (T, 6, 3, 3)
    hd = _hdist(pp, torch)
    good = hd[..., 0, 1] >= hd.amax((-1, -2)) - slack - 1e-10
    good &= hd[..., 0, 2] <= hd[..., 1, 2] + 3 * slack + 1e-10
    h, L = _descriptor(pp, torch)
    good &= (L > 1e-6) & torch.isfinite(h).all(-1)
    ti, oi = torch.nonzero(good, as_tuple=True)
    return h[ti, oi], L[ti, oi], ti, oi


# ---- ablation: the descriptor of STD (Yuan et al., ICRA 2023) inside the engine --------------------------
# Three side lengths of the 3D triangle sorted from short to long; no vertical, so candidate fits are 6-DoF.
# Vertex order: P0 is opposite the shortest side, P1 opposite the middle one, P2 opposite the longest one.
# (STD also stores three angles of the vertex normals and quantises the lengths at 0.2 m; neither is used
# here: the lookup is a radius search, as for our descriptors.)
WIDTH_STD = 3


def _sides(P, xp):
    a, b, c = P[..., 0, :], P[..., 1, :], P[..., 2, :]
    n = lambda v: ((v ** 2).sum(-1)) ** 0.5
    return xp.stack([n(c - b), n(c - a), n(b - a)], -1)          # side opposite P0, P1, P2


def canonical_std(P: np.ndarray):
    P = np.asarray(P, np.float64)
    if len(P) == 0:
        return np.empty((0, WIDTH_STD)), np.empty((0, 3), int), np.empty(0, bool)
    s = _sides(P, np)
    order = np.argsort(s, axis=1, kind='stable')
    h = np.take_along_axis(s, order, axis=1)
    return h, order, np.isfinite(h).all(1) & (h[:, 0] > 1e-6)


def variants_std(P, slack: float):
    """Every ordering whose opposite sides are non-decreasing within ``slack``."""
    import torch
    perm = torch.as_tensor(PERM3, device=P.device)
    pp = P[:, perm]
    s = _sides(pp, torch)
    good = (s[..., 0] <= s[..., 1] + slack + 1e-10) & (s[..., 1] <= s[..., 2] + slack + 1e-10) & (s[..., 0] > 1e-6)
    ti, oi = torch.nonzero(good, as_tuple=True)
    h = s[ti, oi]
    return h, h[:, 2], ti, oi


# ---- 2D triples (option ``extra['tuple'] = 'triple_2d'``, dim = 2; 2026-11-20, aerial demo, off by default) ----
# Both point sets are seen from above with the same handedness (a nadir image levelled with gravity and a north-up
# map), so a triple of 2D points has 6 - 3 = 3 invariants under a rotation and a translation in the plane (scale
# known) and 6 - 4 = 2 under a similarity (scale unknown). Ordering: the rule of the triples above, on 2D distances.
#   metric, ``scale = 'none'``:       h = [L, c_along, c_across]        (equivalent to the three side lengths, signed)
#   shape,  ``scale = 'normalised'``: h = [c_along / L, c_across / L]  (the scale comes out of the fit and the votes)
WIDTH_2D = {False: 3, True: 2}


def _descriptor_2d(P, xp, normalised: bool):
    a, b, c = P[..., 0, :], P[..., 1, :], P[..., 2, :]
    d = b - a
    L = (d[..., 0] ** 2 + d[..., 1] ** 2) ** 0.5
    Lc = xp.maximum(L, xp.full_like(L, 1e-30)) if xp is np else L.clamp_min(1e-30)
    ux, uy = d[..., 0] / Lc, d[..., 1] / Lc
    rx, ry = c[..., 0] - a[..., 0], c[..., 1] - a[..., 1]
    along = rx * ux + ry * uy
    across = -rx * uy + ry * ux
    if normalised:
        return xp.stack([along / Lc, across / Lc], -1), L
    return xp.stack([L, along, across], -1), L


def canonical_2d(P: np.ndarray, normalised: bool = False):
    """Map triples (T, 3, 2) -> descriptors (T, 3 or 2), canonical order (T, 3) and validity (T,)."""
    P = np.asarray(P, np.float64)
    w = WIDTH_2D[bool(normalised)]
    if len(P) == 0:
        return np.empty((0, w)), np.empty((0, 3), int), np.empty(0, bool)
    hd = _hdist(P, np)
    pairs = np.array([[0, 1], [0, 2], [1, 2]])
    row = np.arange(len(P))
    base = pairs[np.argmax(hd[:, pairs[:, 0], pairs[:, 1]], axis=1)].copy()
    third = 3 - base.sum(1)
    flip = hd[row, base[:, 0], third] > hd[row, base[:, 1], third]
    base[flip] = base[flip, ::-1]
    order = np.column_stack([base, third])
    h, L = _descriptor_2d(np.take_along_axis(P, order[:, :, None], axis=1), np, bool(normalised))
    valid = np.isfinite(h).all(1) & (L > 1e-6)
    return h, order, valid


def variants_2d(P, slack: float, normalised: bool = False):
    """Query triples P (T, 3, 2) on the GPU: descriptors of every valid ordering (the slack rule of ``variants``),
    |AB|, triple index and ordering index into ``PERM3``."""
    import torch
    perm = torch.as_tensor(PERM3, device=P.device)
    pp = P[:, perm]                                              # (T, 6, 3, 2)
    hd = _hdist(pp, torch)
    good = hd[..., 0, 1] >= hd.amax((-1, -2)) - slack - 1e-10
    good &= hd[..., 0, 2] <= hd[..., 1, 2] + 3 * slack + 1e-10
    h, L = _descriptor_2d(pp, torch, bool(normalised))
    good &= (L > 1e-6) & torch.isfinite(h).all(-1)
    ti, oi = torch.nonzero(good, as_tuple=True)
    return h[ti, oi], L[ti, oi], ti, oi
