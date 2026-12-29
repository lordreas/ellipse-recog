"""Keys of the key ablation (docs/key_ablation.md): the tuple and its descriptor. Only these change between rows; the
engine stages after the lookup are those of ``core/engine.py`` (the reference of the CUDA kernels).

Keys (n = landmarks per tuple, w = numbers in the key):
- ``pair``  (n 2, w 2): horizontal distance L and height difference dz = z_B - z_A >= 0 (A the lower point).
- ``tri3``  (n 3, w 3): the triple of ``core/triples`` without the heights: [L, c_along, c_across].
- ``tri5``  (n 3, w 5): the reference, ``core/triples`` unchanged: [L, c_along, c_across, z_B - z_A, z_C - z_A].
- ``sides`` (n 3, w 3): the three 3-D side lengths, sorted (the key of STD and Outram); ``core/triples`` STD form.
- ``quad``  (n 4, w 8): the triple key of A, B, C plus the fourth point D in the frame of AB: [L, c_along, c_across,
  z_B - z_A, z_C - z_A, d_along, d_across, z_D - z_A]. Order: AB = the pair with the largest horizontal distance,
  A = the end with the smaller sum of horizontal distances to the other two, C = the nearer of the other two to A
  (horizontal), D = the last.
- ``astro4`` (n 4, w 4; docs/key_ablation_final.md): the quad code of astrometry.net (Lang et al. 2010) on the
  horizontal coordinates. AB = the pair with the largest horizontal distance; the similarity (rotation, scale,
  translation of the plane) that takes A to (0, 0) and B to (1, 1) takes C and D to (x_C, y_C), (x_D, y_D); the
  code is kappa [x_C, y_C, x_D, y_D]. Symmetry rule of Lang et al.: x_C + x_D <= 1 (else A and B swap, the code
  becomes 1 - code), then x_C <= x_D (else C and D swap). Heights are not used. kappa = L_med / sqrt(2) (``ASTRO_KAPPA``,
  set by the runner): it turns code units into metres at the median span L_med of the own map's quads, so that the
  radius in metres of the other keys holds at the median span. The code does not change with the pose (and with scale).
- ``astro5`` (n 4, w 5): ``astro4`` plus the metric span L = |AB| (horizontal, metres): no longer scale-free.
Query orderings (slack s = order_slack = 0.6 m): the rule of the triples (AB within s of the longest, the A rule
within 3 s); pair: dz >= -s; quad: AB within s, A rule (sums) within 3 s, C rule within 3 s.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

from ellipse_recog.core import triples as TR

KEYS = {'pair': (2, 2), 'tri3': (3, 3), 'tri5': (3, 5), 'sides': (3, 3), 'quad': (4, 8), 'astro4': (4, 4),
        'astro5': (4, 5)}
ASTRO_KAPPA = {'value': None}     # metres per code unit of the astrometry keys (set by the runner, rule above)
PERM = {n: np.array(list(permutations(range(n)))) for n in (2, 3, 4)}


def npoints(key):
    return KEYS[key][0]


def width(key):
    return KEYS[key][1]


# ---- map side (numpy, float64) ---------------------------------------------------------------------------------------
def _pair_desc(P, xp):
    a, b = P[..., 0, :], P[..., 1, :]
    d = b[..., :2] - a[..., :2]
    L = (d[..., 0] ** 2 + d[..., 1] ** 2) ** 0.5
    return xp.stack([L, b[..., 2] - a[..., 2]], -1), L


def _quad_desc(P, xp):
    a, b, c, d4 = P[..., 0, :], P[..., 1, :], P[..., 2, :], P[..., 3, :]
    d = b[..., :2] - a[..., :2]
    L = (d[..., 0] ** 2 + d[..., 1] ** 2) ** 0.5
    Lc = xp.maximum(L, xp.full_like(L, 1e-30)) if xp is np else L.clamp_min(1e-30)
    ux, uy = d[..., 0] / Lc, d[..., 1] / Lc
    rx, ry = c[..., 0] - a[..., 0], c[..., 1] - a[..., 1]
    sx, sy = d4[..., 0] - a[..., 0], d4[..., 1] - a[..., 1]
    return xp.stack([L, rx * ux + ry * uy, -rx * uy + ry * ux, b[..., 2] - a[..., 2], c[..., 2] - a[..., 2],
                     sx * ux + sy * uy, -sx * uy + sy * ux, d4[..., 2] - a[..., 2]], -1), L


def _astro_xy(P, xp):
    """Code coordinates of C and D (points 2, 3) in the frame A -> (0, 0), B -> (1, 1) (horizontal), and |AB|."""
    a, b = P[..., 0, :], P[..., 1, :]
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    L2 = dx * dx + dy * dy
    L2c = xp.maximum(L2, xp.full_like(L2, 1e-30)) if xp is np else L2.clamp_min(1e-30)
    wr, wi = (dx + dy) / L2c, (dx - dy) / L2c
    out = []
    for k in (2, 3):
        zx, zy = P[..., k, 0] - a[..., 0], P[..., k, 1] - a[..., 1]
        out += [zx * wr - zy * wi, zx * wi + zy * wr]
    return out, L2 ** 0.5


def _astro_desc(key, P, xp):
    kap = ASTRO_KAPPA['value']
    if kap is None:
        raise RuntimeError('ASTRO_KAPPA is not set')
    (xc, yc, xd, yd), L = _astro_xy(P, xp)
    cols = [kap * xc, kap * yc, kap * xd, kap * yd] + ([L] if key == 'astro5' else [])
    return xp.stack(cols, -1), L, (xc, yc, xd, yd)


def _hd(P):
    d = P[..., :, None, :2] - P[..., None, :, :2]
    return ((d ** 2).sum(-1)) ** 0.5


def canonical(key, P):
    """Map tuples P (T, n, 3) -> descriptors (T, w), canonical order (T, n), validity (T,)."""
    P = np.asarray(P, np.float64)
    if key == 'tri5':
        return TR.canonical(P)
    if key == 'tri3':
        h, o, v = TR.canonical(P)
        return h[:, :3].copy(), o, v
    if key == 'sides':
        return TR.canonical_std(P)
    n, w = KEYS[key]
    if len(P) == 0:
        return np.empty((0, w)), np.empty((0, n), int), np.empty(0, bool)
    row = np.arange(len(P))
    if key == 'pair':
        flip = P[:, 1, 2] < P[:, 0, 2]
        order = np.where(flip[:, None], np.array([[1, 0]]), np.array([[0, 1]]))
        h, L = _pair_desc(np.take_along_axis(P, order[:, :, None], axis=1), np)
    elif key == 'quad':
        hd = _hd(P)
        pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        rest = np.array([[2, 3], [1, 3], [1, 2], [0, 3], [0, 2], [0, 1]])
        k = np.argmax(hd[:, pairs[:, 0], pairs[:, 1]], axis=1)
        ab, cd = pairs[k].copy(), rest[k].copy()
        sa = hd[row, ab[:, 0], cd[:, 0]] + hd[row, ab[:, 0], cd[:, 1]]
        sb = hd[row, ab[:, 1], cd[:, 0]] + hd[row, ab[:, 1], cd[:, 1]]
        fl = sa > sb
        ab[fl] = ab[fl, ::-1]
        fc = hd[row, ab[:, 0], cd[:, 0]] > hd[row, ab[:, 0], cd[:, 1]]
        cd[fc] = cd[fc, ::-1]
        order = np.column_stack([ab, cd])
        h, L = _quad_desc(np.take_along_axis(P, order[:, :, None], axis=1), np)
    elif key in ('astro4', 'astro5'):
        hd = _hd(P)
        pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        rest = np.array([[2, 3], [1, 3], [1, 2], [0, 3], [0, 2], [0, 1]])
        k = np.argmax(hd[:, pairs[:, 0], pairs[:, 1]], axis=1)
        ab, cd = pairs[k].copy(), rest[k].copy()
        (xc, _, xd, _), _ = _astro_xy(np.take_along_axis(P, np.column_stack([ab, cd])[:, :, None], axis=1), np)
        fl = xc + xd > 1.0                       # A and B swap: x -> 1 - x for both points
        ab[fl] = ab[fl, ::-1]
        (xc, _, xd, _), _ = _astro_xy(np.take_along_axis(P, np.column_stack([ab, cd])[:, :, None], axis=1), np)
        fc = xc > xd
        cd[fc] = cd[fc, ::-1]
        order = np.column_stack([ab, cd])
        h, L, _ = _astro_desc(key, np.take_along_axis(P, order[:, :, None], axis=1), np)
    else:
        raise ValueError(key)
    valid = np.isfinite(h).all(1) & (L > 1e-6)
    return h, order, valid


# ---- query side (torch, GPU) -----------------------------------------------------------------------------------------
def variants(key, P, slack: float):
    """Query tuples P (T, n, 3) float64 on the GPU: descriptors of every valid ordering (V, w), |AB| (V,), tuple
    index (V,), ordering index into PERM[n] (V,)."""
    import torch
    if key == 'tri5':
        return TR.variants(P, slack)
    if key == 'tri3':
        h, L, ti, oi = TR.variants(P, slack)
        return h[:, :3].contiguous(), L, ti, oi
    if key == 'sides':
        return TR.variants_std(P, slack)
    n = KEYS[key][0]
    perm = torch.as_tensor(PERM[n], device=P.device)
    pp = P[:, perm]                                              # (T, n!, n, 3)
    if key == 'pair':
        h, L = _pair_desc(pp, torch)
        good = (h[..., 1] >= -slack - 1e-10) & (L > 1e-6) & torch.isfinite(h).all(-1)
    elif key in ('astro4', 'astro5'):
        # AB within s of the longest pair; the two symmetry rules within 3 s in metres at the median span
        kap = ASTRO_KAPPA['value']
        hd = _hd(pp)
        good = hd[..., 0, 1] >= hd.amax((-1, -2)) - slack - 1e-10
        h, L, (xc, yc, xd, yd) = _astro_desc(key, pp, torch)
        good &= kap * (xc + xd) <= kap + 3 * slack + 1e-10
        good &= kap * xc <= kap * xd + 3 * slack + 1e-10
        good &= (L > 1e-6) & torch.isfinite(h).all(-1)
    else:
        hd = _hd(pp)
        good = hd[..., 0, 1] >= hd.amax((-1, -2)) - slack - 1e-10
        good &= hd[..., 0, 2] + hd[..., 0, 3] <= hd[..., 1, 2] + hd[..., 1, 3] + 3 * slack + 1e-10
        good &= hd[..., 0, 2] <= hd[..., 0, 3] + 3 * slack + 1e-10
        h, L = _quad_desc(pp, torch)
        good &= (L > 1e-6) & torch.isfinite(h).all(-1)
    ti, oi = torch.nonzero(good, as_tuple=True)
    return h[ti, oi], L[ti, oi], ti, oi


def mirror_sign(key):
    """Descriptor columns that change sign under y -> -y (mirrored map parts)."""
    if key in ('astro4', 'astro5'):
        raise ValueError('astrometry keys: no mirrored map parts (a mirror changes the code beyond a sign)')
    return {'pair': [], 'tri3': [2], 'tri5': [2], 'sides': [], 'quad': [2, 6]}[key]
