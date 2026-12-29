"""Vertical of a LiDAR cloud from the scene itself (no IMU, no ground truth).

Walls of buildings are vertical, floors and paths are close to level. The cloud is cut into voxels; the covariance of
the points of each voxel gives a normal and a planarity. Planar voxels vote for the vertical ``u``:

- a near-vertical surface (wall) wants ``n . u = 0``;
- a near-horizontal surface (floor, ground, ceiling) wants ``n`` parallel to ``u``.

``u`` minimises  sum_w a_w (n_w . u)^2 + b * sum_f a_f (1 - (n_f . u)^2)  over unit vectors = the eigenvector of the
smallest eigenvalue of  A_wall - b A_floor  (a = robust weight). The weights are re-computed from the residual angles
(Cauchy), with a shrinking scale, starting from ``u0`` (the sensor's z axis: the device is held within 45 deg of
upright). The sign of ``u`` is toward ``u0``.

Every step is a reduction over a voxel grid (sums of x and x x^T per voxel, a 3 x 3 eigen-decomposition per voxel,
then 3 x 3 sums over voxels): a few kernels on a GPU.

Quality: predicted 1-sigma angular error (deg) from the weighted residual spread and the information of the inlier
surfaces in the two tilt directions (large = weakly determined: one wall direction and no floor, vegetation, ...).
"""
from __future__ import annotations

import numpy as np

VOXEL = 1.0             # m, voxel edge for the local covariance (0.3 and 0.5 worse on 60 tuning queries)
MIN_POINTS = 12         # points per voxel
PLANAR = 0.02           # smallest / middle eigenvalue below this: planar voxel
LINEAR = 0.25           # middle / largest eigenvalue above this (not a line, e.g. a pole or a scan ring piece)
RANGE = (1.5, 40.0)     # m, points used (the operator's body is closer than 1.5 m)
FLOOR_WEIGHT = 0.2      # weight b of the horizontal surfaces against the walls
CLASS_DEG = 30.0        # first classification window: wall if |angle to the horizon of u| < this, floor likewise
SCALES_DEG = (8.0, 4.0, 2.0, 1.0, 1.0, 1.0)   # Cauchy scale per iteration


def voxel_normals(p: np.ndarray, voxel: float = VOXEL, min_points: int = MIN_POINTS, planar: float = PLANAR,
                  linear: float = LINEAR, rng=RANGE):
    """Normals (K, 3), point counts (K,) and centroids (K, 3) of the planar voxels of p (scan frame)."""
    p = np.asarray(p, np.float64)
    r = np.linalg.norm(p, axis=1)
    p = p[(r > rng[0]) & (r < rng[1])]
    if len(p) < min_points:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    k = np.floor(p / voxel).astype(np.int64)
    k -= k.min(0)
    dims = k.max(0) + 1
    key = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    m = len(cnt)
    keep = cnt >= min_points
    c = p - p.mean(0)                      # better conditioning of the sums
    s1 = np.stack([np.bincount(inv, c[:, i], m) for i in range(3)], 1)
    s2 = np.empty((m, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            s2[:, i, j] = s2[:, j, i] = np.bincount(inv, c[:, i] * c[:, j], m)
    s1, s2, n = s1[keep], s2[keep], cnt[keep].astype(np.float64)
    mu = s1 / n[:, None]
    C = s2 / n[:, None, None] - mu[:, :, None] * mu[:, None, :]
    w, V = np.linalg.eigh(C)               # ascending
    w = np.maximum(w, 1e-12)
    ok = (w[:, 0] / w[:, 1] < planar) & (w[:, 1] / w[:, 2] > linear)
    return V[ok, :, 0], n[ok], (mu + p.mean(0))[ok]


def estimate_up(p: np.ndarray, u0=(0.0, 0.0, 1.0), voxel: float = VOXEL, floor_weight: float = FLOOR_WEIGHT,
                class_deg: float = CLASS_DEG, scales_deg=SCALES_DEG, min_points: int = MIN_POINTS,
                planar: float = PLANAR, linear: float = LINEAR, rng=RANGE, normals=None):
    """Unit up vector (3,) in the frame of p and a quality dict (sigma_deg: predicted error; n_wall, n_floor:
    inlier voxels; ok: enough structure). u0: start value (sensor z axis, or an IMU vertical for the hybrid).
    normals: precomputed (n, counts) of voxel_normals to save the voxel pass."""
    u0 = np.asarray(u0, np.float64)
    u0 = u0 / np.linalg.norm(u0)
    N, cnt, _ = voxel_normals(p, voxel, min_points, planar, linear, rng) if normals is None else normals
    u = u0.copy()
    if len(N) < 10:
        return u, dict(sigma_deg=np.inf, n_wall=0, n_floor=0, ok=False)
    a0 = np.sqrt(cnt)                      # voxels with more points have better normals; damped
    cw = np.sin(np.radians(class_deg))
    for it, sc in enumerate(scales_deg):
        d = N @ u
        ad = np.abs(d)
        wall = ad < cw
        floor = ad > np.cos(np.radians(class_deg))
        rw = np.arcsin(np.clip(ad[wall], 0, 1))            # residual angle of a wall (rad)
        rf = np.arccos(np.clip(ad[floor], 0, 1))           # residual angle of a floor (rad)
        s = np.radians(sc)
        ww = a0[wall] / (1 + (rw / s) ** 2)
        wf = floor_weight * a0[floor] / (1 + (rf / s) ** 2)
        Nw, Nf = N[wall], N[floor]
        Mx = (Nw * ww[:, None]).T @ Nw - (Nf * wf[:, None]).T @ Nf
        ev, EV = np.linalg.eigh(Mx)
        un = EV[:, 0]
        if un @ u0 < 0:
            un = -un
        u = un
        cw = np.sin(np.radians(max(3 * sc, 10.0)))         # windows shrink with the scale
    # quality: residual spread and the information in the tangent plane of u
    d = N @ u
    ad = np.abs(d)
    s = np.radians(scales_deg[-1])
    wall = ad < np.sin(np.radians(10.0))
    floor = ad > np.cos(np.radians(10.0))
    rw, rf = np.arcsin(ad[wall]), np.arccos(np.clip(ad[floor], 0, 1))
    ww = a0[wall] / (1 + (rw / s) ** 2)
    wf = floor_weight * a0[floor] / (1 + (rf / s) ** 2)
    P = np.eye(3) - np.outer(u, u)
    g = N[wall] @ P
    Info = (g * ww[:, None]).T @ g + wf.sum() * P
    tot = ww.sum() + wf.sum()
    var = (np.sum(ww * rw ** 2) + np.sum(wf * rf ** 2)) / max(tot, 1e-9)
    ev = np.linalg.eigvalsh(Info)                         # one eigenvalue ~0 (along u)
    lam = ev[1]                                           # weakest tilt direction
    neff = tot ** 2 / max(np.sum(ww ** 2) + np.sum(wf ** 2), 1e-9)
    sigma = np.degrees(np.sqrt(var / max(lam, 1e-12) * tot / max(neff, 1.0))) if lam > 1e-9 else np.inf
    return u, dict(sigma_deg=float(sigma), n_wall=int(wall.sum()), n_floor=int(floor.sum()),
                   ok=bool(np.isfinite(sigma) and wall.sum() + floor.sum() >= 20))


FLOOR_BAND = (-2.6, -0.8)   # m along u: the floor or ground under a hand-held sensor (held at 1.8-1.9 m)
MAX_TILT_DEG = 55.0         # solutions further than this from the sensor z axis are dropped
FLOOR_GAIN = 3.0            # weight of the floor-band support against the wall support
FAR_DEG = 10.0              # prefer_z: a solution this far from the z-start solution is another basin
STARTS_DEG = 40.0           # extra start values: the sensor z axis tilted by this toward +-x, +-y


def estimate_up_multi(p: np.ndarray, voxel: float = VOXEL, starts_deg: float = STARTS_DEG, band=FLOOR_BAND,
                      max_tilt_deg: float = MAX_TILT_DEG, floor_gain: float = FLOOR_GAIN, select: str = 'prefer_z',
                      **kw):
    """Scene vertical with no prior: estimate_up from the sensor z axis and from four start values tilted by
    starts_deg. select='prefer_z' (default): the solution from the sensor z axis is kept unless a solution more than
    FAR_DEG away has a larger support (the tilted starts only rescue large tilts; nearby local minima of the tilted
    starts are ignored). select='max': of the distinct solutions the one with the largest support, where support = weight of the
    inlier walls (within 2 deg of vertical) + weight of the inlier horizontal voxels that lie in the floor band under
    the sensor (times floor_gain; a wall taken as floor has no floor under the sensor). Solutions more than
    max_tilt_deg from the sensor z axis are dropped. Guards against tilts near and beyond 45 deg."""
    nrm = voxel_normals(p, voxel, **{k: kw[k] for k in ('min_points', 'planar', 'linear', 'rng') if k in kw})
    N, cnt, cen = nrm
    est = {k: v for k, v in kw.items() if k not in ('min_points', 'planar', 'linear', 'rng')}
    a = np.radians(starts_deg)
    starts = [(0, 0, 1.0)] + [(np.sin(a) * dx, np.sin(a) * dy, np.cos(a)) for dx, dy in ((1, 0), (-1, 0), (0, 1),
                                                                                        (0, -1))]
    best, sols = None, []
    for i0, s0 in enumerate(starts):
        u, q = estimate_up(p, u0=s0, normals=nrm, **est)
        if not np.isfinite(q['sigma_deg']):
            continue
        if u[2] < 0:
            u = -u
        if u[2] < np.cos(np.radians(max_tilt_deg)):
            continue
        if any(np.degrees(np.arccos(np.clip(u @ v[0], -1, 1))) < 1.0 for v in sols):
            continue
        d = np.abs(N @ u)
        a0 = np.sqrt(cnt)
        h = cen @ u
        sup = a0[d < np.sin(np.radians(2.0))].sum() + floor_gain * \
            a0[(d > np.cos(np.radians(2.0))) & (h > band[0]) & (h < band[1])].sum()
        sols.append((u, q, sup, i0))
    if not sols:
        return np.array([0, 0, 1.0]), dict(sigma_deg=np.inf, n_wall=0, n_floor=0, ok=False, n_sol=0)
    z0 = [t for t in sols if t[3] == 0]
    if select == 'max' or not z0:
        u, q, sup, _ = max(sols, key=lambda t: t[2])
    else:            # 'prefer_z': the solution from the sensor z axis, unless a far one (a different basin) has more
        u, q, sup, _ = z0[0]
        far = [t for t in sols if np.degrees(np.arccos(np.clip(t[0] @ u, -1, 1))) > FAR_DEG and t[2] > sup]
        if far:
            u, q, sup, _ = max(far, key=lambda t: t[2])
    return u, dict(q, n_sol=len(sols), support=float(sup), sols=[(v[0], float(v[2]), v[3]) for v in sols])
