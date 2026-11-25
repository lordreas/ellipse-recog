"""Agreement of two LiDAR scans of one drive (agent "lseq", docs/lidar_seq.md): the decision of docs/sat_seq.md for
the Boreas reference.

A scan's first hypothesis is the first group of the engine's vote: a planar pose (x, y, yaw) of the scan origin in the
map. A query that the single-view decision refuses is answered with its first hypothesis if the first hypothesis of a
partner scan of the same drive, moved by the relative motion of the two scans, lies within ``tol_m + tol_rel * |d|``
metres and ``tol_deg`` degrees of it. The partner is chosen by the distance between the scans along the motion source,
so that the two scans share no landmarks (docs/lidar_seq.md, M0).

The agreement test is ``aerial/seqcheck.agreeing`` (pose convention: ``head_b = head_a + phi``,
``t_b = t_a + R(head_a) d`` for the motion (phi, d) of scan b in the frame of scan a). No ground truth enters this
module: the caller passes the motion (an ORACLE motion from the truth in an evaluation, an odometry otherwise).
"""
from __future__ import annotations

import math

import numpy as np

from ..aerial.seqcheck import agreeing, wrap


def motion(pose_a, pose_b) -> tuple[float, np.ndarray]:
    """Motion (phi, d) of scan b in the frame of scan a from two planar poses (x, y, yaw)."""
    xa, ya, ha = (float(v) for v in pose_a[:3])
    xb, yb, hb = (float(v) for v in pose_b[:3])
    c, s = math.cos(ha), math.sin(ha)
    dx, dy = xb - xa, yb - ya
    return float(wrap(hb - ha)), np.array([c * dx + s * dy, -s * dx + c * dy])


def agree(hyp_a, hyp_b, phi: float, d, tol_m: float, tol_rel: float, tol_deg: float) -> bool:
    """True if hypothesis a (x, y, yaw), moved by the motion (phi, d) of b in a's frame, agrees with hypothesis b."""
    hyp_a = np.asarray(hyp_a, np.float64)
    hyp_b = np.asarray(hyp_b, np.float64)
    if not (np.isfinite(hyp_a[:3]).all() and np.isfinite(hyp_b[:3]).all()):
        return False
    tol = float(tol_m) + float(tol_rel) * float(np.hypot(*np.asarray(d, np.float64)[:2]))
    ia, _ = agreeing(hyp_a[None, 2], hyp_a[None, :2], hyp_b[None, 2], hyp_b[None, :2], phi, np.asarray(d, np.float64),
                     tol, tol_deg)
    return len(ia) > 0


def partners(stamps, pos, min_dist: float, max_extra: float, direction: str = 'past') -> np.ndarray:
    """Partner index per scan (-1: none) within one drive.

    ``stamps`` (n,): scan times; ``pos`` (n, 2): scan positions from the motion source (one frame for the whole
    drive). Past: the latest earlier scan at a straight-line distance of at least ``min_dist``. Both: the earlier or
    the later such scan, whichever is nearer in time (the earlier one on a tie). A candidate farther than
    ``min_dist + max_extra`` (a gap in the scan list) is not taken."""
    stamps = np.asarray(stamps)
    pos = np.asarray(pos, np.float64)
    order = np.argsort(stamps, kind='stable')
    st, P = stamps[order], pos[order]
    n = len(st)
    out = np.full(n, -1, np.int64)

    def search(i, step):
        j = i + step
        while 0 <= j < n:
            dist = float(np.hypot(*(P[j] - P[i])))
            if dist >= min_dist:
                return j if dist <= min_dist + max_extra else -1
            j += step
        return -1

    for i in range(n):
        jp = search(i, -1)
        if direction == 'past':
            out[i] = jp
            continue
        jn = search(i, 1)
        if jp < 0 or jn < 0:
            out[i] = max(jp, jn)
        else:
            out[i] = jp if (st[i] - st[jp]) <= (st[jn] - st[i]) else jn
    res = np.full(n, -1, np.int64)
    ok = out >= 0
    res[order[ok]] = order[out[ok]]
    return res


def corrupt(phi: float, d, rel_sigma: float, deg_per_m: float, rng) -> tuple[float, np.ndarray]:
    """A motion with odometry-like errors: Gaussian position error of ``rel_sigma * |d|`` per axis and heading error
    of ``deg_per_m * |d|`` degrees (1 sigma)."""
    d = np.asarray(d, np.float64)
    r = float(np.hypot(*d))
    e = rng.normal(0.0, 1.0, 3)
    return (float(wrap(phi + math.radians(deg_per_m * r) * e[2])),
            d + rel_sigma * r * e[:2])
