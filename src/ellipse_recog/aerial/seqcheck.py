"""Agreement of consecutive queries of one flight (brief "seq", docs/sat_seq.md): a decision without images.

Every query has its own hypothesis list from the hash vote (map pose of its nadir point and heading, a score). Two
queries of the same flight with a known relative motion agree if a hypothesis of the first, moved by the motion, is a
hypothesis of the second within a tolerance. No image and no ground truth enter this module.

Pose convention (as the engine's hypothesis lists): ``p_map = R(head) q + t`` for query points ``q`` in metres of the
query frame (levelled image, x right, y up, origin at the nadir point, scale from the measured height); ``t`` is the
map position of the nadir point. A motion ``(phi, d)`` of query b in the frame of query a: the nadir point of b is at
``d`` (metres) in the frame of a, and the axes of b are turned by ``phi`` against those of a, so that
``head_b = head_a + phi`` and ``t_b = t_a + R(head_a) d``.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


def wrap(a):
    """Angle in [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def predict(head, t, phi: float, d) -> tuple[np.ndarray, np.ndarray]:
    """Poses of query b from poses (head (n,), t (n, >=2)) of query a and the motion (phi, d) of b in a's frame."""
    head = np.asarray(head, np.float64)
    t = np.asarray(t, np.float64)[..., :2]
    c, s = np.cos(head), np.sin(head)
    tb = t + np.stack([c * d[0] - s * d[1], s * d[0] + c * d[1]], -1)
    return wrap(head + phi), tb


def agreeing(head_a, t_a, head_b, t_b, phi: float, d, tol_m: float, tol_deg: float):
    """Index pairs (i, j) such that hypothesis i of a, moved by the motion, is within ``tol_m`` metres and
    ``tol_deg`` degrees of hypothesis j of b. Invalid hypotheses (NaN) never agree."""
    hp, tp = predict(head_a, t_a, phi, d)
    tb = np.asarray(t_b, np.float64)[:, :2]
    okb = np.isfinite(tb).all(1) & np.isfinite(np.asarray(head_b, np.float64))
    oka = np.isfinite(tp).all(1) & np.isfinite(hp)
    if not okb.any() or not oka.any():
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    jb = np.flatnonzero(okb)
    ia = np.flatnonzero(oka)
    tree = cKDTree(tb[jb])
    lists = tree.query_ball_point(tp[ia], tol_m)
    cnt = np.fromiter((len(x) for x in lists), np.int64, len(lists))
    if cnt.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    ii = np.repeat(ia, cnt)
    jj = jb[np.concatenate([np.asarray(x, np.int64) for x in lists if len(x)])]
    ok = np.abs(wrap(hp[ii] - np.asarray(head_b, np.float64)[jj])) <= math.radians(tol_deg)
    return ii[ok], jj[ok]


def oracle_motion(Ra, ta, Rb, tb) -> tuple[float, np.ndarray]:
    """ORACLE (evaluation only): the motion of b in a's frame from two map poses (R 2x2, t 2)."""
    ha = math.atan2(Ra[1, 0], Ra[0, 0])
    hb = math.atan2(Rb[1, 0], Rb[0, 0])
    d = np.asarray(Ra).T @ (np.asarray(tb)[:2] - np.asarray(ta)[:2])
    return float(wrap(hb - ha)), d


def chain_pixels(frames: list[int], motion: dict, min_n: int = 15):
    """3x3 similarity that maps pixels of the levelled image of ``frames[0]`` to pixels of ``frames[-1]``, chained
    over consecutive entries of the image motion table (``A`` of the key (a, b) maps pixels of a to pixels of b).
    None if a link is missing, not finite, or has fewer than ``min_n`` inliers."""
    M = np.eye(3)
    for a, b in zip(frames[:-1], frames[1:]):
        A, n = motion.get((int(a), int(b)), (None, 0))
        if A is None or not np.isfinite(A).all() or n < min_n:
            return None
        M = np.vstack([A, [0.0, 0.0, 1.0]]) @ M
    return M


def image_motion(chain: list[int], fa: int, fb: int, motion: dict, nadir: dict, scale: dict, gsd: float,
                 min_n: int = 15):
    """Motion (phi, d, s) of query b in the metric frame of query a from the image motion chain (no truth).

    ``chain``: the processed frames from the earlier to the later of the two (both included, consecutive in the
    motion table); ``nadir[f]``: the nadir pixel of the levelled image of f; ``scale[f]``: metres of the query
    frame per metre at the assumed height (measured height / assumed height, as the method scales its query);
    ``gsd``: metres per pixel of the levelled images at the assumed height. ``s`` is the scale of the chained
    similarity in metres (1 if the image motion and the measured heights agree); it is reported, not used."""
    M = chain_pixels(chain, motion, min_n)
    if M is None:
        return None
    if int(chain[0]) == int(fb):                       # pixels of b -> pixels of a directly
        Mba = M
    else:                                              # pixels of a -> pixels of b: invert
        Mba = np.linalg.inv(M)
    flip = np.array([1.0, -1.0])

    def b_to_a(q):
        px = q / scale[fb] / gsd * flip + nadir[fb]
        pa = px @ Mba[:2, :2].T + Mba[:2, 2]
        return (pa - nadir[fa]) * flip * gsd * scale[fa]
    o = b_to_a(np.zeros(2))
    e = b_to_a(np.array([1.0, 0.0])) - o
    return float(math.atan2(e[1], e[0])), o, float(np.hypot(*e))


def best_pair(ia, ib, score_a, score_b):
    """The agreeing pair with the best joint score (sum of the two scores); ties: the smaller rank sum."""
    if not len(ia):
        return None
    js = np.asarray(score_a)[ia] + np.asarray(score_b)[ib]
    o = np.lexsort((ia + ib, -js))[0]
    return int(ia[o]), int(ib[o]), float(js[o])


def window_support(head_q, t_q, score_q, others, tol_m: float, tol_deg: float):
    """Support of every hypothesis of the current query q in a window: ``others`` is a list of
    (head_w, t_w, score_w, phi, d) with the motion of w in the frame of q. Returns (support (n,), joint score (n,),
    partner index (n, len(others)), -1 = no agreeing hypothesis). Support counts q itself."""
    n = len(head_q)
    sup = np.ones(n, np.int64)
    joint = np.asarray(score_q, np.float64).copy()
    part = np.full((n, len(others)), -1, np.int64)
    for k, (hw, tw, sw, phi, d) in enumerate(others):
        ia, ib = agreeing(head_q, t_q, hw, tw, phi, d, tol_m, tol_deg)
        if not len(ia):
            continue
        sw = np.asarray(sw, np.float64)
        o = np.lexsort((ib, -sw[ib], ia))            # per hypothesis of q: its best-scored agreeing partner first
        ia, ib = ia[o], ib[o]
        first = np.r_[True, ia[1:] != ia[:-1]]
        ia, ib = ia[first], ib[first]
        sup[ia] += 1
        joint[ia] += sw[ib]
        part[ia, k] = ib
    return sup, joint, part
