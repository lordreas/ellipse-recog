"""Classical point detectors for the landmark study (part 3), the same on a drone image and on a satellite chunk,
both at 0.25 m per pixel. Each returns pixel positions and per-point attributes:

    xy (N, 2) pixels, score (N,), kind (N,) int, dir1 (N,), dir2 (N,) radians in [0, pi) or NaN, size (N,) metres

Detectors:
- ``corners``: Harris, Shi-Tomasi (minimum eigenvalue) or FAST on the grey image resampled to ``scale_m`` per pixel,
  local maxima, radius NMS ``nms_m``, strongest ``density`` per km2;
- ``lines``: LSD segments (``min_len_m``), landmarks from them: kind 0 junction (two segment ends within ``join_m``,
  angle >= 30 deg: the intersection of the two lines), kind 1 crossing (two segment interiors cross), kind 2 end point,
  kind 3 mid point of a long segment (>= ``long_m``); dir1 / dir2 = the line directions;
- ``treetops``: vegetation (normalised excess green) and either the maxima of its distance transform (crown centres,
  ``mode = 'dt'``) or the brightness maxima inside it (sunlit tops, ``mode = 'bright'``); size = crown radius.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .landmarks import radius_nms


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)


def _inner(valid, border_px):
    b = max(1, int(round(border_px)))
    return cv2.erode(valid.astype(np.uint8), np.ones((2 * b + 1, 2 * b + 1), np.uint8)) > 0


def _resample(a, f):
    if abs(f - 1) < 1e-9:
        return a
    if f < 1:
        a = cv2.GaussianBlur(a, (0, 0), 0.5 / f)
    return cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)


def _empty():
    z = np.zeros(0)
    return dict(xy=np.zeros((0, 2)), score=z, kind=np.zeros(0, int), dir1=z, dir2=z, size=z)


def _local_max(R, inner, size=3):
    dil = cv2.dilate(R, np.ones((size, size), np.uint8))
    ys, xs = np.nonzero((R >= dil) & (R > 0) & inner)
    return np.c_[xs, ys].astype(np.float64), R[ys, xs]


def _cap(xy, sc, valid, gsd, nms_m, density):
    if not len(xy):
        return np.zeros(0, int)
    keep = radius_nms(xy, sc, nms_m / gsd)
    area = valid.sum() * gsd * gsd / 1e6
    return keep[:max(1, int(round(density * area)))]


ORIENT_FIELDS = ('o2', 'o4', 'oh', 'coh2', 'coh4', 'pol', 'bis', 'qpol')


def orientations(img, xy, gsd=0.25, sigma_m=0.5, win_m=2.0):
    """Edge directions at the points ``xy`` (pixels of ``img``) in the image's 'up' frame (x right, y up):
    - ``o2``: structure tensor (doubled angle), the edge direction modulo pi; ``coh2`` its coherence (0-1);
    - ``o4``: the same with the quadrupled angle, modulo pi/2 (the two edges of a right-angle corner agree);
    - ``oh``: the peak of the gradient-orientation histogram (36 bins over pi, magnitude-weighted, Gaussian window),
      the edge direction modulo pi.
    Gradients after a Gaussian of ``sigma_m``; window: Gaussian of ``win_m`` (histogram: radius 2 ``win_m``)."""
    n = len(xy)
    out = {k: np.full(n, np.nan) for k in ORIENT_FIELDS}
    if not n:
        return out
    g = _gray(img)
    s = max(sigma_m / gsd, 0.3)
    g = cv2.GaussianBlur(g, (0, 0), s)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m2 = gx * gx + gy * gy
    c2, s2 = gx * gx - gy * gy, 2 * gx * gy
    w = win_m / gsd
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), w)                       # noqa: E731
    C2, S2, M2 = blur(c2), blur(s2), blur(m2)
    inv = 1.0 / np.maximum(m2, 1e-6)
    C4, S4 = blur((c2 * c2 - s2 * s2) * inv), blur(2 * c2 * s2 * inv)
    H, W = g.shape
    ij = np.clip(np.round(xy).astype(int), 0, [W - 1, H - 1])
    r, c = ij[:, 1], ij[:, 0]
    # image angles (x right, y down): gradient direction phi; edge = phi + pi/2; 'up' frame = minus the image angle
    phi2 = 0.5 * np.arctan2(S2[r, c], C2[r, c])
    out['o2'] = np.mod(-(phi2 + np.pi / 2), np.pi)
    out['coh2'] = np.hypot(C2[r, c], S2[r, c]) / np.maximum(M2[r, c], 1e-6)
    phi4 = 0.25 * np.arctan2(S4[r, c], C4[r, c])
    out['o4'] = np.mod(-phi4, np.pi / 2)
    out['coh4'] = np.hypot(C4[r, c], S4[r, c]) / np.maximum(M2[r, c], 1e-6)
    # polarity: centre brighter (+1) or darker (-1) than its surround (difference of Gaussians of 1 m and 3 m)
    g0 = _gray(img)
    dog = cv2.GaussianBlur(g0, (0, 0), 1.0 / gsd) - cv2.GaussianBlur(g0, (0, 0), 3.0 / gsd)
    out['pol'] = np.sign(dog[r, c]).astype(np.float64)
    rad = int(np.ceil(2 * w))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    gw = np.exp(-(xx * xx + yy * yy) / (2 * w * w))
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    mag = np.sqrt(m2)
    for k in range(n):
        r0, r1, c0, c1 = max(r[k] - rad, 0), min(r[k] + rad + 1, H), max(c[k] - rad, 0), min(c[k] + rad + 1, W)
        a = ang[r0:r1, c0:c1].ravel()
        wt = (mag[r0:r1, c0:c1] * gw[r0 - r[k] + rad:r1 - r[k] + rad, c0 - c[k] + rad:c1 - c[k] + rad]).ravel()
        hist = np.bincount(np.minimum((a / np.pi * 36).astype(int), 35), wt, 36)
        hist = hist + 0.5 * (np.roll(hist, 1) + np.roll(hist, -1))
        b = int(np.argmax(hist))
        lft, mid, rgt = hist[b - 1], hist[b], hist[(b + 1) % 36]
        den = lft - 2 * mid + rgt
        off = 0.5 * (lft - rgt) / den if den < 0 else 0.0
        phi = (b + 0.5 + off) * np.pi / 36
        out['oh'][k] = np.mod(-(phi + np.pi / 2), np.pi)
        # the object quadrant of the corner: the axes of o4 split the window (radius win_m, without the central
        # 0.5 m) into 4 quadrants; the one whose mean grey value differs most from the other three is the object.
        # bis = its bisector (modulo 2 pi, 'up' frame), qpol = brighter (+1) or darker (-1) than the rest
        dy, dx = np.mgrid[r0 - r[k]:r1 - r[k], c0 - c[k]:c1 - c[k]]
        rr = np.hypot(dx, dy)
        inside = (rr <= w) & (rr >= 0.5 / gsd)
        if inside.sum() >= 8:
            a_img = -out['o4'][k]                                    # one axis, image frame
            q = (np.floor(np.mod(np.arctan2(dy, dx) - a_img, 2 * np.pi) / (np.pi / 2)).astype(int)) % 4
            vals = g0[r0:r1, c0:c1]
            mk = np.array([vals[inside & (q == i)].mean() if np.any(inside & (q == i)) else np.nan for i in range(4)])
            if np.all(np.isfinite(mk)):
                dev = np.array([mk[i] - np.mean(np.delete(mk, i)) for i in range(4)])
                kq = int(np.argmax(np.abs(dev)))
                out['bis'][k] = np.mod(-(a_img + (kq + 0.5) * np.pi / 2), 2 * np.pi)
                out['qpol'][k] = np.sign(dev[kq])
    return out


def local_select(xy, score, r_px):
    """Rows of the points that are the strongest within ``r_px`` (ties: the lower row), by falling score. Depends on
    the neighbours only (no count per area)."""
    if not len(xy):
        return np.zeros(0, int)
    from scipy.spatial import cKDTree
    keep = []
    for i, nb in enumerate(cKDTree(xy).query_ball_point(xy, r_px)):
        nb = np.asarray(nb)
        nb = nb[nb != i]
        if not len(nb) or np.all((score[nb] < score[i]) | ((score[nb] == score[i]) & (nb > i))):
            keep.append(i)
    keep = np.asarray(keep, int)
    return keep[np.argsort(-score[keep], kind='stable')]


def corners(img, valid, gsd=0.25, method='harris', scale_m=0.5, nms_m=3.0, density=3000.0, border_m=3.0,
            orient=None, osigma_m=0.5, owin_m=2.0, select='top', local_r_m=8.0):
    """``orient`` (off by default): 'o2', 'o4' or 'oh' (see ``orientations``) becomes ``dir1``; the other fields of
    ``orientations`` are returned as extra keys. ``select``: 'top' (radius NMS ``nms_m``, the strongest ``density``
    per km2) or 'local' (option of 2026-11-23: a corner is kept if it is the strongest within ``local_r_m``; no count
    per area)."""
    f = gsd / scale_m
    g = _resample(_gray(img), f)
    v = _resample(valid.astype(np.uint8) * 255, f) > 200
    inner = _inner(v, border_m / scale_m)
    if method == 'harris':
        R = cv2.cornerHarris(g, 3, 3, 0.04)
        xy, sc = _local_max(R, inner)
    elif method == 'shi':
        R = cv2.cornerMinEigenVal(g, 3, 3)
        xy, sc = _local_max(R, inner)
    elif method == 'fast':
        kp = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True).detect(g.astype(np.uint8))
        xy = np.array([k.pt for k in kp]).reshape(-1, 2)
        sc = np.array([k.response for k in kp], float)
        if len(xy):
            ij = np.clip(np.round(xy).astype(int), 0, [inner.shape[1] - 1, inner.shape[0] - 1])
            ok = inner[ij[:, 1], ij[:, 0]]
            xy, sc = xy[ok], sc[ok]
    else:
        raise ValueError(method)
    xy = xy / f
    keep = _cap(xy, sc, valid, gsd, nms_m, density) if select == 'top' else local_select(xy, sc, local_r_m / gsd)
    n = len(keep)
    out = dict(xy=xy[keep], score=sc[keep], kind=np.zeros(n, int), dir1=np.full(n, np.nan), dir2=np.full(n, np.nan),
               size=np.zeros(n))
    if orient:
        o = orientations(img, out['xy'], gsd, osigma_m, owin_m)
        out.update(o)
        out['dir1'] = o[orient]
    return out


def _seg_dir(s):
    """Direction in the image's 'up' frame (x right, y up), modulo pi."""
    return np.mod(np.arctan2(-(s[:, 3] - s[:, 1]), s[:, 2] - s[:, 0]), np.pi)


def lines(img, valid, gsd=0.25, scale_m=0.25, min_len_m=3.0, join_m=1.5, long_m=10.0, min_angle_deg=30.0,
          nms_m=2.0, border_m=3.0):
    f = gsd / scale_m
    g = _resample(_gray(img), f).astype(np.uint8)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = lsd.detect(g)[0]
    if segs is None:
        return _empty()
    s = segs.reshape(-1, 4).astype(np.float64) / f
    L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) * gsd
    s, L = s[L >= min_len_m], L[L >= min_len_m]
    if not len(s):
        return _empty()
    d = _seg_dir(s)
    pts, kinds, d1, d2, sc = [], [], [], [], []
    # junctions: two segment ends within join_m, angle >= min_angle: intersection of the two lines
    from scipy.spatial import cKDTree
    ends = np.r_[s[:, :2], s[:, 2:]]
    owner = np.r_[np.arange(len(s)), np.arange(len(s))]
    tree = cKDTree(ends)
    minang = math.radians(min_angle_deg)
    seen = set()
    for a, b in tree.query_pairs(join_m / gsd):
        i, j = owner[a], owner[b]
        if i == j or (min(i, j), max(i, j)) in seen:
            continue
        da = abs(d[i] - d[j])
        da = min(da, np.pi - da)
        if da < minang:
            continue
        seen.add((min(i, j), max(i, j)))
        p = _intersect(s[i], s[j])
        if p is None or np.linalg.norm(p - ends[a]) * gsd > 2 * join_m or np.linalg.norm(p - ends[b]) * gsd > 2 * join_m:
            continue
        pts.append(p)
        kinds.append(0)
        d1.append(d[i])
        d2.append(d[j])
        sc.append(min(L[i], L[j]))
    # crossings: interiors intersect
    if len(s) < 3000:
        mid = 0.5 * (s[:, :2] + s[:, 2:])
        mt = cKDTree(mid)
        for i, j in mt.query_pairs(0.5 * L.max() / gsd):
            if (min(i, j), max(i, j)) in seen:
                continue
            da = abs(d[i] - d[j])
            if min(da, np.pi - da) < minang:
                continue
            p = _intersect(s[i], s[j], inside=True, margin=join_m / gsd)
            if p is None:
                continue
            pts.append(p)
            kinds.append(1)
            d1.append(d[i])
            d2.append(d[j])
            sc.append(min(L[i], L[j]))
    for k in range(len(s)):                        # end points and mid points of long segments
        for e in (s[k, :2], s[k, 2:]):
            pts.append(e)
            kinds.append(2)
            d1.append(d[k])
            d2.append(np.nan)
            sc.append(L[k])
        if L[k] >= long_m:
            pts.append(0.5 * (s[k, :2] + s[k, 2:]))
            kinds.append(3)
            d1.append(d[k])
            d2.append(np.nan)
            sc.append(L[k])
    xy = np.array(pts, float).reshape(-1, 2)
    kinds, d1, d2, sc = np.array(kinds), np.array(d1), np.array(d2), np.array(sc, float)
    inner = _inner(valid, border_m / gsd)
    ij = np.clip(np.round(xy).astype(int), 0, [inner.shape[1] - 1, inner.shape[0] - 1])
    ok = inner[ij[:, 1], ij[:, 0]]
    xy, kinds, d1, d2, sc = xy[ok], kinds[ok], d1[ok], d2[ok], sc[ok]
    # NMS within each kind (junctions first by length of the shorter line)
    keep = []
    for k in np.unique(kinds):
        idx = np.flatnonzero(kinds == k)
        keep.append(idx[radius_nms(xy[idx], sc[idx], nms_m / gsd)])
    keep = np.concatenate(keep) if keep else np.zeros(0, int)
    return dict(xy=xy[keep], score=sc[keep], kind=kinds[keep], dir1=d1[keep], dir2=d2[keep], size=sc[keep])


def _intersect(a, b, inside=False, margin=0.0):
    p, r = a[:2], a[2:] - a[:2]
    q, t = b[:2], b[2:] - b[:2]
    den = r[0] * t[1] - r[1] * t[0]
    if abs(den) < 1e-9:
        return None
    u = ((q[0] - p[0]) * t[1] - (q[1] - p[1]) * t[0]) / den
    w = ((q[0] - p[0]) * r[1] - (q[1] - p[1]) * r[0]) / den
    if inside:
        mu = margin / max(np.linalg.norm(r), 1e-9)
        mw = margin / max(np.linalg.norm(t), 1e-9)
        if not (mu < u < 1 - mu and mw < w < 1 - mw):
            return None
    return p + u * r


def vegetation(img, thr=0.04):
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    exg = (2 * g - r - b) / (r + g + b + 1.0)
    return exg > thr


def treetops(img, valid, gsd=0.25, mode='dt', thr=0.04, min_radius_m=1.0, nms_m=3.0, density=3000.0, border_m=3.0):
    veg = vegetation(img, thr) & valid
    veg = cv2.morphologyEx(veg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    inner = _inner(valid, border_m / gsd)
    if mode == 'dt':
        dt = cv2.distanceTransform(veg, cv2.DIST_L2, 5) * gsd
        dt = cv2.GaussianBlur(dt, (0, 0), 0.5 / gsd)
        xy, sc = _local_max(dt.astype(np.float32), inner & (dt >= min_radius_m), size=int(2 * round(1.0 / gsd) + 1))
        size = sc
    else:
        gr = cv2.GaussianBlur(_gray(img), (0, 0), 1.0 / gsd)
        gr[veg == 0] = 0
        xy, sc = _local_max(gr, inner & (veg > 0), size=int(2 * round(1.0 / gsd) + 1))
        size = np.zeros(len(sc))
    keep = _cap(xy, sc, valid, gsd, nms_m, density)
    n = len(keep)
    return dict(xy=xy[keep], score=sc[keep], kind=np.zeros(n, int), dir1=np.full(n, np.nan), dir2=np.full(n, np.nan),
                size=np.asarray(size)[keep])


DETECTORS = {
    # name: (function, keyword arguments)
    'harris025': (corners, dict(method='harris', scale_m=0.25)),
    'harris05': (corners, dict(method='harris', scale_m=0.5)),
    'harris1': (corners, dict(method='harris', scale_m=1.0)),
    'harris05_d5k': (corners, dict(method='harris', scale_m=0.5, density=5000.0)),
    # the same points with edge directions (package A of the night 2026-11-23; dir1 = o2, all fields kept)
    'harris05_d5k_o': (corners, dict(method='harris', scale_m=0.5, density=5000.0, orient='o2')),
    'harris05_d5k_ow1': (corners, dict(method='harris', scale_m=0.5, density=5000.0, orient='o2', owin_m=1.0)),
    'harris05_d5k_ow3': (corners, dict(method='harris', scale_m=0.5, density=5000.0, orient='o2', owin_m=3.0)),
    'harris05_d5k_ow4': (corners, dict(method='harris', scale_m=0.5, density=5000.0, orient='o4', owin_m=4.0)),
    'harris05_d5k_ow4a': (corners, dict(method='harris', scale_m=0.5, density=5000.0, orient='o4', owin_m=4.0)),
    # local selection (the strongest within r), o4 directions: look ahead of the night 2026-11-23
    'harris05_l6': (corners, dict(method='harris', scale_m=0.5, orient='o4', owin_m=4.0, select='local', local_r_m=6.0)),
    'harris05_l8': (corners, dict(method='harris', scale_m=0.5, orient='o4', owin_m=4.0, select='local', local_r_m=8.0)),
    'harris05_l10': (corners, dict(method='harris', scale_m=0.5, orient='o4', owin_m=4.0, select='local',
                                   local_r_m=10.0)),
    'harris05_d5k_ow6': (corners, dict(method='harris', scale_m=0.5, density=5000.0, orient='o4', owin_m=6.0)),
    'harris05_d8k_ow4': (corners, dict(method='harris', scale_m=0.5, nms_m=2.0, density=8000.0, orient='o4',
                                       owin_m=4.0)),
    'harris05_d12k_ow4': (corners, dict(method='harris', scale_m=0.5, nms_m=1.5, density=12000.0, orient='o4',
                                        owin_m=4.0)),
    'harris05_d16k_ow4': (corners, dict(method='harris', scale_m=0.5, nms_m=1.25, density=16000.0, orient='o4',
                                        owin_m=4.0)),
    'harris05_d5k_os1': (corners, dict(method='harris', scale_m=0.5, density=5000.0, orient='o2', osigma_m=1.0,
                                       owin_m=3.0)),
    'harris05_d2k': (corners, dict(method='harris', scale_m=0.5, density=2000.0)),
    'harris05_n2': (corners, dict(method='harris', scale_m=0.5, nms_m=2.0, density=5000.0)),
    'harris05_n5': (corners, dict(method='harris', scale_m=0.5, nms_m=5.0, density=3000.0)),
    'harris05_d8k': (corners, dict(method='harris', scale_m=0.5, nms_m=2.0, density=8000.0)),
    'harris05_d12k': (corners, dict(method='harris', scale_m=0.5, nms_m=1.5, density=12000.0)),
    'harris025_d8k': (corners, dict(method='harris', scale_m=0.25, nms_m=2.0, density=8000.0)),
    'shi05': (corners, dict(method='shi', scale_m=0.5)),
    'shi1': (corners, dict(method='shi', scale_m=1.0)),
    'fast05': (corners, dict(method='fast', scale_m=0.5)),
    'fast1': (corners, dict(method='fast', scale_m=1.0)),
    'lsd025': (lines, dict(scale_m=0.25)),
    'lsd05': (lines, dict(scale_m=0.5, min_len_m=4.0)),
    'tree_dt': (treetops, dict(mode='dt')),
    'tree_bright': (treetops, dict(mode='bright')),
}
