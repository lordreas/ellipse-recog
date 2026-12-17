"""Phase 0b feature detectors, the same on the ground mosaic and on the map (all settings chosen on the development
sequences; listed in docs/lamaria_aerial0b.md).

- markings(): typed road-marking landmarks. Paint = bright, thin, flat: white top-hat with a disc of 1.1 m, relative
  contrast top-hat / opening > MK_REL and top-hat > MK_ABS grey levels; connected components (8-neighbours) of at least
  0.08 m2, shape from the principal axes (length L, width = area / L, fill = area / (L x extent across)).
    dash   : width 0.08-0.45 m, length 1.0-12 m, L / width >= 4, fill >= 0.45 -> its 2 ends     (type 0, 'dash end')
    stripe : width 0.45-0.9 m, length 1.5-8 m, L / width >= 2.5, fill >= 0.45 -> its 4 corners (type 1, 'stripe
             corner': crosswalk stripes, stop lines, wide edge lines)
  Landmarks within 0.3 m of the invalid area are dropped (cut by the edge of the view).
- segments(): LSD (OpenCV, standard refinement) on the image at 0.1 m (SEG; 0.2 and 0.3 m were worse on R_11_5cp),
  segments of at least 1.5 m whose 11 sample points all lie in the valid area eroded by 0.3 m.
- line_points(): points from the segments: ends (kind 0) and junctions (kind 1: two segments at 30 deg or more whose
  lines cross within 0.5 m of both segments); radius NMS 0.3 m per kind (longer segments first).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.aerial.landmarks import radius_nms

MK_REL, MK_ABS, MK_DISC_M = 0.35, 12.0, 1.1
SEG = dict(scale_m=0.1, min_len_m=1.5)


def fill_invalid(img, valid, sigma_px=15):
    """Invalid pixels take the local mean of the valid ones (normalised convolution), so no edge at the border."""
    g = img.astype(np.float32)
    v = valid.astype(np.float32)
    num = cv2.GaussianBlur(g * v, (0, 0), sigma_px)
    den = cv2.GaussianBlur(v, (0, 0), sigma_px)
    mean = float(g[valid].mean()) if valid.any() else 100.0
    f = np.where(den > 1e-3, num / np.maximum(den, 1e-3), mean)
    return np.where(valid, g, f).astype(np.float32)


def inner(valid, m, gsd):
    b = max(1, int(round(m / gsd)))
    return cv2.erode(valid.astype(np.uint8), np.ones((2 * b + 1, 2 * b + 1), np.uint8)) > 0


def paint_mask(img, valid, gsd=0.1, rel=MK_REL, absd=MK_ABS, open_px=0):
    g = fill_invalid(img, valid)
    r = max(1, int(round(MK_DISC_M / gsd / 2)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    op = cv2.morphologyEx(g, cv2.MORPH_OPEN, k)
    th = g - op
    pm = (th > absd) & (th / np.maximum(op, 20.0) > rel) & valid
    if open_px:
        pm = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8)) > 0
    return pm


def markings(img, valid, gsd=0.1, rel=MK_REL, absd=MK_ABS, open_px=0, return_mask=False):
    """Typed marking landmarks: dict xy (pixels, x right / y down), type (0 dash end, 1 stripe corner), comp (id)."""
    pm = paint_mask(img, valid, gsd, rel, absd, open_px)
    n, lab, st, _ = cv2.connectedComponentsWithStats(pm.astype(np.uint8), connectivity=8)
    ok_in = inner(valid, 0.3, gsd)
    xy, ty, comp, shapes = [], [], [], []
    min_px = 0.08 / gsd ** 2
    for c in range(1, n):
        a = st[c, cv2.CC_STAT_AREA]
        if a < min_px or max(st[c, cv2.CC_STAT_WIDTH], st[c, cv2.CC_STAT_HEIGHT]) * gsd > 14:
            continue
        x0, y0 = st[c, cv2.CC_STAT_LEFT], st[c, cv2.CC_STAT_TOP]
        ys, xs = np.nonzero(lab[y0:y0 + st[c, cv2.CC_STAT_HEIGHT], x0:x0 + st[c, cv2.CC_STAT_WIDTH]] == c)
        P = np.c_[xs + x0, ys + y0].astype(float)
        mu = P.mean(0)
        if len(P) < 3:
            continue
        ev, evec = np.linalg.eigh(np.cov((P - mu).T))
        u, v = evec[:, 1], evec[:, 0]
        pu, pv = (P - mu) @ u, (P - mu) @ v
        L = (pu.max() - pu.min() + 1) * gsd
        E = (pv.max() - pv.min() + 1) * gsd
        Wd = a * gsd * gsd / L
        fill = a * gsd * gsd / (L * E)
        if fill < 0.45:
            continue
        if 0.08 <= Wd <= 0.45 and 1.0 <= L <= 12 and L / Wd >= 4:
            t = 0
            pts = [mu + pu.min() * u, mu + pu.max() * u]
        elif 0.45 < Wd <= 0.9 and 1.5 <= L <= 8 and L / Wd >= 2.5:
            t = 1
            pts = [mu + a_ * u + b_ * v for a_ in (pu.min(), pu.max()) for b_ in (pv.min(), pv.max())]
        else:
            continue
        shapes.append((t, L, Wd))
        for p in pts:
            j, i = int(round(p[0])), int(round(p[1]))
            if 0 <= i < valid.shape[0] and 0 <= j < valid.shape[1] and ok_in[i, j]:
                xy.append(p)
                ty.append(t)
                comp.append(c)
    out = dict(xy=np.array(xy, float).reshape(-1, 2), type=np.array(ty, int), comp=np.array(comp, int),
               n_dash=sum(s[0] == 0 for s in shapes), n_stripe=sum(s[0] == 1 for s in shapes))
    if return_mask:
        out['mask'] = pm
    return out


def segments(img, valid, gsd=0.1, scale_m=None, min_len_m=None):
    scale_m = scale_m or SEG['scale_m']
    min_len_m = min_len_m or SEG['min_len_m']
    """LSD segments (N, 4) in pixels of img (x0, y0, x1, y1)."""
    f = gsd / scale_m
    g = fill_invalid(img, valid)
    if f != 1:
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    s = lsd.detect(np.clip(g, 0, 255).astype(np.uint8))[0]
    if s is None:
        return np.zeros((0, 4))
    s = s.reshape(-1, 4).astype(np.float64) / f
    L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) * gsd
    s = s[L >= min_len_m]
    if not len(s):
        return s
    ok_in = inner(valid, 0.3, gsd)
    t = np.linspace(0, 1, 11)
    X = s[:, None, 0] + t * (s[:, None, 2] - s[:, None, 0])
    Y = s[:, None, 1] + t * (s[:, None, 3] - s[:, None, 1])
    j = np.clip(np.round(X).astype(int), 0, valid.shape[1] - 1)
    i = np.clip(np.round(Y).astype(int), 0, valid.shape[0] - 1)
    inside = (X >= 0) & (X < valid.shape[1]) & (Y >= 0) & (Y < valid.shape[0]) & ok_in[i, j]
    return s[inside.all(1)]


def seg_ground_share(s, ground):
    """Share of the 11 sample points of each segment (pixels) on the ground mask."""
    if not len(s):
        return np.zeros(0)
    t = np.linspace(0, 1, 11)
    X = s[:, None, 0] + t * (s[:, None, 2] - s[:, None, 0])
    Y = s[:, None, 1] + t * (s[:, None, 3] - s[:, None, 1])
    j = np.clip(np.round(X).astype(int), 0, ground.shape[1] - 1)
    i = np.clip(np.round(Y).astype(int), 0, ground.shape[0] - 1)
    return ground[i, j].mean(1)


def _pt_seg_dist(p, a, b):
    d = b - a
    t = np.clip(((p - a) @ d) / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t * d))


def line_points(s, gsd=0.1, min_angle_deg=30.0, near_m=0.5, nms_m=0.3):
    """Ends (kind 0) and junctions (kind 1) of segments s (pixels). Returns xy (pixels), kind."""
    if not len(s):
        return np.zeros((0, 2)), np.zeros(0, int)
    L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    d = np.mod(np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0]), np.pi)
    pts, kind, sc = [s[:, :2], s[:, 2:]], [np.zeros(len(s), int)] * 2, [L, L]
    mid = 0.5 * (s[:, :2] + s[:, 2:])
    jp, jsc = [], []
    if len(s) > 1:
        tree = cKDTree(mid)
        near = near_m / gsd
        for i, j in tree.query_pairs(0.5 * L.max() + near):
            if np.linalg.norm(mid[i] - mid[j]) > 0.5 * (L[i] + L[j]) + near:
                continue
            da = abs(d[i] - d[j])
            if min(da, np.pi - da) < np.radians(min_angle_deg):
                continue
            p, r = s[i, :2], s[i, 2:] - s[i, :2]
            q, t = s[j, :2], s[j, 2:] - s[j, :2]
            den = r[0] * t[1] - r[1] * t[0]
            if abs(den) < 1e-9:
                continue
            u = ((q[0] - p[0]) * t[1] - (q[1] - p[1]) * t[0]) / den
            x = p + u * r
            if _pt_seg_dist(x, s[i, :2], s[i, 2:]) <= near and _pt_seg_dist(x, s[j, :2], s[j, 2:]) <= near:
                jp.append(x)
                jsc.append(min(L[i], L[j]))
    if jp:
        pts.append(np.array(jp))
        kind.append(np.ones(len(jp), int))
        sc.append(np.array(jsc))
    xy, kind, sc = np.concatenate(pts), np.concatenate(kind), np.concatenate(sc)
    keep = []
    for k in (0, 1):
        idx = np.flatnonzero(kind == k)
        if len(idx):
            keep.append(idx[radius_nms(xy[idx], sc[idx], nms_m / gsd)])
    keep = np.concatenate(keep) if keep else np.zeros(0, int)
    return xy[keep], kind[keep]


def seg_match(q, m, ang_deg, off_m, overlap=0.5):
    """Share of query segments q (N, 4; metres, E/N) with a map segment m (M, 4) within ang_deg of direction and off_m
    of perpendicular offset (query mid point to the map line), whose overlap along the map segment is at least
    ``overlap`` of the query length."""
    if not len(q) or not len(m):
        return 0.0
    mm = 0.5 * (m[:, :2] + m[:, 2:])
    Lm = np.hypot(m[:, 2] - m[:, 0], m[:, 3] - m[:, 1])
    um = (m[:, 2:] - m[:, :2]) / np.maximum(Lm, 1e-9)[:, None]
    qm = 0.5 * (q[:, :2] + q[:, 2:])
    Lq = np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    uq = (q[:, 2:] - q[:, :2]) / np.maximum(Lq, 1e-9)[:, None]
    tree = cKDTree(mm)
    cand = tree.query_ball_point(qm, 0.5 * Lq + 0.5 * Lm.max() + off_m)
    ca = np.cos(np.radians(ang_deg))
    hit = np.zeros(len(q), bool)
    for i, c in enumerate(cand):
        if not c:
            continue
        c = np.asarray(c)
        cos = np.abs(um[c] @ uq[i])
        c = c[cos >= ca]
        if not len(c):
            continue
        rel = qm[i] - m[c, :2]
        perp = np.abs(rel[:, 0] * um[c, 1] - rel[:, 1] * um[c, 0])
        c = c[perp <= off_m]
        if not len(c):
            continue
        a = (q[i, :2] - m[c, :2]) * um[c]
        b = (q[i, 2:] - m[c, :2]) * um[c]
        ta, tb = a.sum(1), b.sum(1)
        lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
        ov = np.minimum(hi, Lm[c]) - np.maximum(lo, 0)
        hit[i] = np.any(ov >= overlap * Lq[i])
    return float(hit.mean())
