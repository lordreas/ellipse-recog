"""Landmark detectors of the satellite demo, the same kinds in both views (step G2).

Both views are brought to a top view of the ground in metres: the panorama by the ground-plane projection
(``pano.top_view``, range r = h / tan(depression), h = 2.5 m), the satellite mosaic as it is. The same
detector then runs on both:

- kind 0, ``mark``: white or yellow road markings (white top-hat of the brightness R+G, structuring element
  ``se`` m, threshold ``t``) split into connected parts; an elongated part gives its two ends (crosswalk
  stripes, stop lines, lane dashes, arrows), a compact part its centre. A part must be darker around it
  than ``surround_max`` (asphalt; rejects roof details and bright pavements).

The panorama side keeps only marking pixels on the road surface (Mask2Former classes, ``seg.GROUND``), drops
ends that touch a non-road pixel (an end cut by a car is not an end of the marking) and points beyond
``max_range``.
"""
from __future__ import annotations

import cv2
import numpy as np

import pano
import seg

DEFAULT = dict(se=1.0, t=50.0, min_area=0.10, max_area=30.0, elong=2.5, min_len=0.8, surround_max=150.0,
               max_range=16.0, tv_res=0.08, tv_radius=20.0, cut_check=True,
               close=0.0, compact=True, wmin=0.0, wmax=99.0, nms=0.0)


def brightness(img):
    img = img.astype(np.float32)
    return 0.5 * (img[..., 0] + img[..., 1])          # white and yellow are both bright in R and G


def marking_mask(img, res, valid=None, t=50.0, se=1.0):
    L = brightness(img)
    k = max(3, int(round(se / res)) | 1)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, el)
    f = img.astype(np.float32)
    sat = f.max(-1) - f.min(-1)
    yellow = (f[..., 0] > f[..., 2] + 30) & (f[..., 1] > f[..., 2] + 15)
    m = (th > t) & ((sat < 45) | yellow)
    if valid is not None:
        m &= valid
    return m, th, L


def parts(mask, L, res, p):
    """Connected parts of a marking mask -> points (col, row) and info (part id, is_end, length, width)."""
    if p.get('close', 0) > 0:
        k = max(3, int(round(p['close'] / res)) | 1)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    pts, info = [], []
    a_min, a_max = p['min_area'] / res ** 2, p['max_area'] / res ** 2
    ring_k = np.ones((2 * max(2, int(round(0.4 / res))) + 1,) * 2, np.uint8)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < a_min or a > a_max:
            continue
        x0, y0, w, h = st[i, :4]
        pad = ring_k.shape[0]
        a0, b0 = max(y0 - pad, 0), max(x0 - pad, 0)
        sub = (cc[a0:y0 + h + pad, b0:x0 + w + pad] == i)
        ring = cv2.dilate(sub.astype(np.uint8), ring_k).astype(bool) & ~sub
        Ls = L[a0:y0 + h + pad, b0:x0 + w + pad]
        if ring.any() and np.median(Ls[ring]) > p['surround_max']:
            continue
        ys, xs = np.nonzero(sub)
        P = np.c_[xs + b0, ys + a0].astype(np.float64)
        if len(P) < 3:
            continue
        c = P.mean(0)
        _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
        d = Vt[0]
        proj = (P - c) @ d
        length = (proj.max() - proj.min() + 1) * res
        width = a * res * res / max(length, 1e-6)
        if width < p.get('wmin', 0) or width > p.get('wmax', 99):
            continue
        if length >= p['min_len'] and length / max(width, 1e-6) >= p['elong']:
            for e in (proj.min(), proj.max()):
                sel = np.abs(proj - e) <= max(1.0, 0.15 / res)
                pts.append(P[sel].mean(0))
                info.append((i, 1, length, width))
        elif p.get('compact', True):
            pts.append(c)
            info.append((i, 0, length, width))
    return np.asarray(pts, np.float64).reshape(-1, 2), np.asarray(info, np.float64).reshape(-1, 4), cc


# ---- panorama side ------------------------------------------------------------------------------
def pano_top_view(img, lab, radius, res, h=pano.CAM_H, plane=None):
    """Top view of the turned panorama and of its class map; flat ground, or the road plane with unit
    normal ``plane`` (query frame) when given."""
    if plane is not None:
        tv, valid, u, v = pano.top_view_plane(img, plane, radius, res, h)
        tl = cv2.remap(lab, u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        return tv, tl, valid
    tv, valid = pano.top_view(img, radius, res, h)
    n = tv.shape[0]
    c = (np.arange(n) + 0.5) * res - radius
    X, Y = np.meshgrid(c, -c)
    u, v = pano.ground_to_pixel(np.stack([X, Y], -1), img.shape[1], img.shape[0], h)
    tl = cv2.remap(lab, u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return tv, tl, valid


def pano_marks(img, lab, p, h=pano.CAM_H, plane=None):
    """Marking landmarks of a turned panorama in the query frame (metres, x right, y forward)."""
    res, radius = p['tv_res'], p['tv_radius']
    tv, tl, valid = pano_top_view(img, lab, radius, res, h, plane)
    ground = np.isin(tl, seg.GROUND) & valid
    mask, th, L = marking_mask(tv, res, ground, p.get('t_pano', p['t']), p['se'])
    if p.get('m2f_marks', False):
        mask |= np.isin(tl, seg.MARKING) & valid
    pts, info, cc = parts(mask, L, res, dict(p, surround_max=p.get('surround_pano', p['surround_max'])))
    keep = np.ones(len(pts), bool)
    if p['cut_check'] and len(pts):
        not_ground = cv2.dilate((~ground).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        for j, (q, inf) in enumerate(zip(pts, info)):
            if inf[1] != 1:
                continue
            c, r = int(round(q[0])), int(round(q[1]))
            sl = (slice(max(r - 4, 0), r + 5), slice(max(c - 4, 0), c + 5))
            if (not_ground[sl] & (cc[sl] == int(inf[0]))).any():
                keep[j] = False
    xy = np.c_[(pts[:, 0] + 0.5) * res - radius, radius - (pts[:, 1] + 0.5) * res]
    keep &= np.hypot(xy[:, 0], xy[:, 1]) <= p['max_range']
    xy, info = xy[keep], info[keep]
    j = nms(xy, p.get('nms', 0.0))
    return xy[j], info[j]


# ---- satellite side -----------------------------------------------------------------------------
def map_marks(img, res, p, valid=None, tile=2048):
    """Marking landmarks of a satellite mosaic: pixel positions (col, row) and info."""
    H, W = img.shape[:2]
    out_p, out_i = [], []
    pad = 64
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            a0, a1 = max(r0 - pad, 0), min(r0 + tile + pad, H)
            b0, b1 = max(c0 - pad, 0), min(c0 + tile + pad, W)
            sub = img[a0:a1, b0:b1]
            ok = sub.max(-1) > 0
            if valid is not None:
                ok &= valid[a0:a1, b0:b1]
            if p.get('veg_exclude'):
                f = sub.astype(np.float32)
                veg = ((2 * f[..., 1] - f[..., 0] - f[..., 2]) > p['veg_exclude']) & (f[..., 1] > f[..., 0] + 5)
                r = max(1, int(round(0.6 / res)))
                veg = cv2.morphologyEx(veg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2 * r + 1,) * 2, np.uint8))
                ok &= ~cv2.dilate(veg, np.ones((2 * r + 1,) * 2, np.uint8)).astype(bool)
            m, _, L = marking_mask(sub, res, ok, p['t'], p['se'])
            pts, info, _ = parts(m, L, res, p)
            pts = pts + [b0, a0]
            inside = (pts[:, 0] >= c0) & (pts[:, 0] < c0 + tile) & (pts[:, 1] >= r0) & (pts[:, 1] < r0 + tile)
            out_p.append(pts[inside])
            out_i.append(info[inside])
    return np.concatenate(out_p), np.concatenate(out_i)


def nms(xy, radius, score=None):
    """Keep one point per cluster: greedy, points closer than ``radius`` to a kept point are dropped."""
    if radius <= 0 or len(xy) == 0:
        return np.arange(len(xy))
    from scipy.spatial import cKDTree
    order = np.arange(len(xy)) if score is None else np.argsort(-score)
    tree = cKDTree(xy)
    dead = np.zeros(len(xy), bool)
    keep = []
    for i in order:
        if dead[i]:
            continue
        keep.append(i)
        dead[tree.query_ball_point(xy[i], radius)] = True
    return np.sort(np.asarray(keep, int))


# ---- trees: crown centre (satellite) against trunk foot (panorama) ----------------------------------
TREE = dict(exg=20.0, open=0.6, min_r=0.8, sep=2.5, near_road=6.0, max_range=20.0, max_width=1.2,
            min_dep_deg=2.0, min_height=1.5)
GROUNDLIKE = (2, 7, 8, 9, 10, 11, 13, 14, 15, 23, 24, 29, 36, 41)


def map_trees(img, res, p, valid=None):
    """Crown centres: excess green 2G - R - B above ``exg``, opened, peaks of the distance transform with a
    radius of at least ``min_r`` m, at least ``sep`` m apart. Returns pixel positions (col, row) and radius."""
    from scipy.ndimage import maximum_filter
    f = img.astype(np.float32)
    exg = 2 * f[..., 1] - f[..., 0] - f[..., 2]
    m = (exg > p['exg']).astype(np.uint8)
    k = max(3, int(round(p['open'] / res)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5) * res
    w = max(3, int(round(p['sep'] / res)) | 1)
    peak = (dt == maximum_filter(dt, size=w)) & (dt >= p['min_r'])
    if valid is not None:
        peak &= valid
    rows, cols = np.nonzero(peak)
    pts = np.c_[cols, rows].astype(np.float64)
    rad = dt[rows, cols]
    j = nms(pts * res, p['sep'], rad)
    return pts[j], rad[j]


def pano_trees(lab, p, h=pano.CAM_H):
    """Trunk feet in a turned panorama: columns where vegetation stands directly on a ground-like class
    below the horizon; runs of such columns narrower than ``max_width`` m at their range give one point.
    Returns query-frame points (metres) and the panorama pixels (u, v)."""
    H, W = lab.shape
    veg = lab == 30
    gl = np.isin(lab, GROUNDLIKE)
    v0 = int(H / 2 + p['min_dep_deg'] / 180 * H)
    contact = np.zeros(W, int) - 1
    # vegetation pixel with ground-like pixels in the two rows below it
    c = veg[v0 - 1:H - 3] & gl[v0:H - 2] & gl[v0 + 1:H - 1]
    has = c.any(0)
    last = c.shape[0] - 1 - np.argmax(c[::-1], axis=0)         # lowest contact row index within c
    contact[has] = (last + v0 - 1)[has]
    # vegetation must extend at least min_height above the contact
    xs, us = [], []
    cols = np.nonzero(contact >= 0)[0]
    if len(cols) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    runs = np.split(cols, np.nonzero(np.diff(cols) > 3)[0] + 1)
    for run in runs:
        vs = contact[run]
        v = float(np.median(vs))
        dep = -pano.elevation(v, H)
        if dep <= 0:
            continue
        r = h / np.tan(dep)
        if r > p['max_range']:
            continue
        width = len(run) / W * 2 * np.pi * r
        if width > p['max_width']:
            continue
        u = float(np.median(run))
        # height check: vegetation above the contact over min_height (angle at range r)
        top = v - np.degrees(np.arctan2(p['min_height'], r)) / 180 * H
        col = veg[int(max(top, 0)):int(v), int(u)]
        if col.mean() < 0.5:
            continue
        az = pano.azimuth(u, W)
        xs.append((r * np.sin(az), r * np.cos(az)))
        us.append((u, v))
    return np.asarray(xs).reshape(-1, 2), np.asarray(us).reshape(-1, 2)


# ---- crosswalks: corners of groups of parallel stripes ---------------------------------------------
XWALK = dict(t=50.0, t_pano=40.0, se=1.2, close=0.0, w_min=0.2, w_max=1.0, l_min=1.2, l_max=5.5,
             ang=12.0, gap=2.4, lat=0.8, k_min=4, all_ends=False, max_range=18.0, tv_res=0.08, tv_radius=22.0,
             surround_max=150.0, m2f=True, ends_kind=True)


def stripes(mask, L, res, p):
    """Stripe-like parts of a marking mask: centre (col, row), unit axis, length (m), width (m), ends (2, 2) px."""
    if p.get('close', 0) > 0:
        k = max(3, int(round(p['close'] / res)) | 1)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    out = []
    ring_k = np.ones((2 * max(2, int(round(0.4 / res))) + 1,) * 2, np.uint8)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a * res * res < p['w_min'] * p['l_min'] * 0.6 or a * res * res > p['w_max'] * p['l_max'] * 1.3:
            continue
        x0, y0, w, h = st[i, :4]
        pad = ring_k.shape[0]
        a0, b0 = max(y0 - pad, 0), max(x0 - pad, 0)
        sub = cc[a0:y0 + h + pad, b0:x0 + w + pad] == i
        if L is not None:
            ring = cv2.dilate(sub.astype(np.uint8), ring_k).astype(bool) & ~sub
            if ring.any() and np.median(L[a0:y0 + h + pad, b0:x0 + w + pad][ring]) > p['surround_max']:
                continue
        ys, xs = np.nonzero(sub)
        P = np.c_[xs + b0, ys + a0].astype(np.float64)
        c = P.mean(0)
        _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
        d = Vt[0]
        proj = (P - c) @ d
        length = (proj.max() - proj.min() + 1) * res
        width = a * res * res / max(length, 1e-6)
        if not (p['w_min'] <= width <= p['w_max'] and p['l_min'] <= length <= p['l_max']):
            continue
        # rectangularity: the part fills its oriented box
        perp = (P - c) @ np.array([-d[1], d[0]])
        box = length / res * (perp.max() - perp.min() + 1)
        if a / max(box, 1) < 0.55:
            continue
        ends = np.array([c + proj.min() * d, c + proj.max() * d])
        out.append((c, d, length, width, ends, i))
    return out, cc


def group_crosswalks(S, p):
    """Group stripes (metres) into crosswalks: parallel (``ang`` deg), neighbours closer than ``gap`` m,
    offset mostly across the stripe axis (along-axis offset < ``lat`` m). Returns lists of stripe indices
    ordered across the crosswalk."""
    n = len(S)
    if n == 0:
        return []
    C = np.array([s[0] for s in S])
    Dv = np.array([s[1] for s in S])
    adj = [[] for _ in range(n)]
    cos_t = np.cos(np.radians(p['ang']))
    for i in range(n):
        for j in range(i + 1, n):
            dc = C[j] - C[i]
            dist = np.hypot(*dc)
            if dist > p['gap'] or dist < 0.4:
                continue
            if abs(Dv[i] @ Dv[j]) < cos_t:
                continue
            if abs(dc @ Dv[i]) > p['lat']:
                continue
            adj[i].append(j)
            adj[j].append(i)
    seen = np.zeros(n, bool)
    groups = []
    for i in range(n):
        if seen[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            k = stack.pop()
            comp.append(k)
            for j in adj[k]:
                if not seen[j]:
                    seen[j] = True
                    stack.append(j)
        if len(comp) >= p['k_min']:
            d = Dv[comp[0]]
            across = np.array([-d[1], d[0]])
            order = np.argsort(C[comp] @ across)
            groups.append([comp[k] for k in order])
    return groups


def crosswalk_points(S, groups, p):
    """Landmarks of crosswalks: the two ends of the first and of the last stripe (or of all stripes, or the
    4 corners of the box around all stripes with ``box``). Returns points (metres) and per point the group id."""
    pts, gid = [], []
    if p.get('box'):
        for g, comp in enumerate(groups):
            d = np.mean([S[k][1] * np.sign(S[k][1] @ S[comp[0]][1]) for k in comp], 0)
            d = d / np.hypot(*d)
            n = np.array([-d[1], d[0]])
            E = np.concatenate([S[k][4] for k in comp])
            C = np.array([S[k][0] for k in comp])
            w = np.median([S[k][3] for k in comp]) / 2
            a0, a1 = (E @ d).min(), (E @ d).max()
            b0, b1 = (C @ n).min() - w, (C @ n).max() + w
            for a, b in ((a0, b0), (a0, b1), (a1, b0), (a1, b1)):
                pts.append(a * d + b * n)
                gid.append(g)
        return np.asarray(pts, np.float64).reshape(-1, 2), np.asarray(gid, int)
    for g, comp in enumerate(groups):
        sel = comp if p.get('all_ends') else [comp[0], comp[-1]]
        ref = S[comp[0]][1]
        for k in sel:
            e = S[k][4]
            if (e[1] - e[0]) @ ref < 0:
                e = e[::-1]
            pts.extend(e)
            gid.extend([g, g])
    return np.asarray(pts, np.float64).reshape(-1, 2), np.asarray(gid, int)


def to_metric_stripes(S, f):
    """Apply a pixel -> metre map f (N, 2) -> (N, 2) to stripe centres, axes and ends."""
    out = []
    for c, d, length, width, ends, i in S:
        c2 = f(c[None])[0]
        e2 = f(ends)
        d2 = e2[1] - e2[0]
        d2 = d2 / max(np.hypot(*d2), 1e-9)
        out.append((c2, d2, length, width, e2, i))
    return out


def pano_crosswalks(img, lab, p, h=pano.CAM_H):
    res, radius = p['tv_res'], p['tv_radius']
    tv, tl, valid = pano_top_view(img, lab, radius, res, h)
    ground = (np.isin(tl, seg.GROUND) | (tl == 23)) & valid
    mask, th, L = marking_mask(tv, res, ground, p['t_pano'], p['se'])
    S, cc = stripes(mask, L, res, p)
    f = lambda q: np.c_[(q[:, 0] + 0.5) * res - radius, radius - (q[:, 1] + 0.5) * res]
    S = to_metric_stripes(S, f)
    S = [s for s in S if np.hypot(*s[0]) <= p['max_range']]
    groups = group_crosswalks(S, p)
    return crosswalk_points(S, groups, p), S, groups


def map_crosswalks(img, res, p, to_xy, valid=None, tile=2048):
    H, W = img.shape[:2]
    allS = []
    pad = 96
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            a0, a1 = max(r0 - pad, 0), min(r0 + tile + pad, H)
            b0, b1 = max(c0 - pad, 0), min(c0 + tile + pad, W)
            sub = img[a0:a1, b0:b1]
            ok = sub.max(-1) > 0
            if valid is not None:
                ok &= valid[a0:a1, b0:b1]
            m, _, L = marking_mask(sub, res, ok, p['t'], p['se'])
            S, _ = stripes(m, L, res, p)
            for c, d, length, width, ends, i in S:
                cg = c + [b0, a0]
                if c0 <= cg[0] < c0 + tile and r0 <= cg[1] < r0 + tile:
                    allS.append((cg, d, length, width, ends + [b0, a0], i))
    S = to_metric_stripes(allS, lambda q: to_xy(q[:, 0], q[:, 1]))
    groups = group_crosswalks(S, p)
    return crosswalk_points(S, groups, p), S, groups


# ---- marking blobs: markings closed into objects (crosswalk = one rectangle, double line = one line) ----
BLOB = dict(t=50.0, t_pano=40.0, se=1.2, close=1.2, min_area=0.15, wide=1.5, wide_len=2.0, elong=2.5, min_len=0.8,
            max_len=40.0, nms=1.0, max_range=18.0, tv_res=0.08, tv_radius=22.0, cut=0.4, m2f=True)


def blob_points(mask, res, p, cut_mask=None):
    """Points of marking blobs (pixel coordinates): 4 corners of the minimum-area rectangle of a wide blob
    (crosswalk, stop-bar group), the 2 ends of an elongated one, nothing for compact blobs. Points closer
    than ``cut`` m to ``cut_mask`` (occluders, view border) are dropped."""
    m = mask.astype(np.uint8)
    if p['close'] > 0:
        k = max(3, int(round(p['close'] / res)) | 1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    pts, typ = [], []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] * res * res
        if a < p['min_area']:
            continue
        x0, y0, w, h = st[i, :4]
        ys, xs = np.nonzero(cc[y0:y0 + h, x0:x0 + w] == i)
        P = np.c_[xs + x0, ys + y0].astype(np.float32)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(P)
        L, W = max(rw, rh) * res, min(rw, rh) * res
        if L > p['max_len']:
            continue
        box = cv2.boxPoints(((cx, cy), (rw, rh), ang))
        if W >= p['wide'] and L >= p['wide_len']:
            pts.extend(box)
            typ.extend([2] * 4)
        elif L >= p['min_len'] and L / max(W, 1e-6) >= p['elong']:
            # midpoints of the two short sides
            e = [(box[0] + box[1]) / 2, (box[1] + box[2]) / 2, (box[2] + box[3]) / 2, (box[3] + box[0]) / 2]
            d01 = np.hypot(*(box[0] - box[1]))
            d12 = np.hypot(*(box[1] - box[2]))
            ends = [e[0], e[2]] if d01 < d12 else [e[1], e[3]]
            pts.extend(ends)
            typ.extend([1, 1])
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    typ = np.asarray(typ, int)
    if cut_mask is not None and len(pts):
        r = max(1, int(round(p['cut'] / res)))
        near = cv2.dilate(cut_mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
        c = np.clip(np.round(pts).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        keep = ~near[c[:, 1], c[:, 0]]
        pts, typ = pts[keep], typ[keep]
    return pts, typ


def pano_blobs(img, lab, p, h=pano.CAM_H):
    res, radius = p['tv_res'], p['tv_radius']
    tv, tl, valid = pano_top_view(img, lab, radius, res, h)
    ground = (np.isin(tl, seg.GROUND) | (tl == 23)) & valid
    mask, th, L = marking_mask(tv, res, ground, p['t_pano'], p['se'])
    if p.get('m2f'):
        mask |= np.isin(tl, seg.MARKING) & valid
    n = tv.shape[0]
    c = (np.arange(n) + 0.5) * res - radius
    X, Y = np.meshgrid(c, -c)
    border = np.hypot(X, Y) > radius - 0.5
    pts, typ = blob_points(mask, res, p, cut_mask=(~ground) | border)
    xy = np.c_[(pts[:, 0] + 0.5) * res - radius, radius - (pts[:, 1] + 0.5) * res]
    keep = np.hypot(xy[:, 0], xy[:, 1]) <= p['max_range']
    xy, typ = xy[keep], typ[keep]
    j = nms(xy, p['nms'])
    return xy[j], typ[j]


def map_blobs(img, res, p, valid=None, tile=2048):
    H, W = img.shape[:2]
    out_p, out_t = [], []
    pad = 160
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            a0, a1 = max(r0 - pad, 0), min(r0 + tile + pad, H)
            b0, b1 = max(c0 - pad, 0), min(c0 + tile + pad, W)
            sub = img[a0:a1, b0:b1]
            ok = sub.max(-1) > 0
            if valid is not None:
                ok &= valid[a0:a1, b0:b1]
            m, _, _ = marking_mask(sub, res, ok, p['t'], p['se'])
            pts, typ = blob_points(m, res, p)
            pts = pts + [b0, a0]
            inside = (pts[:, 0] >= c0) & (pts[:, 0] < c0 + tile) & (pts[:, 1] >= r0) & (pts[:, 1] < r0 + tile)
            out_p.append(pts[inside])
            out_t.append(typ[inside])
    return np.concatenate(out_p), np.concatenate(out_t)


# ---- generic corners: SuperPoint on both top views at the satellite resolution ----------------------
SP = dict(res=None, radius=18.0, max_range=16.0, nms=1.0, thr=0.015, max_kp=4096, near_road=3.0,
          classes=(2, 7, 8, 9, 10, 11, 13, 14, 15, 23, 24, 36, 41, 29), cut=0.3)
_SP_MODEL = {}


def superpoint(gray, max_kp, thr):
    import torch
    from lightglue import SuperPoint
    key = (max_kp, thr)
    if key not in _SP_MODEL:
        _SP_MODEL[key] = SuperPoint(max_num_keypoints=max_kp, detection_threshold=thr).eval().cuda()
    x = torch.from_numpy(gray).float().cuda()[None, None] / 255
    with torch.no_grad():
        f = _SP_MODEL[key].extract(x)
    return f['keypoints'][0].cpu().numpy(), f['keypoint_scores'][0].cpu().numpy()


def pano_sp(img, lab, p, res, h=pano.CAM_H):
    radius = p['radius']
    tv, tl, valid = pano_top_view(img, lab, radius, res, h)
    ok = np.isin(tl, p['classes']) & valid
    gray = cv2.cvtColor(tv, cv2.COLOR_RGB2GRAY)
    kp, sc = superpoint(gray, p['max_kp'], p['thr'])
    r = max(1, int(round(p['cut'] / res)))
    okc = cv2.erode(ok.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    c = np.clip(np.round(kp).astype(int), 0, tv.shape[0] - 1)
    keep = okc[c[:, 1], c[:, 0]]
    kp, sc = kp[keep], sc[keep]
    xy = np.c_[(kp[:, 0] + 0.5) * res - radius, radius - (kp[:, 1] + 0.5) * res]
    keep = np.hypot(xy[:, 0], xy[:, 1]) <= p['max_range']
    xy, sc = xy[keep], sc[keep]
    j = nms(xy, p['nms'], sc)
    return xy[j], sc[j]


def map_sp(img, res, p, valid=None, tile=1024):
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    pts, scs = [], []
    pad = 32
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            a0, a1 = max(r0 - pad, 0), min(r0 + tile + pad, H)
            b0, b1 = max(c0 - pad, 0), min(c0 + tile + pad, W)
            kp, sc = superpoint(np.ascontiguousarray(gray[a0:a1, b0:b1]), p['max_kp'], p['thr'])
            kp = kp + [b0, a0]
            inside = (kp[:, 0] >= c0) & (kp[:, 0] < c0 + tile) & (kp[:, 1] >= r0) & (kp[:, 1] < r0 + tile)
            kp, sc = kp[inside], sc[inside]
            if valid is not None:
                c = np.clip(np.round(kp).astype(int), 0, [W - 1, H - 1])
                k = valid[c[:, 1], c[:, 0]]
                kp, sc = kp[k], sc[k]
            pts.append(kp)
            scs.append(sc)
    return np.concatenate(pts), np.concatenate(scs)


# ---- markings with kinds that mean the same in both views ------------------------------------------
KIND_LINE_END, KIND_STRIPE_END, KIND_SYMBOL = 0, 2, 5
MK = dict(t=50.0, se=1.0, close=0.4, min_area=0.10, max_area=30.0, elong=2.5, min_len=0.8, wmax=0.8,
          surround_max=150.0, surround_pano=255.0, max_range=16.0, tv_res=0.08, tv_radius=20.0, cut_check=True,
          sym_area=0.3, sym_max_area=6.0, stripe=dict(ang=12.0, gap=2.4, lat=0.8, k_min=3), nms=0.7)


def kinded_parts(mask, L, res, p, to_m):
    """With ``stripe_open`` (m): stripes are found in a second pass on the mask opened by that disk (thin
    links between the stripes of a crosswalk break), and line ends near those stripes are dropped."""
    if not p.get('stripe_open'):
        return _kinded_parts(mask, L, res, p, to_m)
    k = max(3, int(round(p['stripe_open'] / res)) | 1)
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    pa, ka, ia, cca = _kinded_parts(opened, L, res, dict(p, close=0.0, sym_area=1e9), to_m)
    stripe_ids = np.unique(ia[ka == KIND_STRIPE_END])
    sm = np.isin(cca, stripe_ids) & (cca > 0)
    near = cv2.dilate(sm.astype(np.uint8), np.ones((2 * int(round(0.5 / res)) + 1,) * 2, np.uint8)).astype(bool)
    pb, kb, ib, ccb = _kinded_parts(mask, L, res, p, to_m)
    keep_b = (kb != KIND_STRIPE_END)
    if len(pb):
        c = np.clip(np.round(pb).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        keep_b &= ~near[c[:, 1], c[:, 0]]
    sa = ka == KIND_STRIPE_END
    pts = np.concatenate([pa[sa], pb[keep_b]])
    kinds = np.concatenate([ka[sa], kb[keep_b]])
    # part ids: stripes keep their ids in the opened labelling, offset to stay distinct
    off = int(ccb.max()) + 1
    ids = np.concatenate([ia[sa] + off, ib[keep_b]])
    cc = np.where(cca > 0, cca + off, 0)
    cc = np.where(ccb > 0, ccb, cc)
    return pts, kinds, ids, cc


def _kinded_parts(mask, L, res, p, to_m):
    """Marking parts with a kind: ends of stripes (part of a group of >= k_min parallel parts: crosswalks),
    ends of other elongated parts (lane lines, dashes, stop lines), centres of compact parts of at least
    ``sym_area`` m^2 (arrows, text, symbols). ``to_m`` maps pixel (N, 2) to metres. Returns points in pixels,
    kinds, part ids."""
    if p.get('close', 0) > 0:
        k = max(3, int(round(p['close'] / res)) | 1)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    ring_k = np.ones((2 * max(2, int(round(0.4 / res))) + 1,) * 2, np.uint8)
    el, comp = [], []          # elongated: (centre, axis, length, width, ends, id); compact: (centre, id)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a * res * res < p['min_area'] or a * res * res > p['max_area']:
            continue
        x0, y0, w, h = st[i, :4]
        pad = ring_k.shape[0]
        a0, b0 = max(y0 - pad, 0), max(x0 - pad, 0)
        sub = cc[a0:y0 + h + pad, b0:x0 + w + pad] == i
        if p['surround_max'] < 255:
            ring = cv2.dilate(sub.astype(np.uint8), ring_k).astype(bool) & ~sub
            if ring.any() and np.median(L[a0:y0 + h + pad, b0:x0 + w + pad][ring]) > p['surround_max']:
                continue
        ys, xs = np.nonzero(sub)
        P = np.c_[xs + b0, ys + a0].astype(np.float64)
        if len(P) < 3:
            continue
        c = P.mean(0)
        _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
        d = Vt[0]
        proj = (P - c) @ d
        length = (proj.max() - proj.min() + 1) * res
        width = a * res * res / max(length, 1e-6)
        if length >= p['min_len'] and length / max(width, 1e-6) >= p['elong'] and width <= p['wmax']:
            ends = []
            for e in (proj.min(), proj.max()):
                sel = np.abs(proj - e) <= max(1.0, 0.15 / res)
                ends.append(P[sel].mean(0))
            el.append((c, d, length, width, np.array(ends), i))
        elif p['sym_area'] <= a * res * res <= p['sym_max_area']:
            comp.append((c, i))
    # stripes: groups of parallel elongated parts, in metres
    Sm = to_metric_stripes(el, to_m) if el else []
    groups = group_crosswalks(Sm, p['stripe']) if Sm else []
    in_group = np.zeros(len(el), bool)
    for g in groups:
        in_group[g] = True
    pts, kinds, pid = [], [], []
    for j, (c, d, length, width, ends, i) in enumerate(el):
        for e in ends:
            pts.append(e)
            kinds.append(KIND_STRIPE_END if in_group[j] else KIND_LINE_END)
            pid.append(i)
    for c, i in comp:
        pts.append(c)
        kinds.append(KIND_SYMBOL)
        pid.append(i)
    return (np.asarray(pts, np.float64).reshape(-1, 2), np.asarray(kinds, int), np.asarray(pid, int), cc)


OCCLUDER = (3, 6, 17, 19, 20, 21, 22, 27, 30, 44, 45, 47, 48, 52, 54, 55, 56, 57, 59, 60, 61, 62, 63, 64, 255)


def pano_kinded(img, lab, p, h=pano.CAM_H, plane=None):
    res, radius = p['tv_res'], p['tv_radius']
    tv, tl, valid = pano_top_view(img, lab, radius, res, h, plane)
    if p.get('mask') == 'not_occluder':
        ground = ~np.isin(tl, OCCLUDER) & valid
    else:
        ground = np.isin(tl, seg.GROUND) & valid
    mask, th, L = marking_mask(tv, res, ground, p['t'], p['se'])
    to_m = lambda q: np.c_[(q[:, 0] + 0.5) * res - radius, radius - (q[:, 1] + 0.5) * res]
    pts, kinds, pid, cc = kinded_parts(mask, L, res, dict(p, surround_max=p['surround_pano']), to_m)
    keep = np.ones(len(pts), bool)
    if p['cut_check'] and len(pts):
        not_ground = cv2.dilate((~ground).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        for j in range(len(pts)):
            c, r = int(round(pts[j, 0])), int(round(pts[j, 1]))
            sl = (slice(max(r - 4, 0), r + 5), slice(max(c - 4, 0), c + 5))
            if (not_ground[sl] & (cc[sl] == pid[j])).any():
                keep[j] = False
    xy = to_m(pts) if len(pts) else np.zeros((0, 2))
    keep &= np.hypot(xy[:, 0], xy[:, 1]) <= p['max_range']
    xy, kinds = xy[keep], kinds[keep]
    j = nms_kinds(xy, kinds, p['nms'])
    return xy[j], kinds[j]


def map_kinded(img, res, p, to_xy, valid=None, tile=2048):
    H, W = img.shape[:2]
    out_p, out_k = [], []
    pad = 96
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            a0, a1 = max(r0 - pad, 0), min(r0 + tile + pad, H)
            b0, b1 = max(c0 - pad, 0), min(c0 + tile + pad, W)
            sub = img[a0:a1, b0:b1]
            ok = sub.max(-1) > 0
            if valid is not None:
                ok &= valid[a0:a1, b0:b1]
            m, _, L = marking_mask(sub, res, ok, p['t'], p['se'])
            to_m = lambda q, b0=b0, a0=a0: to_xy(q[:, 0] + b0, q[:, 1] + a0)
            pts, kinds, _, _ = kinded_parts(m, L, res, p, to_m)
            pts = pts + [b0, a0]
            inside = (pts[:, 0] >= c0) & (pts[:, 0] < c0 + tile) & (pts[:, 1] >= r0) & (pts[:, 1] < r0 + tile)
            out_p.append(pts[inside])
            out_k.append(kinds[inside])
    px = np.concatenate(out_p)
    kinds = np.concatenate(out_k)
    xy = to_xy(px[:, 0], px[:, 1])
    j = nms_kinds(xy, kinds, p['nms'])
    return xy[j], kinds[j]


def nms_kinds(xy, kinds, radius):
    keep = []
    for k in np.unique(kinds):
        idx = np.nonzero(kinds == k)[0]
        keep.append(idx[nms(xy[idx], radius)])
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)


# ---- kerb corners: intersection of two kerb lines (the virtual sharp corner of a kerb return) ----------
KERB = dict(tv_res=0.08, tv_radius=20.0, max_range=16.0, min_len=3.0, inlier=0.15, lines=5, min_angle=55.0,
            reach=4.0, near=2)
ROAD_CLASSES = (7, 8, 10, 13, 14, 23, 24, 36, 41)
WALK_CLASSES = (2, 9, 11, 15)
KIND_KERB = 6


def fit_lines(P, p, rng):
    """Sequential RANSAC lines on points P (N, 2) metres: (point, unit direction, t_min, t_max, inliers)."""
    out = []
    P = P.copy()
    for _ in range(p['lines']):
        if len(P) < 20:
            break
        best, bl = 0, None
        for _ in range(150):
            i, j = rng.choice(len(P), 2, replace=False)
            d = P[j] - P[i]
            L = np.hypot(*d)
            if L < 1.0:
                continue
            d = d / L
            nrm = np.array([-d[1], d[0]])
            inl = np.abs((P - P[i]) @ nrm) < p['inlier']
            k = int(inl.sum())
            if k > best:
                best, bl = k, (P[i], d, inl)
        if bl is None:
            break
        p0, d, inl = bl
        Q = P[inl]
        c = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
        d = Vt[0]
        t = (Q - c) @ d
        # keep the longest dense run of inliers (gaps < 1 m)
        ts = np.sort(t)
        cuts = np.nonzero(np.diff(ts) > 1.0)[0]
        segs = np.split(ts, cuts + 1)
        seg = max(segs, key=lambda s: s[-1] - s[0])
        if seg[-1] - seg[0] >= p['min_len']:
            out.append((c, d, seg[0], seg[-1], len(seg)))
        P = P[~inl]
    return out


def corners_from_lines(lines, p):
    pts = []
    for a in range(len(lines)):
        for b in range(a + 1, len(lines)):
            c1, d1, s1, e1, _ = lines[a]
            c2, d2, s2, e2, _ = lines[b]
            ang = np.degrees(np.arccos(min(1.0, abs(d1 @ d2))))
            if ang < p['min_angle']:
                continue
            A = np.array([d1, -d2]).T
            try:
                t1, t2 = np.linalg.solve(A, c2 - c1)
            except np.linalg.LinAlgError:
                continue
            # the corner must lie near the visible part of both kerb lines
            if not (s1 - p['reach'] <= t1 <= e1 + p['reach'] and s2 - p['reach'] <= t2 <= e2 + p['reach']):
                continue
            pts.append(c1 + t1 * d1)
    return np.asarray(pts).reshape(-1, 2)


def pano_kerbs(img, lab, p, h=pano.CAM_H, plane=None, seed=0):
    res, radius = p['tv_res'], p['tv_radius']
    _, tl, valid = pano_top_view(img, lab, radius, res, h, plane)
    road = np.isin(tl, ROAD_CLASSES) & valid
    walk = np.isin(tl, WALK_CLASSES) & valid
    k = np.ones((2 * p['near'] + 1,) * 2, np.uint8)
    edge = road & cv2.dilate(walk.astype(np.uint8), k).astype(bool)
    rows, cols = np.nonzero(edge)
    if len(rows) < 20:
        return np.zeros((0, 2)), []
    P = np.c_[(cols + 0.5) * res - radius, radius - (rows + 0.5) * res]
    P = P[np.hypot(P[:, 0], P[:, 1]) <= p['max_range'] + 2]
    rng = np.random.default_rng(seed)
    if len(P) > 4000:
        P = P[rng.choice(len(P), 4000, replace=False)]
    lines = fit_lines(P, p, rng)
    c = corners_from_lines(lines, p)
    c = c[np.hypot(c[:, 0], c[:, 1]) <= p['max_range']] if len(c) else c
    return c, lines


# ---- manholes and drain covers: centre of a small round blob ------------------------------------------
KIND_COVER = 7
COVER = dict(tv_res=0.08, tv_radius=20.0, max_range=14.0, a_min=0.15, a_max=1.5, sigma=0.3, thr=6.0, nms=1.5)


def pano_covers(img, lab, p, h=pano.CAM_H, plane=None):
    """Centres of Mask2Former manhole / catch-basin segments in the top view."""
    res, radius = p['tv_res'], p['tv_radius']
    _, tl, valid = pano_top_view(img, lab, radius, res, h, plane)
    m = np.isin(tl, (36, 41)) & valid
    n, cc, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    pts = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] * res * res
        if p['a_min'] <= a <= p['a_max']:
            pts.append(cen[i])
    pts = np.asarray(pts).reshape(-1, 2)
    xy = np.c_[(pts[:, 0] + 0.5) * res - radius, radius - (pts[:, 1] + 0.5) * res]
    return xy[np.hypot(xy[:, 0], xy[:, 1]) <= p['max_range']]


def map_covers(img, res, p, valid=None, tile=2048):
    """Round blobs of about manhole size (difference of Gaussians at ``sigma`` m, dark or bright) on the road."""
    from scipy.ndimage import maximum_filter
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = p['sigma'] / res
    dog = cv2.GaussianBlur(g, (0, 0), s) - cv2.GaussianBlur(g, (0, 0), 2.5 * s)
    a = -dog if p.get('dark_only') else np.abs(dog)
    w = max(3, int(round(1.0 / res)) | 1)
    peak = (a == maximum_filter(a, size=w)) & (a > p['thr']) & (img.max(-1) > 0)
    if valid is not None:
        peak &= valid
    r, c = np.nonzero(peak)
    return np.c_[c, r].astype(np.float64), a[r, c]
