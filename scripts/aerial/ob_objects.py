"""Night 2026-11-24 (agent "objects"): object landmarks from the segmentations of ob_seg.py, the same rule on a drone
image and on the flight-area satellite mosaic (both 0.25 m per pixel). Standalone; runs in data/work/envs/objects
(scikit-image for the skeleton). Types:

- ``rj`` road junctions: road mask (``--road``: probability channel above ``--thr``, or the arg-max class), closed
  (1 m), components below 30 m2 and holes below 20 m2 removed, skeleton, spurs below ``--spur`` m pruned; a junction
  is a cluster (2 m) of skeleton pixels with 3 or more skeleton neighbours whose annulus (``--r1`` to ``--r2`` m)
  holds 3 or more skeleton arms. Attributes: the arm directions (modulo 360 deg, the direction from the junction to
  the arm's pixels in the annulus) and the number of arms.
- ``rc`` road centre-line points: the pruned skeleton, one point every ``--spacing`` m (greedy, by road probability),
  direction = main axis of the skeleton pixels within 3 m (modulo 180 deg).
- ``blob`` isolated patches of one class (``--blob-class``, arg-max map; opened by 0.5 m): connected components of
  ``--amin`` to ``--amax`` m2 that do not touch the border of the valid area; the centroid, size = sqrt(area).
- ``lj`` land-cover junctions: arg-max class map, regions below ``--min-region`` m2 merged into their nearest
  neighbour; a junction is a cluster (2 m) of 2 x 2 pixel blocks with 3 or more classes. Attributes: the classes
  present within 2 m (bit mask), the boundary directions (modulo 360 deg) of each class pair in the annulus.

Output in the det_run.py format (q in metres at the assumed 80 m for the drone; x ENU of the tiles for the map, the
georeference shift is applied when the map is read): cache/det/drone/<name>/<frame>.npz,
cache/det/sat_z19/<name>/000000.npz (the whole mosaic), plus fields ``arms`` (N, 4) radians modulo 2 pi (NaN padded),
``narms`` (N,), ``cls`` (N,) bit mask; and cache/det/ob_timing.json.

    scripts/tools/mem_run.sh 8 data/work/envs/objects/.venv/bin/python -I scripts/aerial/ob_objects.py \
        --seg seg_roads_030 --type rj --road p0 --name ob_rj_roads
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial'
IMG = f'{OUT}/cache/img025'
OBJ = f'{OUT}/cache/obj'
DET = f'{OUT}/cache/det'
G = 0.25
NB = np.ones((3, 3), np.float32)
NB[1, 1] = 0


def disk(r_px):
    r = max(1, int(round(r_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def inner_valid(valid, border_m=3.0):
    return cv2.erode(valid.astype(np.uint8), disk(border_m / G)) > 0


def clean_mask(m, valid, close_m=1.0, min_area_m2=30.0, hole_m2=20.0):
    m = cv2.morphologyEx((m & valid).astype(np.uint8), cv2.MORPH_CLOSE, disk(close_m / G)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < min_area_m2 / G / G)
    m[np.isin(lab, small[small > 0])] = False
    n, lab, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    holes = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < hole_m2 / G / G)
    m[np.isin(lab, holes[holes > 0])] = True
    return m & valid


def nbcount(sk):
    return cv2.filter2D(sk.astype(np.float32), -1, NB, borderType=cv2.BORDER_CONSTANT).astype(np.int32) * sk


OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def prune(sk, spur_m, rounds=3):
    """Remove end branches shorter than spur_m (traced from each end point to the first branch pixel)."""
    sk = sk.copy()
    L = spur_m / G
    H, W = sk.shape
    for _ in range(rounds):
        nb = nbcount(sk)
        ends = np.argwhere(nb == 1)
        removed = 0
        for y, x in ends:
            path = [(y, x)]
            py, px = -1, -1
            cy, cx = y, x
            ok = False
            while len(path) <= L:
                nxt = [(cy + dy, cx + dx) for dy, dx in OFFS
                       if 0 <= cy + dy < H and 0 <= cx + dx < W and sk[cy + dy, cx + dx] and (cy + dy, cx + dx) != (py, px)
                       and (cy + dy, cx + dx) not in path]
                if len(nxt) != 1:
                    ok = len(nxt) >= 2          # reached a branch: a spur; 0 = isolated piece (kept if long)
                    break
                py, px = cy, cx
                cy, cx = nxt[0]
                if nb[cy, cx] >= 3:
                    ok = True
                    break
                path.append((cy, cx))
            if ok and len(path) < L:
                for p in path:
                    sk[p] = False
                removed += 1
        if not removed:
            break
    return skeletonize(sk)


def clusters(mask, merge_m=2.0):
    """Centres (x, y) of clusters of the True pixels of mask (pixels within merge_m joined)."""
    if not mask.any():
        return np.zeros((0, 2))
    d = cv2.dilate(mask.astype(np.uint8), disk(merge_m / G / 2))
    n, lab = cv2.connectedComponents(d, connectivity=8)
    ys, xs = np.nonzero(mask)
    li = lab[ys, xs]
    cnt = np.bincount(li, minlength=n)
    cx = np.bincount(li, xs, minlength=n)
    cy = np.bincount(li, ys, minlength=n)
    ok = cnt > 0
    ok[0] = False
    return np.c_[cx[ok] / cnt[ok], cy[ok] / cnt[ok]]


def up_angle(dx, dy):
    """Angle in the 'up' frame (x right, y up) of an image vector (dx right, dy down)."""
    return np.arctan2(-dy, dx)


def arms_at(sk, c, r1_m, r2_m, min_len_m=1.5):
    """Arm directions (modulo 2 pi, 'up' frame) of the skeleton around centre c: connected pieces of the skeleton in
    the annulus that start at the inner circle."""
    r1, r2 = r1_m / G, r2_m / G
    x0, y0 = int(round(c[0])), int(round(c[1]))
    R = int(np.ceil(r2)) + 1
    H, W = sk.shape
    ya, yb, xa, xb = max(y0 - R, 0), min(y0 + R + 1, H), max(x0 - R, 0), min(x0 + R + 1, W)
    win = sk[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    d = np.hypot(xx - c[0], yy - c[1])
    ann = win & (d >= r1) & (d <= r2)
    n, lab = cv2.connectedComponents(ann.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        m = lab == k
        dk = d[m]
        if dk.min() > r1 + 1.5 or (dk.max() - dk.min()) < min_len_m / G:
            continue
        a = up_angle(xx[m] - c[0], yy[m] - c[1])
        out.append(np.mod(np.arctan2(np.sin(a).mean(), np.cos(a).mean()), 2 * np.pi))
    return np.sort(np.array(out))


def road_junctions(mask, valid, prob, spur_m, r1_m, r2_m):
    sk = skeletonize(mask)
    sk = prune(sk, spur_m)
    nb = nbcount(sk)
    cand = (nb >= 3) & sk
    cs = clusters(cand, 2.0)
    inner = inner_valid(valid)
    pts, arms, narms, score = [], [], [], []
    for c in cs:
        if not inner[int(round(c[1])), int(round(c[0]))]:
            continue
        a = arms_at(sk, c, r1_m, r2_m)
        if len(a) < 3:
            continue
        pts.append(c)
        narms.append(len(a))
        arms.append(np.r_[a[:4], np.full(max(0, 4 - len(a)), np.nan)])
        score.append(len(a) + float(prob[int(round(c[1])), int(round(c[0]))]))
    return sk, np.array(pts).reshape(-1, 2), np.array(arms).reshape(-1, 4), np.array(narms, int), np.array(score)


def nms_order(xy, score, r_px):
    from scipy.spatial import cKDTree
    order = np.argsort(-score, kind='stable')
    tree = cKDTree(xy)
    taken = np.zeros(len(xy), bool)
    keep = []
    for i in order:
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point(xy[i], r_px)] = True
    return np.array(keep, int)


def centre_points(sk, valid, prob, spacing_m, axis_m=3.0):
    inner = inner_valid(valid)
    ys, xs = np.nonzero(sk & inner)
    if not len(xs):
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    xy = np.c_[xs, ys].astype(float)
    sc = prob[ys, xs].astype(float) + 1e-6 * np.arange(len(xs))[::-1] / len(xs)
    keep = nms_order(xy, sc, spacing_m / G)
    from scipy.spatial import cKDTree
    ally = np.argwhere(sk)[:, ::-1].astype(float)
    tree = cKDTree(ally)
    dirs = np.full(len(keep), np.nan)
    for j, i in enumerate(keep):
        nb = ally[tree.query_ball_point(xy[i], axis_m / G)]
        if len(nb) < 4:
            continue
        d = nb - nb.mean(0)
        w, v = np.linalg.eigh(d.T @ d)
        e = v[:, 1]
        dirs[j] = np.mod(up_angle(e[0], e[1]), np.pi)
    return xy[keep], sc[keep], dirs


def merge_small(lab, valid, min_region_m2):
    """Regions (connected, one class) below min_region_m2 get the class of the nearest kept pixel."""
    keep = valid.copy()
    for c in np.unique(lab[valid]):
        n, cc, st, _ = cv2.connectedComponentsWithStats(((lab == c) & valid).astype(np.uint8), connectivity=4)
        small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < min_region_m2 / G / G)
        small = small[small > 0]
        if len(small):
            keep[np.isin(cc, small)] = False
    if keep.all() or not keep.any():
        return lab
    _, (iy, ix) = ndi.distance_transform_edt(~keep, return_indices=True)
    return lab[iy, ix]


def landcover_junctions(lab, valid, r1_m, r2_m):
    a, b, c, d = lab[:-1, :-1], lab[:-1, 1:], lab[1:, :-1], lab[1:, 1:]
    n = 1 + (b != a).astype(int) + ((c != a) & (c != b)) + ((d != a) & (d != b) & (d != c))
    tri = np.zeros(lab.shape, bool)
    tri[:-1, :-1] = n >= 3
    inner = inner_valid(valid)
    tri &= inner
    cs = clusters(tri, 2.0)
    # boundary pixels: class differs from a 4-neighbour
    bd = np.zeros(lab.shape, bool)
    bd[:-1] |= lab[:-1] != lab[1:]
    bd[1:] |= lab[1:] != lab[:-1]
    bd[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    bd[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    H, W = lab.shape
    pts, arms, narms, cls = [], [], [], []
    r1, r2 = r1_m / G, r2_m / G
    for cc in cs:
        x0, y0 = int(round(cc[0])), int(round(cc[1]))
        R = int(np.ceil(r2)) + 1
        ya, yb, xa, xb = max(y0 - R, 0), min(y0 + R + 1, H), max(x0 - R, 0), min(x0 + R + 1, W)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        dd = np.hypot(xx - cc[0], yy - cc[1])
        near = lab[ya:yb, xa:xb][dd <= 2.0 / G]
        present = np.unique(near)
        if len(present) < 3:
            continue
        sk = skeletonize(bd[ya:yb, xa:xb])
        ann = sk & (dd >= r1) & (dd <= r2)
        n_, cl = cv2.connectedComponents(ann.astype(np.uint8), connectivity=8)
        aa = []
        for k in range(1, n_):
            m = cl == k
            if dd[m].min() > r1 + 1.5 or (dd[m].max() - dd[m].min()) < 1.5 / G:
                continue
            ang = up_angle(xx[m] - cc[0], yy[m] - cc[1])
            aa.append(np.mod(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()), 2 * np.pi))
        aa = np.sort(np.array(aa))
        pts.append(cc)
        narms.append(len(aa))
        arms.append(np.r_[aa[:4], np.full(max(0, 4 - len(aa)), np.nan)])
        cls.append(int(np.sum(2 ** present.astype(int))))
    return np.array(pts).reshape(-1, 2), np.array(arms).reshape(-1, 4), np.array(narms, int), np.array(cls, int)


def road_mask(prob, valid, road):
    p = prob.astype(np.float32) / 255.0
    if road.startswith('p'):                       # probability channel above the threshold
        ch, thr = road[1:].split('@') if '@' in road else (road[1:], '0.5')
        return clean_mask(p[int(ch)] > float(thr), valid), p[int(ch)]
    k = int(road[1:])                              # 'c<k>': the arg-max class k
    return clean_mask(p.argmax(0) == k, valid), p[k]


def extract(prob, valid, a):
    """Objects of one image: dict(xy pixels, score, kind, dir1, dir2, size, arms, narms, cls)."""
    n0 = dict(xy=np.zeros((0, 2)), score=np.zeros(0), arms=np.zeros((0, 4)), narms=np.zeros(0, int),
              cls=np.zeros(0, int), dir1=np.zeros(0), size=np.zeros(0))
    if a.type in ('rj', 'rc'):
        m, p = road_mask(prob, valid, a.road)
        if a.type == 'rj':
            _, xy, arms, narms, sc = road_junctions(m, valid, p, a.spur, a.r1, a.r2)
            o = dict(xy=xy, score=sc, arms=arms, narms=narms, cls=np.zeros(len(xy), int),
                     dir1=arms[:, 0] if len(xy) else np.zeros(0))
        else:
            sk = prune(skeletonize(m), a.spur)
            xy, sc, d = centre_points(sk, valid, p, a.spacing)
            o = dict(xy=xy, score=sc, arms=np.full((len(xy), 4), np.nan), narms=np.zeros(len(xy), int),
                     cls=np.zeros(len(xy), int), dir1=d)
    elif a.type == 'blob':
        lab = prob.argmax(0)
        m = cv2.morphologyEx(((lab == a.blob_class) & valid).astype(np.uint8), cv2.MORPH_OPEN, disk(0.5 / G))
        n, cc, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        inner = inner_valid(valid, 1.0)
        H, W = lab.shape
        keep = []
        for i in range(1, n):
            ar = st[i, cv2.CC_STAT_AREA] * G * G
            if not (a.amin <= ar <= a.amax):
                continue
            x0, y0, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
            sub = cc[y0:y0 + h, x0:x0 + w] == i
            if not inner[y0:y0 + h, x0:x0 + w][sub].all():
                continue
            keep.append(i)
        keep = np.array(keep, int)
        xy = cen[keep] if len(keep) else np.zeros((0, 2))
        area = st[keep, cv2.CC_STAT_AREA] * G * G if len(keep) else np.zeros(0)
        o = dict(xy=xy, score=area.astype(float), arms=np.full((len(xy), 4), np.nan), narms=np.zeros(len(xy), int),
                 cls=np.zeros(len(xy), int), dir1=np.full(len(xy), np.nan), size=np.sqrt(area))
    elif a.type == 'lj':
        p = prob.astype(np.float32)
        if a.classes:
            groups = [[int(v) for v in g.split('+')] for g in a.classes.split(',')]
            p = np.stack([p[g].sum(0) for g in groups])
        lab = p.argmax(0).astype(np.int32)
        lab = merge_small(lab, valid, a.min_region)
        xy, arms, narms, cls = landcover_junctions(lab, valid, a.r1, a.r2)
        o = dict(xy=xy, score=narms + 0.0, arms=arms, narms=narms, cls=cls,
                 dir1=arms[:, 0] if len(xy) else np.zeros(0))
    else:
        raise ValueError(a.type)
    if not len(o['xy']):
        return n0
    return o


def save_drone(name, fr, o):
    m = np.load(f'{IMG}/drone/{fr:06d}.npz')
    g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
    xy = o['xy']
    q = np.c_[xy[:, 0] - nad[0], -(xy[:, 1] - nad[1])] * g * (80.0 / h)
    n = len(q)
    np.savez(f'{DET}/drone/{name}/{fr:06d}.npz', q=q, score=o['score'], kind=np.zeros(n, int), dir1=o['dir1'],
             dir2=np.full(n, np.nan), size=o.get('size', np.zeros(n)) * (80.0 / h), height=80.0, arms=o['arms'], narms=o['narms'], cls=o['cls'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seg', required=True, help='segmentation folder under cache/obj (ob_seg.py)')
    ap.add_argument('--type', required=True, choices=['rj', 'rc', 'lj', 'blob'])
    ap.add_argument('--blob-class', type=int, default=6)
    ap.add_argument('--amin', type=float, default=10.0)
    ap.add_argument('--amax', type=float, default=400.0)
    ap.add_argument('--name', required=True, help='detector name of the output (cache/det/.../<name>)')
    ap.add_argument('--road', default='p0', help="'p<ch>[@thr]' probability channel or 'c<k>' arg-max class")
    ap.add_argument('--classes', default='', help="lj: class groups, e.g. '1,2,3,4+5,6+7'")
    ap.add_argument('--spur', type=float, default=6.0)
    ap.add_argument('--r1', type=float, default=3.0)
    ap.add_argument('--r2', type=float, default=8.0)
    ap.add_argument('--spacing', type=float, default=5.0)
    ap.add_argument('--min-region', type=float, default=25.0)
    ap.add_argument('--frames', default=f'{OBJ}/tune_frames.txt')
    ap.add_argument('--no-sat', action='store_true')
    a = ap.parse_args()
    os.makedirs(f'{DET}/drone/{a.name}', exist_ok=True)
    os.makedirs(f'{DET}/sat_z19/{a.name}', exist_ok=True)
    t = []
    for fr in [int(v) for v in open(a.frames).read().split()]:
        z = np.load(f'{OBJ}/{a.seg}/drone/{fr:06d}.npz')
        t0 = time.perf_counter()
        o = extract(z['prob'], z['valid'], a)
        t.append(time.perf_counter() - t0)
        save_drone(a.name, fr, o)
    timing = dict(drone_s_per_image=float(np.median(t)), args=vars(a))
    if not a.no_sat:
        z = np.load(f'{OBJ}/{a.seg}/sat_mosaic_z19.npz')
        t0 = time.perf_counter()
        o = extract(z['prob'], z['valid'], a)
        dt = time.perf_counter() - t0
        e0, n1 = float(z['e0']), float(z['n1'])
        xy = o['xy']
        x = np.c_[e0 + (xy[:, 0] + 0.5) * G, n1 - (xy[:, 1] + 0.5) * G]
        n = len(x)
        np.savez(f'{DET}/sat_z19/{a.name}/000000.npz', x=x, score=o['score'], kind=np.zeros(n, int), dir1=o['dir1'],
                 dir2=np.full(n, np.nan), size=o.get('size', np.zeros(n)), arms=o['arms'], narms=o['narms'], cls=o['cls'])
        km2 = z['valid'].sum() * G * G / 1e6
        timing.update(sat_s_per_km2=dt / km2, sat_per_km2=n / km2, sat_n=n)
    tp = f'{DET}/ob_timing.json'
    old = json.load(open(tp)) if os.path.exists(tp) else {}
    old[a.name] = timing
    json.dump(old, open(tp, 'w'), indent=1)
    print(a.name, {k: v for k, v in timing.items() if k != 'args'}, flush=True)


if __name__ == '__main__':
    main()
