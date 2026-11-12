"""Kerb corners of the map: the virtual sharp corner where the kerb lines of two crossing streets meet.

Map side only. OSM gives the street centre lines (data/datasets/osm, ODbL), not the kerbs; the kerb offset of
each street side is measured in the mosaic: the brightness profile across the street, median along the
street segment (cars and trees average out), and the strongest step from dark asphalt to the lighter
sidewalk between 3 and 13 m from the centre line. At every intersection node the kerb lines of two
angularly neighbouring streets (60-120 deg apart) are intersected on the side facing each other.
"""
from __future__ import annotations

import math

import numpy as np

import data as D
import mosaic
import osm

ROAD = ('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street')


def _segments(F):
    """Street segments between intersection nodes: (node_a, node_b, xy_a, xy_b)."""
    ways = [w for w in osm.ways() if w['tags'].get('highway') in ROAD]
    count = {}
    for w in ways:
        for k, nid in enumerate(w['nodes']):
            count[nid] = count.get(nid, 0) + (2 if k in (0, len(w['nodes']) - 1) else 1)
    inter = {n for n, c in count.items() if c >= 2}
    segs = []
    for w in ways:
        ll = np.array([(g['lat'], g['lon']) for g in w['geometry']])
        xy = F.from_latlon(ll[:, 0], ll[:, 1])
        cut = [0] + [k for k, n in enumerate(w['nodes'][1:-1], 1) if n in inter] + [len(xy) - 1]
        for a, b in zip(cut[:-1], cut[1:]):
            if np.hypot(*(xy[b] - xy[a])) > 15:
                segs.append((w['nodes'][a], w['nodes'][b], xy[a], xy[b]))
    return segs, inter


def kerb_offsets(A, img, segs, step=0.12, o_min=2.0, o_max=16.0):
    """Per segment and side (+1 left, -1 right): kerb offset (m) and step strength."""
    from scipy.ndimage import map_coordinates
    L = img.astype(np.float32).mean(-1)
    offs = np.arange(o_min, o_max, step)
    out = []
    for na, nb, a, b in segs:
        d = b - a
        length = np.hypot(*d)
        d = d / length
        n = np.array([-d[1], d[0]])
        ts = np.arange(8.0, length - 8.0, 0.5)
        if len(ts) < 6:
            out.append({+1: (np.nan, 0.0), -1: (np.nan, 0.0)})
            continue
        res = {}
        for s in (+1, -1):
            P = a[None, None] + ts[:, None, None] * d + s * offs[None, :, None] * n          # (T, O, 2)
            c, r = mosaic.to_px(A, P)
            prof = map_coordinates(L, [r.ravel(), c.ravel()], order=1, mode='nearest').reshape(P.shape[:2])
            med = np.median(prof, 0)
            k = int(round(0.6 / step))
            grad = np.full(len(offs), -np.inf)
            grad[k:-k] = med[2 * k:] - med[:-2 * k]
            sel = (offs >= 3.0) & (offs <= 13.0)
            j = int(np.argmax(np.where(sel, grad, -np.inf)))
            res[s] = (float(offs[j]), float(grad[j]))
        out.append(res)
    return out


def kerb_corners(area: str, min_step=8.0):
    A, img = mosaic.load(area)
    F = D.Frame(A['frame']['lat0'], A['frame']['lon0'])
    segs, inter = _segments(F)
    offs = kerb_offsets(A, img, segs, )
    # incident segments per intersection node: direction away from the node, its offset on each side
    inc = {}
    for (na, nb, a, b), o in zip(segs, offs):
        d = (b - a) / np.hypot(*(b - a))
        inc.setdefault(na, []).append((a, d, o[+1], o[-1]))            # left/right seen from the node outwards
        inc.setdefault(nb, []).append((b, -d, o[-1], o[+1]))
    pts = []
    for nid, lst in inc.items():
        if len(lst) < 2:
            continue
        X = lst[0][0]
        ang = [math.atan2(d[1], d[0]) for _, d, _, _ in lst]
        order = np.argsort(ang)
        for i in range(len(order)):
            ia, ib = order[i], order[(i + 1) % len(order)]
            da, db = lst[ia][1], lst[ib][1]
            dang = (ang[ib] - ang[ia]) % (2 * math.pi)
            if not (math.radians(60) <= dang <= math.radians(120)):
                continue
            # B lies to the left of A (counter-clockwise): A's left kerb, B's right kerb
            oa, sa = lst[ia][2]
            ob, sb = lst[ib][3]
            if not (np.isfinite(oa) and np.isfinite(ob)) or sa < min_step or sb < min_step:
                continue
            na_ = np.array([-da[1], da[0]])
            nb_ = np.array([-db[1], db[0]])
            pa = X + oa * na_
            pb = X - ob * nb_
            M = np.array([da, -db]).T
            try:
                ta, tb = np.linalg.solve(M, pb - pa)
            except np.linalg.LinAlgError:
                continue
            pts.append(pa + ta * da)
    return np.asarray(pts).reshape(-1, 2)
