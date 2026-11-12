"""Facade landmarks (lead item 2b): street-front building corners and boundaries between two buildings.

Map side (first test): vertices of OSM building footprints (data/datasets/osm/sf_buildings_m1.json, ODbL,
Overpass download of 2026-11-12) that lie on the outer boundary of all buildings and within 20 m of a
street centre line; vertices closer than 0.8 m merged. Footprints are at ground level, so this tests the
panorama side without the roof shift of the tile.

Panorama side: per column the contact row of the building class on a ground-like class (sidewalk, road,
kerb, terrain); the facade colour 1-3 m above the contact; a boundary is a column where that colour or the
contact range jumps. The point is the contact of that column on the ground plane.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

import data as D
import mosaic
import osm
import pano

SRC = D.REPO / 'data' / 'datasets' / 'osm' / 'sf_buildings_m1.json'
KIND_FACADE = 8
FAC = dict(min_dep=3.0, max_range=18.0, band=(0.8, 3.0), win=0.6, color_step=28.0, range_step=1.2, min_run=0.8,
           nms=1.0)


def map_facades(area: str, res=0.2, road_dist=20.0):
    A, _ = mosaic.load(area)
    F = D.Frame(A['frame']['lat0'], A['frame']['lon0'])
    els = [e for e in json.load(open(SRC))['elements'] if e['type'] == 'way' and 'geometry' in e]
    polys = []
    for e in els:
        ll = np.array([(g['lat'], g['lon']) for g in e['geometry']])
        polys.append(F.from_latlon(ll[:, 0], ll[:, 1]))
    allp = np.concatenate(polys)
    x0, y0 = allp.min(0) - 5
    x1, y1 = allp.max(0) + 5
    W, H = int((x1 - x0) / res) + 1, int((y1 - y0) / res) + 1
    to_px = lambda p: np.c_[(p[:, 0] - x0) / res, (y1 - p[:, 1]) / res]
    m = np.zeros((H, W), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(to_px(p) * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
    edge = m.astype(bool) & ~cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
    dist_edge = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3) * res
    # distance to street centre lines
    rm = np.zeros((H, W), np.uint8)
    for w in osm.ways():
        if w['tags'].get('highway') not in osm.HALF or w['tags'].get('highway') == 'service':
            continue
        ll = np.array([(g['lat'], g['lon']) for g in w['geometry']])
        q = to_px(F.from_latlon(ll[:, 0], ll[:, 1]))
        cv2.polylines(rm, [np.round(q * 4).astype(np.int32)], False, 1, 1, shift=2)
    dist_road = cv2.distanceTransform((1 - rm).astype(np.uint8), cv2.DIST_L2, 3) * res
    V = np.unique(np.round(np.concatenate([p[:-1] for p in polys]), 2), axis=0)
    q = np.clip(np.round(to_px(V)).astype(int), 0, [W - 1, H - 1])
    keep = (dist_edge[q[:, 1], q[:, 0]] <= 0.5) & (dist_road[q[:, 1], q[:, 0]] <= road_dist)
    V = V[keep]
    import landmarks as LM
    V = V[LM.nms(V, 0.8)]
    return V


def pano_facades(img, lab, p=FAC, h=pano.CAM_H):
    H, W = lab.shape
    bld = lab == 17
    gl = np.isin(lab, (2, 7, 8, 9, 10, 11, 13, 14, 15, 23, 24, 29))
    v0 = int(H / 2 + p['min_dep'] / 180 * H)
    c = bld[v0 - 1:H - 3] & gl[v0:H - 2] & gl[v0 + 1:H - 1]
    has = c.any(0)
    last = c.shape[0] - 1 - np.argmax(c[::-1], axis=0)
    vc = np.where(has, last + v0 - 1, -1).astype(float)
    dep = np.where(vc > 0, -pano.elevation(np.maximum(vc, 0), H), np.nan)
    rng = np.where(dep > 0, h / np.tan(np.where(dep > 0, dep, 1)), np.nan)
    rng[rng > p['max_range'] + 4] = np.nan
    # facade colour 0.8-3 m above the contact
    f = img.astype(np.float32)
    col = np.full((W, 3), np.nan, np.float32)
    for u in np.nonzero(np.isfinite(rng))[0]:
        r = rng[u]
        a0 = vc[u] - np.degrees(np.arctan2(p['band'][1], r)) / 180 * H
        a1 = vc[u] - np.degrees(np.arctan2(p['band'][0], r)) / 180 * H
        rows = np.arange(int(max(a0, 0)), int(max(a1, 1)))
        rows = rows[bld[rows, u]] if len(rows) else rows
        if len(rows) >= 3:
            col[u] = np.median(f[rows, u], 0)
    xs = []
    ok = np.isfinite(col[:, 0]) & np.isfinite(rng)
    for u in range(W):
        if not ok[u]:
            continue
        r = rng[u]
        k = max(2, int(round(p['win'] / (2 * np.pi * r) * W)))
        lo, hi = u - k, u + k
        if lo < 0 or hi >= W or not (ok[lo:u].all() and ok[u + 1:hi + 1].all()):
            continue
        cl, ch = np.median(col[lo:u], 0), np.median(col[u + 1:hi + 1], 0)
        rl, rh = np.median(rng[lo:u]), np.median(rng[u + 1:hi + 1])
        if np.abs(cl - ch).max() >= p['color_step'] or abs(rl - rh) >= p['range_step']:
            az = pano.azimuth(u, W)
            xs.append((u, r * np.sin(az), r * np.cos(az), np.abs(cl - ch).max()))
    if not xs:
        return np.zeros((0, 2))
    X = np.array(xs)
    xy = X[:, 1:3]
    xy = xy[np.hypot(xy[:, 0], xy[:, 1]) <= p['max_range']]
    import landmarks as LM
    j = LM.nms(xy, p['nms'])
    return xy[j]
