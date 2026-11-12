"""Road mask of a study area from OpenStreetMap (map side only; the query never sees it).

The satellite detector fires on roof details and tree highlights as much as on road markings; the map
keeps only landmarks on the road surface. Source: OSM ways with a ``highway`` tag (Overpass API download of
2026-11-12, ODbL), ``data/datasets/osm/sf_roads_m1g1.json``. Each way is drawn with a half width by its type
(or from its ``lanes`` tag); footways, paths and steps are left out.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

import data as D
import mosaic

SRC = D.REPO / 'data' / 'datasets' / 'osm' / 'sf_roads_m1g1.json'
HALF = {'motorway': 10.0, 'trunk': 10.0, 'primary': 9.0, 'secondary': 9.0, 'tertiary': 8.0,
        'motorway_link': 5.0, 'trunk_link': 5.0, 'primary_link': 5.0, 'secondary_link': 5.0, 'tertiary_link': 5.0,
        'residential': 6.0, 'unclassified': 6.0, 'living_street': 5.0, 'service': 3.0}


def ways():
    return [e for e in json.load(open(SRC))['elements'] if e['type'] == 'way' and 'geometry' in e]


def road_mask(area: str, extra: float = 0.0) -> np.ndarray:
    path = D.OUT / f'roadmask_{area}_{extra:g}.png'
    if path.exists():
        return cv2.imread(str(path), cv2.IMREAD_UNCHANGED) > 0
    A, img = mosaic.load(area)
    F = D.Frame(A['frame']['lat0'], A['frame']['lon0'])
    res = mosaic.m_per_px(A)
    H, W = img.shape[:2]
    m = np.zeros((H, W), np.uint8)
    for w in ways():
        hw = w['tags'].get('highway')
        if hw not in HALF:
            continue
        half = HALF[hw]
        lanes = w['tags'].get('lanes')
        try:
            if lanes:
                half = max(half, float(lanes.split(';')[0]) * 1.7 + 2.5)
        except ValueError:
            pass
        ll = np.array([(g['lat'], g['lon']) for g in w['geometry']])
        xy = F.from_latlon(ll[:, 0], ll[:, 1])
        c, r = mosaic.to_px(A, xy)
        pts = np.round(np.c_[c, r] * 4).astype(np.int32)        # 2 fractional bits
        th = max(1, int(round(2 * (half + extra) / res)))
        cv2.polylines(m, [pts], False, 255, thickness=th, lineType=cv2.LINE_8, shift=2)
    cv2.imwrite(str(path), m)
    return m > 0
