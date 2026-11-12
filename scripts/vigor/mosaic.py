"""The satellite mosaic of a study area: loading, metre <-> pixel, crops in any pose."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

import data as D


@lru_cache(maxsize=2)
def load(name: str = 'g1'):
    A = D.load_area(name)
    img = cv2.imread(A['mosaic'])[:, :, ::-1].copy()
    return A, img


def to_px(A, xy):
    """Metres (x east, y north) -> mosaic pixel (col, row) as float, pixel centres at +0.5."""
    H, W = A['mosaic_hw']
    e = A['extent']
    xy = np.asarray(xy, np.float64)
    col = (xy[..., 0] - e[0]) / (e[1] - e[0]) * W
    row = (e[3] - xy[..., 1]) / (e[3] - e[2]) * H
    return col - 0.5, row - 0.5


def to_xy(A, col, row):
    H, W = A['mosaic_hw']
    e = A['extent']
    x = e[0] + (np.asarray(col, np.float64) + 0.5) / W * (e[1] - e[0])
    y = e[3] - (np.asarray(row, np.float64) + 0.5) / H * (e[3] - e[2])
    return np.stack([x, y], -1)


def m_per_px(A):
    return (A['extent'][1] - A['extent'][0]) / A['mosaic_hw'][1]


def view(name, t, theta, radius=25.0, res=0.1, s=1.0):
    """Mosaic resampled into a query frame: query point q maps to p = s R(theta) q + t. Same layout as
    ``pano.top_view`` (row 0 = forward)."""
    A, img = load(name)
    n = int(round(2 * radius / res))
    c = (np.arange(n) + 0.5) * res - radius
    X, Y = np.meshgrid(c, -c)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    P = s * np.stack([X, Y], -1) @ R.T + np.asarray(t)
    col, row = to_px(A, P)
    return cv2.remap(img, col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def local(lat, lon, half=60.0):
    """Small mosaic around a latitude/longitude from the nearest tiles (same rule as g1_area: each pixel
    from the tile with the nearest centre). Returns (image, area-like dict) in a frame centred there."""
    F = D.Frame(lat, lon)
    t = D.tiles()
    txy = F.from_latlon(t.lat.values, t.lon.values)
    sel = (np.abs(txy[:, 0]) < half + 40) & (np.abs(txy[:, 1]) < half + 40)
    T = t[sel]
    mx0, my0 = F.to_merc(np.array([-half, half]))
    mx1, my1 = F.to_merc(np.array([half, -half]))
    c0, r0 = int(np.floor(mx0)), int(np.floor(my0))
    W, H = int(np.ceil(mx1)) - c0, int(np.ceil(my1)) - r0
    mos = np.zeros((H, W, 3), np.uint8)
    best = np.full((H, W), np.inf, np.float32)
    tmx, tmy = D.merc_px(T.lat.values, T.lon.values)
    for k, f in enumerate(T.file):
        img = D.read_image(D.cached_copy(D.SAT_DIR / f, 'sat'))
        cj, ci = int(round(tmx[k] - 320 - c0)), int(round(tmy[k] - 320 - r0))
        a0, a1, b0, b1 = max(ci, 0), min(ci + 640, H), max(cj, 0), min(cj + 640, W)
        if a0 >= a1 or b0 >= b1:
            continue
        rr, cc = np.mgrid[a0:a1, b0:b1]
        d = np.maximum(np.abs(rr + 0.5 + r0 - tmy[k]), np.abs(cc + 0.5 + c0 - tmx[k])).astype(np.float32)
        win = d < best[a0:a1, b0:b1]
        mos[a0:a1, b0:b1][win] = img[a0 - ci:a1 - ci, b0 - cj:b1 - cj][win]
        best[a0:a1, b0:b1][win] = d[win]
    ext = [(c0 - F.mx0) * F.m_per_px, (c0 + W - F.mx0) * F.m_per_px,
           -(r0 + H - F.my0) * F.m_per_px, -(r0 - F.my0) * F.m_per_px]
    return mos, dict(extent=ext, mosaic_hw=[H, W])


def view_img(A, img, t, theta, radius=25.0, res=0.1, s=1.0):
    n = int(round(2 * radius / res))
    c = (np.arange(n) + 0.5) * res - radius
    X, Y = np.meshgrid(c, -c)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    P = s * np.stack([X, Y], -1) @ R.T + np.asarray(t)
    col, row = to_px(A, P)
    return cv2.remap(img, col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)
