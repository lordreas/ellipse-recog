"""Panorama geometry for the satellite demo: random turn per query, equirectangular rays, ground-plane top view.

A query panorama is turned before anything else by a circular shift of ``k`` columns (seeded per query
from its id); only the evaluation knows ``k``. Query frame: x, y in metres on the ground plane, y along the
centre column of the TURNED panorama, x to its right (the same handedness as east/north). The true
rotation from the query frame to the map frame (x east, y north) is a counter-clockwise turn by
``delta = 360 * k / W`` degrees (column u of the turned image has the compass azimuth
``az_q(u) - delta``).

Ground-plane range: a pixel with depression angle ``d`` below the horizon sees the ground at
``r = h / tan(d)`` for camera height ``h`` (default 2.5 m, one unknown scale factor per query).
"""
from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np

import data as D

CAM_H = 2.5


def turn_columns(pid: str, width: int) -> int:
    """Seeded random circular shift (columns) of a query panorama."""
    s = int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)
    return int(np.random.default_rng(s).integers(0, width))


def load(file: str, turn: bool = True):
    """Turned panorama (RGB), the shift k and the true rotation angle delta (rad, counter-clockwise)."""
    img = D.read_image(D.cached_copy(D.PANO_DIR / file, 'pano'))
    pid = file.split(',')[0]
    W = img.shape[1]
    k = turn_columns(pid, W) if turn else 0
    img = np.roll(img, k, axis=1)
    return img, k, 2 * math.pi * k / W


def azimuth(u, W):
    """Azimuth (rad, clockwise from the centre column) of column u (pixel coordinates, centre at +0.5)."""
    return (np.asarray(u, np.float64) + 0.5 - W / 2) / W * 2 * math.pi


def elevation(v, H):
    return (H / 2 - (np.asarray(v, np.float64) + 0.5)) / H * math.pi


def pixel_of(az, el, W, H):
    u = np.mod(az / (2 * math.pi) * W + W / 2 - 0.5, W)
    v = H / 2 - el / math.pi * H - 0.5
    return u, v


def ground_xy(u, v, W, H, h=CAM_H):
    """Query-frame ground point (x right, y forward) of pixels below the horizon (NaN above)."""
    az = azimuth(u, W)
    dep = -elevation(v, H)
    r = np.where(dep > 1e-3, h / np.tan(np.maximum(dep, 1e-3)), np.nan)
    return np.stack([r * np.sin(az), r * np.cos(az)], -1)


def ground_to_pixel(xy, W, H, h=CAM_H):
    xy = np.asarray(xy, np.float64)
    r = np.hypot(xy[..., 0], xy[..., 1])
    az = np.arctan2(xy[..., 0], xy[..., 1])
    el = -np.arctan2(h, r)
    return pixel_of(az, el, W, H)


def ground_cov(xy, h=CAM_H, sig_ang_deg=0.3, sig_floor=0.05):
    """2 x 2 covariance of a ground point: across the ray r * sig_ang, along it r^2 / h * sig_ang (from the
    depression-angle error), each with a floor."""
    xy = np.asarray(xy, np.float64)
    r = np.hypot(xy[:, 0], xy[:, 1])
    s = math.radians(sig_ang_deg)
    s_across = np.hypot(r * s, sig_floor)
    s_along = np.hypot((r * r + h * h) / h * s, sig_floor)
    e = xy / np.maximum(r, 1e-9)[:, None]                  # unit along the ray
    n = np.stack([-e[:, 1], e[:, 0]], -1)
    return (s_along ** 2)[:, None, None] * e[:, :, None] * e[:, None, :] + \
        (s_across ** 2)[:, None, None] * n[:, :, None] * n[:, None, :]


def top_view(img, radius=25.0, res=0.1, h=CAM_H, min_range=1.5):
    """Ground-plane top view of the panorama: rows = forward (up), cols = right; centre = camera.
    Returns the image and a validity mask (range >= min_range)."""
    H, W = img.shape[:2]
    n = int(round(2 * radius / res))
    c = (np.arange(n) + 0.5) * res - radius
    X, Y = np.meshgrid(c, -c)               # row 0 = forward-most
    u, v = ground_to_pixel(np.stack([X, Y], -1), W, H, h)
    ext = np.concatenate([img[:, -2:], img, img[:, :2]], 1)   # wrap for the interpolation
    tv = cv2.remap(ext, (u + 2).astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT)
    valid = np.hypot(X, Y) >= min_range
    tv[~valid] = 0
    return tv, valid


# ---- road plane from the panorama's own monocular depth image (remedy for sloped streets) -----------
def load_depth(file: str, k: int, shape) -> np.ndarray:
    """Monocular depth (metres along the ray, 16-bit PNG over 100 m, DAP model of the dataset) of the
    panorama, turned by the same k columns and resized to the panorama grid."""
    src = D.DEPTH_DIR / (file.rsplit('.', 1)[0] + '.png')
    z = cv2.imread(str(D.cached_copy(src, 'depth')), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 100.0
    if z.shape[:2] != tuple(shape):
        z = cv2.resize(z, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        k_img = k
    else:
        k_img = k
    return np.roll(z, k_img, axis=1)


def rays(u, v, W, H):
    az, el = azimuth(u, W), elevation(v, H)
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], -1)


def fit_road_plane(depth, ground_mask, dep_min=6.0, dep_max=40.0, iters=200, thr=0.08, seed=0):
    """Unit normal (pointing up, query frame) of the road plane from road pixels with a depression between
    ``dep_min`` and ``dep_max`` deg; RANSAC on the points, then least squares on the inliers. Returns the
    normal, the tilt (deg) and the inlier share; None if too few points."""
    H, W = depth.shape
    v, u = np.nonzero(ground_mask)
    dep = -np.degrees(elevation(v, H))
    sel = (dep >= dep_min) & (dep <= dep_max) & (depth[v, u] > 0.5)
    v, u = v[sel], u[sel]
    if len(v) < 200:
        return None
    rng = np.random.default_rng(seed)
    if len(v) > 20000:
        j = rng.choice(len(v), 20000, replace=False)
        v, u = v[j], u[j]
    P = rays(u, v, W, H) * depth[v, u][:, None]
    best, bn = -1, None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n = n / np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < np.cos(np.radians(25)):
            continue
        d0 = -n @ a
        res = np.abs(P @ n + d0) / max(abs(d0), 0.1)     # relative to the camera height
        k = int((res < thr).sum())
        if k > best:
            best, bn = k, (n, d0)
    if bn is None:
        return None
    n, d0 = bn
    inl = np.abs(P @ n + d0) / max(abs(d0), 0.1) < thr
    Q = P[inl]
    c = Q.mean(0)
    _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
    n = Vt[2] if Vt[2][2] > 0 else -Vt[2]
    return dict(n=n, tilt=float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), inliers=float(inl.mean()),
                h_depth=float(-(n @ c)))


def ground_to_pixel_plane(xy, n, W, H, h=CAM_H):
    """Pixel of the point of the road plane (normal n, camera h above it) that lies above or below the
    horizontal position xy (query frame)."""
    xy = np.asarray(xy, np.float64)
    z = (-h - n[0] * xy[..., 0] - n[1] * xy[..., 1]) / n[2]
    r = np.hypot(xy[..., 0], xy[..., 1])
    az = np.arctan2(xy[..., 0], xy[..., 1])
    el = np.arctan2(z, r)
    return pixel_of(az, el, W, H)


def top_view_plane(img, n, radius=25.0, res=0.1, h=CAM_H, min_range=1.5):
    Hh, W = img.shape[:2]
    m = int(round(2 * radius / res))
    c = (np.arange(m) + 0.5) * res - radius
    X, Y = np.meshgrid(c, -c)
    u, v = ground_to_pixel_plane(np.stack([X, Y], -1), n, W, Hh, h)
    ext = np.concatenate([img[:, -2:], img, img[:, :2]], 1)
    tv = cv2.remap(ext, (u + 2).astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT)
    valid = np.hypot(X, Y) >= min_range
    tv[~valid] = 0
    return tv, valid, u, v
