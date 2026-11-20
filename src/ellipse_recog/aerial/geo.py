"""Geodesy for the aerial demo: WGS84 to a local east-north-up frame, Web Mercator tiles.

The map frame of the demo is the local ENU tangent frame at ``ORIGIN`` (east, north in metres). Over 50 km
the horizontal distortion of the tangent plane is below 2 m and the same for map and truth.
"""
from __future__ import annotations

import numpy as np

A_WGS = 6378137.0
F_WGS = 1 / 298.257223563
E2 = F_WGS * (2 - F_WGS)
ORIGIN = (39.92, 44.825, 1000.0)            # lat, lon (deg), ellipsoid height (m): near Urtsadzor (AMtown)


def geodetic_to_ecef(lat, lon, h):
    lat, lon = np.radians(lat), np.radians(lon)
    n = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1 - E2) + h) * np.sin(lat)
    return np.stack([x, y, z], -1)


def _enu_rot(lat0, lon0):
    la, lo = np.radians(lat0), np.radians(lon0)
    return np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def geodetic_to_enu(lat, lon, h, origin=ORIGIN):
    lat0, lon0, h0 = origin
    d = geodetic_to_ecef(lat, lon, h) - geodetic_to_ecef(lat0, lon0, h0)
    return d @ _enu_rot(lat0, lon0).T


def enu_to_geodetic(e, n, u=0.0, origin=ORIGIN, iters: int = 5):
    """Inverse of :func:`geodetic_to_enu` (iterative, exact to sub-millimetre)."""
    lat0, lon0, h0 = origin
    x = geodetic_to_ecef(lat0, lon0, h0) + np.stack(np.broadcast_arrays(e, n, u), -1) @ _enu_rot(lat0, lon0)
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    lon = np.arctan2(Y, X)
    p = np.hypot(X, Y)
    lat = np.arctan2(Z, p * (1 - E2))
    for _ in range(iters):
        nn = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - nn
        lat = np.arctan2(Z, p * (1 - E2 * nn / (nn + h)))
    nn = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - nn
    return np.degrees(lat), np.degrees(lon), h


# ---- Web Mercator (XYZ tiles, 256 px) ---------------------------------------------------------------------
def latlon_to_pixel(lat, lon, z):
    """Global pixel coordinates (x right, y down) at zoom ``z``."""
    s = 256 * 2 ** z
    x = (np.asarray(lon) + 180.0) / 360.0 * s
    la = np.radians(lat)
    y = (1 - np.log(np.tan(la) + 1 / np.cos(la)) / np.pi) / 2 * s
    return x, y


def pixel_to_latlon(x, y, z):
    s = 256 * 2 ** z
    lon = np.asarray(x) / s * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * np.asarray(y) / s))))
    return lat, lon


def ground_resolution(lat, z):
    """Metres per pixel of a zoom-``z`` tile at latitude ``lat``."""
    return np.cos(np.radians(lat)) * 2 * np.pi * A_WGS / (256 * 2 ** z)
