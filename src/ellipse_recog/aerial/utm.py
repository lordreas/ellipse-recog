"""Universal Transverse Mercator (UTM) on the GRS80 ellipsoid: geodetic latitude, longitude <-> easting, northing.

Krueger series to order n^6 (Karney 2011, "Transverse Mercator with an accuracy of a few nanometers"): error below
1 mm within 1,000 km of the central meridian. Used to read the official German orthophotos (ETRS89 / UTM zone 32N,
EPSG:25832). ETRS89 latitude and longitude are taken as WGS84 (the two frames differ by about 0.8 m in 2020 by the
drift of the Eurasian plate; the measured map offset of the evaluation holds that part).
"""
from __future__ import annotations

import numpy as np

A_GRS = 6378137.0
F_GRS = 1 / 298.257222101
K0 = 0.9996
E0 = 500000.0


def _consts(a: float = A_GRS, f: float = F_GRS):
    n = f / (2 - f)
    n2, n3, n4, n5, n6 = n ** 2, n ** 3, n ** 4, n ** 5, n ** 6
    A = a / (1 + n) * (1 + n2 / 4 + n4 / 64 + n6 / 256)
    alpha = [n / 2 - 2 * n2 / 3 + 5 * n3 / 16 + 41 * n4 / 180 - 127 * n5 / 288 + 7891 * n6 / 37800,
             13 * n2 / 48 - 3 * n3 / 5 + 557 * n4 / 1440 + 281 * n5 / 630 - 1983433 * n6 / 1935360,
             61 * n3 / 240 - 103 * n4 / 140 + 15061 * n5 / 26880 + 167603 * n6 / 181440,
             49561 * n4 / 161280 - 179 * n5 / 168 + 6601661 * n6 / 7257600,
             34729 * n5 / 80640 - 3418889 * n6 / 1995840,
             212378941 * n6 / 319334400]
    beta = [n / 2 - 2 * n2 / 3 + 37 * n3 / 96 - n4 / 360 - 81 * n5 / 512 + 96199 * n6 / 604800,
            n2 / 48 + n3 / 15 - 437 * n4 / 1440 + 46 * n5 / 105 - 1118711 * n6 / 3870720,
            17 * n3 / 480 - 37 * n4 / 840 - 209 * n5 / 4480 + 5569 * n6 / 90720,
            4397 * n4 / 161280 - 11 * n5 / 504 - 830251 * n6 / 7257600,
            4583 * n5 / 161280 - 108847 * n6 / 3991680,
            20648693 * n6 / 638668800]
    e = np.sqrt(f * (2 - f))
    return A, alpha, beta, e


_A, _ALPHA, _BETA, _E = _consts()


def central_meridian(zone: int) -> float:
    return -183.0 + 6.0 * zone


def latlon_to_utm(lat, lon, zone: int = 32):
    """Geodetic latitude, longitude (deg) -> UTM easting, northing (m), northern hemisphere."""
    phi = np.radians(np.asarray(lat, float))
    lam = np.radians(np.asarray(lon, float) - central_meridian(zone))
    s = np.sin(phi)
    t = np.sinh(np.arctanh(s) - _E * np.arctanh(_E * s))          # tan of the conformal latitude
    xi_p = np.arctan2(t, np.cos(lam))
    eta_p = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    xi, eta = xi_p.copy(), eta_p.copy()
    for j, a in enumerate(_ALPHA, 1):
        xi = xi + a * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta = eta + a * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    return E0 + K0 * _A * eta, K0 * _A * xi


def utm_to_latlon(e, n, zone: int = 32, iters: int = 4):
    """UTM easting, northing (m), northern hemisphere -> geodetic latitude, longitude (deg)."""
    xi = np.asarray(n, float) / (K0 * _A)
    eta = (np.asarray(e, float) - E0) / (K0 * _A)
    xi_p, eta_p = xi.copy(), eta.copy()
    for j, b in enumerate(_BETA, 1):
        xi_p = xi_p - b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p = eta_p - b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    tau_p = np.sin(xi_p) / np.sqrt(np.sinh(eta_p) ** 2 + np.cos(xi_p) ** 2)     # tan of the conformal latitude
    lam = np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    e2 = _E * _E
    tau = tau_p.copy()
    for _ in range(iters):                                                    # Newton (Karney 2011, eq. 19-21)
        sig = np.sinh(_E * np.arctanh(_E * tau / np.sqrt(1 + tau * tau)))
        tp = tau * np.sqrt(1 + sig * sig) - sig * np.sqrt(1 + tau * tau)
        tau = tau + (tau_p - tp) / np.sqrt(1 + tp * tp) * (1 + (1 - e2) * tau * tau) / ((1 - e2) * np.sqrt(1 + tau * tau))
    return np.degrees(np.arctan(tau)), np.degrees(lam) + central_meridian(zone)
