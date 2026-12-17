"""Shared code of the aerial-to-ground feasibility study on LaMAria (agent lamaria_aerial0, phase 0, diagnosis only).

- Aria fisheye model (RAD_TAN_THIN_PRISM_FISHEYE, "Fisheye624") for the control-point detections (raw 640x480 images);
- camera poses in the survey frame G (pseudo ground truth) and of the OKVIS2-X causal trajectory;
- orthophoto access (SWISSIMAGE 10 cm, LV95 tiles of 1 km, 10,000 px, name = lower-left km).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lamaria'))
import common as lc  # noqa: E402

MAIN = lc.MAIN
DATA = lc.DATA
OUT = MAIN / 'data' / 'work' / 'demos' / 'lamaria_aerial0'
ORTHO = MAIN / 'data' / 'datasets' / 'swissimage_zurich' / 'dop10_2025'
SEQS = ['sequence_2_11', 'sequence_1_19', 'R_11_5cp', 'R_12_10cp']   # development only


# ---------------------------------------------------------------- fisheye model of the raw Aria images
def fisheye_project(P, params):
    """P (N, 3) camera frame -> pixels (N, 2) of the raw 640x480 image (Aria Fisheye624)."""
    f, cx, cy = params[0], params[2], params[3]
    k = params[4:10]
    p0, p1 = params[10], params[11]
    s = params[12:16]
    x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    r = np.hypot(x, y)
    th = np.arctan(r)
    th2 = th * th
    thd = th.copy()
    tp = th.copy()
    for ki in k:
        tp = tp * th2
        thd = thd + ki * tp
    sc = np.where(r > 1e-9, thd / np.maximum(r, 1e-9), 1.0)
    xr, yr = sc * x, sc * y
    r2 = xr * xr + yr * yr
    dx = p0 * (2 * xr * xr + r2) + 2 * p1 * xr * yr + s[0] * r2 + s[1] * r2 * r2
    dy = p1 * (2 * yr * yr + r2) + 2 * p0 * xr * yr + s[2] * r2 + s[3] * r2 * r2
    return np.c_[f * (xr + dx) + cx, params[1] * (yr + dy) + cy]


def aria_calibration(seq):
    return json.loads((DATA / seq / 'aria_calibrations' / f'{seq}.json').read_text())


# ---------------------------------------------------------------- poses
_truth_cache = {}


def truth_imu(seq):
    """(t_ns, T_GS) of the pseudo ground truth as IMU poses (body found with the OKVIS log run)."""
    if seq not in _truth_cache:
        traj = lc.okvis_trajectory(seq, lc.state_of(seq))
        t, T, info = lc.truth_imu(seq, traj)
        _truth_cache[seq] = (t, T, info)
    return _truth_cache[seq]


def okvis_imu(seq):
    """(t_ns, T_WS) of the causal OKVIS2-X trajectory (log run, VIO without loop closure)."""
    traj = lc.okvis_trajectory(seq, lc.state_of(seq))
    return traj['t_ns'].to_numpy(np.int64), lc.T_of(traj[['px', 'py', 'pz']].to_numpy(float),
                                                     traj[['qx', 'qy', 'qz', 'qw']].to_numpy(float))


def georef(seq):
    """Transform pGT frame G -> LV95 (E, N, H) from georef.json: dict with R (3x3), t (3,), s."""
    g = json.loads((OUT / 'georef.json').read_text())[seq]
    return np.array(g['R']), np.array(g['t']), float(g['s'])


# ---------------------------------------------------------------- orthophoto
class Ortho:
    """Grey (or colour) crops of the SWISSIMAGE 10 cm tiles in LV95. Pixel (i, j) of tile (E0, N0) has its centre at
    E = E0 + 0.1 (j + 0.5), N = N0 + 1000 - 0.1 (i + 0.5)."""
    GSD = 0.1

    def __init__(self, colour=False):
        self.cache = {}
        self.colour = colour

    def tile(self, e_km, n_km):
        key = (e_km, n_km)
        if key not in self.cache:
            p = ORTHO / f'swissimage-dop10_2025_{e_km}-{n_km}_0.1_2056.tif'
            im = cv2.imread(str(p), cv2.IMREAD_COLOR if self.colour else cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise FileNotFoundError(p)
            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = im
        return self.cache[key]

    def crop(self, e0, n1, w, h):
        """Crop of w x h pixels at 0.1 m whose top-left pixel corner is at (e0, n1) (multiples of 0.1 m)."""
        shape = (h, w, 3) if self.colour else (h, w)
        out = np.zeros(shape, np.uint8)
        j0 = int(round(e0 / self.GSD))
        i0 = int(round(-n1 / self.GSD))
        for ek in range(int(np.floor(e0 / 1000)), int(np.floor((e0 + w * self.GSD - 1e-6) / 1000)) + 1):
            for nk in range(int(np.floor((n1 - h * self.GSD) / 1000)), int(np.floor((n1 - 1e-6) / 1000)) + 1):
                t = self.tile(ek, nk)
                tj0, ti0 = ek * 10000, -(nk + 1) * 10000          # global col / row of the tile's first pixel
                a0, a1 = max(j0, tj0), min(j0 + w, tj0 + 10000)
                b0, b1 = max(i0, ti0), min(i0 + h, ti0 + 10000)
                if a0 < a1 and b0 < b1:
                    out[b0 - i0:b1 - i0, a0 - j0:a1 - j0] = t[b0 - ti0:b1 - ti0, a0 - tj0:a1 - tj0]
        return out


class LidarRaster:
    """Crops of the LiDAR rasters of las_raster.py (0.2 m, PNG per 1 km tile, kind 'int' or 'hgrad'), returned at
    0.1 m (bilinear x2) on the same grid as Ortho.crop. A missing tile raises FileNotFoundError."""
    GSD = 0.1

    def __init__(self, kind):
        self.kind = kind
        self.cache = {}

    def tile(self, e_km, n_km):
        key = (e_km, n_km)
        if key not in self.cache:
            p = OUT / 'lidar' / f'{e_km}-{n_km}_{self.kind}.png'
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise FileNotFoundError(p)
            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = im
        return self.cache[key]

    def crop(self, e0, n1, w, h):
        E0 = np.floor(e0 / 0.2 + 1e-6) * 0.2
        N1 = np.ceil(n1 / 0.2 - 1e-6) * 0.2
        w2, h2 = int(np.ceil((e0 + w * 0.1 - E0) / 0.2)) + 1, int(np.ceil((N1 - (n1 - h * 0.1)) / 0.2)) + 1
        out = np.zeros((h2, w2), np.uint8)
        j0, i0 = int(round(E0 / 0.2)), int(round(-N1 / 0.2))
        for ek in range(int(np.floor(E0 / 1000)), int(np.floor((E0 + w2 * 0.2 - 1e-6) / 1000)) + 1):
            for nk in range(int(np.floor((N1 - h2 * 0.2) / 1000)), int(np.floor((N1 - 1e-6) / 1000)) + 1):
                t = self.tile(ek, nk)
                tj0, ti0 = ek * 5000, -(nk + 1) * 5000
                a0, a1 = max(j0, tj0), min(j0 + w2, tj0 + 5000)
                b0, b1 = max(i0, ti0), min(i0 + h2, ti0 + 5000)
                if a0 < a1 and b0 < b1:
                    out[b0 - i0:b1 - i0, a0 - j0:a1 - j0] = t[b0 - ti0:b1 - ti0, a0 - tj0:a1 - tj0]
        up = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        dj, di = int(round((e0 - E0) / 0.1)), int(round((N1 - n1) / 0.1))
        return up[di:di + h, dj:dj + w]
