"""Camera height from the image alone, up to one building constant: in a panorama column where the floor edge
(depression d) and the ceiling edge (elevation e) belong to the same wall, h / H = tan d / (tan d + tan e)
(h camera height above the floor, H floor-to-ceiling height). The ratio of a query is the median over such
columns. With one constant H (tuned on the tuning run against the diagnosis height), h = ratio * H.

    env -u PYTHONPATH uv run python scripts/floorplan/height_ratio.py floor_1_2025-05-05_run_1 [...]
prints, per run, the ratio, the diagnosis height (plan ray-cast at the true pose) and the fitted H.
"""
from __future__ import annotations

import sys

import numpy as np

from common import WORK, corrected, load_gt, floor_of
from diag import height_estimate, query_truth

WALL = (0, 1, 42)       # ADE20K wall, building, column: classes for which floor and ceiling edge are one surface


def ratio(Q: dict, max_dep_deg: float = 40.0) -> tuple[float, int]:
    Q = corrected(Q)
    d = Q['dep'].astype(float)
    e = Q['ele'].astype(float)
    ok = np.isfinite(d) & np.isfinite(e) & np.isin(Q['lab_above'], WALL) & np.isin(Q['lab_below'], WALL) \
        & (d < np.radians(max_dep_deg)) & (d > np.radians(3)) & (e > np.radians(2))
    if ok.sum() < 20:
        return np.nan, int(ok.sum())
    r = np.tan(d[ok]) / (np.tan(d[ok]) + np.tan(e[ok]))
    return float(np.median(r)), int(ok.sum())


def main(seqs):
    allr, allh = [], []
    for seq in seqs:
        gt = load_gt(seq)
        R, Hd = [], []
        for f in sorted((WORK / 'queries' / seq).glob('[0-9][0-9][0-9][0-9].npz')):
            Q = dict(np.load(f))
            rr, n = ratio(Q)
            T = query_truth(seq, int(f.stem), Q, gt)
            h = height_estimate(seq, int(f.stem), Q, T)[0]
            R.append(rr)
            Hd.append(h)
        R, Hd = np.array(R), np.array(Hd)
        ok = np.isfinite(R) & np.isfinite(Hd) & (Hd > 1.0)
        Hf = np.median(Hd[ok] / R[ok]) if ok.any() else np.nan
        rel = Hd[ok] / (R[ok] * Hf) - 1
        print(f'{seq}: queries {len(R)}, ratio valid {np.isfinite(R).mean():.2f}, ratio median {np.nanmedian(R):.3f}, '
              f'diagnosis h median {np.nanmedian(Hd):.2f} m (p10 {np.nanpercentile(Hd, 10):.2f}, p90 {np.nanpercentile(Hd, 90):.2f}), '
              f'H = h / ratio median {Hf:.2f} m, |h - ratio H| / h: median {np.median(np.abs(rel)):.3f}, p80 {np.percentile(np.abs(rel), 80):.3f}')
        allr.append(R)
        allh.append(Hd)
    return allr, allh



def tilt_from_ratio(Q: dict, max_dep_deg: float = 40.0, iters: int = 3):
    """Residual tilt of the levelled frame from the image alone: on walls, tan(d - delta) / tan(e + delta) is the
    same in every column (= h / (H - h)), with delta(phi) = a cos(phi) + b sin(phi) the elevation error of the
    panorama. Robust least squares for (log k, a, b). Returns (a, b) in rad and the number of columns, or
    (0, 0, n) when there are too few columns or the azimuths do not spread."""
    from scipy.optimize import least_squares
    phi = Q['phi']
    d = Q['dep'].astype(float)
    e = Q['ele'].astype(float)
    ok = np.isfinite(d) & np.isfinite(e) & np.isin(Q['lab_above'], WALL) & np.isin(Q['lab_below'], WALL) \
        & (d < np.radians(max_dep_deg)) & (d > np.radians(3)) & (e > np.radians(2))
    n = int(ok.sum())
    if n < 100:
        return 0.0, 0.0, n
    c, s = np.cos(phi[ok]), np.sin(phi[ok])
    # azimuth spread: the resultant length of the used columns must be small enough for a and b to separate
    if np.hypot(c.mean(), s.mean()) > 0.8:
        return 0.0, 0.0, n
    dd, ee = d[ok], e[ok]

    def f(p):
        dl = p[1] * c + p[2] * s
        return np.log(np.tan(np.clip(dd - dl, 1e-3, 1.5))) - np.log(np.tan(np.clip(ee + dl, 1e-3, 1.5))) - p[0]
    k0 = np.median(np.log(np.tan(dd)) - np.log(np.tan(ee)))
    r = least_squares(f, [k0, 0.0, 0.0], loss='soft_l1', f_scale=0.03)
    a, b = r.x[1], r.x[2]
    if np.hypot(a, b) > np.radians(3):
        return 0.0, 0.0, n
    return float(a), float(b), n


if __name__ == '__main__':
    main(sys.argv[1:])
