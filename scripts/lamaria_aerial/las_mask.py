"""Phase 0b, map-side ground mask from the airborne LiDAR swissSURFACE3D (flight 2024-02-15, COPC LAZ tiles of 1 km).

  <aria env python> las_mask.py <tile.copc.laz> [...]

Per tile (name = lower-left km) two uint8 PNG rasters of 5,000 x 5,000 cells at 0.2 m, north up, written to
OUT/lidar/<E>-<N>_{ndsm,cls}.png (OUT = data/work/demos/lamaria_aerial0b):
  ndsm: normalised height DSM - DTM in steps of 5 cm (0-12.75 m, clipped).
        DTM = mean height of the ground (class 2) and bridge-deck (class 17) points per cell, gaps filled from the
        nearest filled cell; DSM = max height of the points of classes 1 (unclassified: cars, street furniture),
        2, 3 (vegetation), 6 (building) and 17 per cell, gaps filled from the nearest filled cell. Classes 7 (noise),
        9 (water), 14/15 (wires, masts: tram wires over the streets) and 26/27 (other) are not used.
  cls : class of the highest point (of the classes above) per cell, gaps nearest-filled.
Non-ground (map mask of variant 2) = ndsm > 0.3 m or cls == 6; it is derived in the study, not stored.
Runs in the separate env with laspy (data/work/envs/aria), not in the main env.
"""
import re
import sys
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from scipy import ndimage

OUT = Path('/home/leonard/git/ellipse-recog/data/work/demos/lamaria_aerial0b/lidar')
RES = 0.2
W = int(1000 / RES)
DSM_CLS = (1, 2, 3, 6, 17)


def fill(G):
    bad = ~np.isfinite(G)
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        G = G[tuple(idx)]
    return G


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in sys.argv[1:]:
        e_km, n_km = map(int, re.search(r'_(\d{4})-(\d{4})_', Path(f).name).groups())
        las = laspy.read(f)
        x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
        cls = np.asarray(las.classification)
        keep = np.isin(cls, DSM_CLS)
        x, y, z, cls = x[keep], y[keep], z[keep], cls[keep]
        e0, n0 = e_km * 1000.0, n_km * 1000.0
        ix = np.clip(((x - e0) / RES).astype(np.int64), 0, W - 1)
        iy = np.clip(W - 1 - ((y - n0) / RES).astype(np.int64), 0, W - 1)
        lin = iy * W + ix
        del x, y, ix, iy
        g = (cls == 2) | (cls == 17)
        s = np.bincount(lin[g], z[g], W * W)
        c = np.bincount(lin[g], None, W * W)
        dtm = fill(np.where(c > 0, s / np.maximum(c, 1), np.nan).reshape(W, W))
        o = np.lexsort((z, lin))                         # by cell, then height: last of each cell = highest
        last = np.r_[np.flatnonzero(np.diff(lin[o])), len(o) - 1]
        top = o[last]
        dsm = np.full(W * W, np.nan)
        tc = np.zeros(W * W, np.uint8)
        dsm[lin[top]] = z[top]
        tc[lin[top]] = cls[top]
        dsm = dsm.reshape(W, W)
        bad = ~np.isfinite(dsm)
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        dsm = dsm[tuple(idx)]
        tc = tc.reshape(W, W)[tuple(idx)]
        nd = np.clip(np.round((dsm - dtm) / 0.05), 0, 255).astype(np.uint8)
        Image.fromarray(nd).save(OUT / f'{e_km}-{n_km}_ndsm.png')
        Image.fromarray(tc).save(OUT / f'{e_km}-{n_km}_cls.png')
        print(f, f'ground cells {float((c > 0).mean()):.3f}, non-ground share {float(((nd > 6) | (tc == 6)).mean()):.3f}',
              flush=True)


if __name__ == '__main__':
    main()
