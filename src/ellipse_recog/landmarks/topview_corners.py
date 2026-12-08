"""Top-view corners (TLS bench, docs/spires_tls_bench.md, detector c). Investigation code; no method uses it.

Input: a levelled cloud (z up): a hand-held scan turned with the IMU gravity, or a tile of the terrestrial laser
scanner (TLS) cloud in the site frame. The origin is the sensor (``max_range`` crops around it; ``None`` for a tile).

1. Height above the local ground: lowest point of the 3 x 3 cells of ``ground_cell`` metres (the rule of
   ``objects.height_above_ground``).
2. One occupancy image per height band (``bands``, metres above the ground) at ``pixel`` metres per pixel: a pixel
   is 1 if a point of the band falls into it (the number of points is not used: the densities of the sensors
   differ). The image is smoothed with a Gaussian of ``blur`` metres.
3. Harris response (``cv2.cornerHarris``, block ``block`` pixels, aperture 3, ``k``), as the corner detector of the
   drone demo (``aerial/detectors.py``). Local maxima (3 x 3) above ``min_response`` times the response of an ideal
   corner (two walls of 0.3 m at a right angle, same pixel, blur and block), radius suppression ``nms`` metres per
   band (the stronger stays).
4. Landmark: the pixel centre, z = the ground under it plus the middle of the band. ``kind`` = band index;
   score = response / ideal corner.
"""
from __future__ import annotations

import functools

import cv2
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

from ..api import Frame
from .base import Extractor, Landmarks

TOPVIEW_DEFAULTS = dict(
    pixel=0.15,                     # metres per pixel (0.1-0.2 m asked); the object voxel
    bands=((0.5, 2.0), (2.0, 5.0)), # metres above the ground: low (furniture, trunks, low walls), high (walls, buildings)
    blur=0.15,                      # Gaussian smoothing of the occupancy (metres; 1 pixel): closes gaps of the rings
    block=5,                        # Harris window (pixels): 0.75 m
    k=0.04,                         # Harris constant (OpenCV default; drone demo)
    min_response=0.1,               # share of the ideal corner response
    nms=1.0,                        # metres, per band
    ground_cell=2.0,                # today's object ground cell
    min_range=1.0,                  # hand-held: operator within arm's length
    max_range=40.0,                 # horizontal; None: no crop (TLS tile)
    gpu_corners=False,              # option: blur, Harris, peaks on the GPU (topview_gpu.py; not bit-equal to OpenCV)
)


@functools.lru_cache(maxsize=16)
def ideal_corner(pixel: float, blur: float, block: int, k: float) -> float:
    """Harris response of two walls of 0.3 m thickness meeting at a right angle."""
    n, t = 96, max(1, int(round(0.3 / pixel)))
    img = np.zeros((n, n), np.float32)
    img[n // 2:n // 2 + t, n // 2:] = 1
    img[n // 2:, n // 2:n // 2 + t] = 1
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur / pixel)
    return float(cv2.cornerHarris(img, int(block), 3, k).max())


def ground_grid(p: np.ndarray, cell: float):
    """Ground height per cell (lowest point of the 3 x 3 cells; NaN where no cell of the 3 x 3 has a point) and
    the origin of the grid."""
    o = np.floor(p[:, :2].min(0) / cell) * cell
    ij = np.floor((p[:, :2] - o) / cell).astype(np.int64)
    low = np.full(tuple(ij.max(0) + 1), np.inf)
    np.minimum.at(low, (ij[:, 0], ij[:, 1]), p[:, 2])
    g = minimum_filter(low, size=3, mode='constant', cval=np.inf)
    g[~np.isfinite(g)] = np.nan
    return g, o


def ground_at(g: np.ndarray, o: np.ndarray, cell: float, xy: np.ndarray) -> np.ndarray:
    ij = np.floor((xy - o) / cell).astype(np.int64)
    ok = (ij >= 0).all(1) & (ij[:, 0] < g.shape[0]) & (ij[:, 1] < g.shape[1])
    out = np.full(len(xy), np.nan)
    out[ok] = g[ij[ok, 0], ij[ok, 1]]
    return out


def radius_nms(x: np.ndarray, score: np.ndarray, radius: float) -> np.ndarray:
    """Indices kept by greedy suppression (strongest first)."""
    order = np.argsort(-score)
    tree = cKDTree(x[order])
    alive = np.ones(len(order), bool)
    for i in range(len(order)):
        if alive[i]:
            nb = tree.query_ball_point(x[order[i]], radius)
            alive[nb] = False
            alive[i] = True
    return order[alive]


def radius_nms_pairs(x: np.ndarray, score: np.ndarray, radius: float) -> np.ndarray:
    """``radius_nms`` with one pair search instead of one ball search per point (docs/runtime_cuda.md section 10):
    the same order (``np.argsort(-score)``), the same test (distance <= radius) and the same greedy rule (a point stays
    if no earlier kept point lies within the radius), so the same indices; the loop runs only over the points that
    have an earlier neighbour."""
    order = np.argsort(-score)
    n = len(order)
    if n < 2:
        return order
    pairs = cKDTree(x[order]).query_pairs(radius, output_type='ndarray')
    if not len(pairs):
        return order
    pairs.sort(axis=1)                                   # (earlier, later) in the order
    pairs = pairs[np.lexsort((pairs[:, 0], pairs[:, 1]))]
    later, starts = np.unique(pairs[:, 1], return_index=True)
    ends = np.r_[starts[1:], len(pairs)]
    alive = [True] * n
    earlier = pairs[:, 0].tolist()
    for j, a, b in zip(later.tolist(), starts.tolist(), ends.tolist()):
        for i in earlier[a:b]:
            if alive[i]:
                alive[j] = False
                break
    return order[np.asarray(alive)]


class TopviewCorners(Extractor):
    kind = 'topview_corners'

    def __init__(self, **params):
        unknown = set(params) - set(TOPVIEW_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown parameters {sorted(unknown)}')
        P = {**TOPVIEW_DEFAULTS, **params}
        P['bands'] = tuple(tuple(map(float, b)) for b in P['bands'])
        if not P['gpu_corners']:
            P.pop('gpu_corners')                    # stored only when set (parameters of existing caches unchanged)
        super().__init__(**P)

    def run(self, points: np.ndarray):
        """Corners of a levelled cloud: positions (M, 3), score (M,), band index (M,)."""
        P = self.params
        p = np.asarray(points, np.float64)
        r = np.hypot(p[:, 0], p[:, 1])
        sel = r >= P['min_range']
        if P['max_range']:
            sel &= r <= P['max_range']
        p = p[sel]
        empty = (np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64))
        if len(p) < 10:
            return empty
        g, go = ground_grid(p, P['ground_cell'])
        h = p[:, 2] - ground_at(g, go, P['ground_cell'], p[:, :2])
        px = P['pixel']
        o = np.floor(p[:, :2].min(0) / px) * px - 4 * px
        shape = tuple((np.ceil((p[:, :2].max(0) - o) / px) + 4).astype(int))
        ref = ideal_corner(px, P['blur'], P['block'], P['k'])
        if P.get('gpu_corners'):                    # option: the corner step on the GPU (topview_gpu.py)
            import cupy as cp
            from .topview_gpu import corners
            im8 = np.zeros((2,) + shape, np.uint8)
            cnt = []
            for b, (lo, hi) in enumerate(P['bands']):
                q = p[(h >= lo) & (h < hi)]
                cnt.append(len(q))
                ij = np.floor((q[:, :2] - o) / px).astype(np.int64)
                im8[b, ij[:, 0], ij[:, 1]] = 1
            gd = cp.asarray(g)
            return corners(cp.asarray(im8).ravel(), shape[1], shape[0], shape[1], P['bands'], cnt, gd, g.shape[1], go,
                           o, P, ref, boff=shape[0] * shape[1])
        xs, ss, ks = [], [], []
        for b, (lo, hi) in enumerate(P['bands']):
            q = p[(h >= lo) & (h < hi)]
            if len(q) < 3:
                continue
            ij = np.floor((q[:, :2] - o) / px).astype(np.int64)
            img = np.zeros(shape, np.float32)
            img[ij[:, 0], ij[:, 1]] = 1.0
            if P['blur'] > 0:
                img = cv2.GaussianBlur(img, (0, 0), P['blur'] / px)
            R = cv2.cornerHarris(img, int(P['block']), 3, P['k']) / ref
            peak = (R >= cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R >= P['min_response'])
            peak[:3], peak[-3:], peak[:, :3], peak[:, -3:] = False, False, False, False
            i, j = np.nonzero(peak)
            if not len(i):
                continue
            xy = o + (np.c_[i, j] + 0.5) * px
            sc = R[i, j]
            gz = ground_at(g, go, P['ground_cell'], xy)
            ok = np.isfinite(gz)
            if P['max_range']:
                ok &= np.hypot(xy[:, 0], xy[:, 1]) <= P['max_range']
            xy, sc, gz = xy[ok], sc[ok], gz[ok]
            keep = radius_nms(xy, sc, P['nms']) if len(xy) else np.zeros(0, np.int64)
            xs.append(np.c_[xy[keep], gz[keep] + (lo + hi) / 2])
            ss.append(sc[keep])
            ks.append(np.full(len(keep), b, np.int64))
        if not xs:
            return empty
        return np.concatenate(xs), np.concatenate(ss), np.concatenate(ks)

    def extract(self, frame: Frame) -> Landmarks:
        x, s, k = self.run(frame.points)
        return Landmarks(x.astype(np.float32), s.astype(np.float32), np.zeros(len(x), np.float32), {}, self.kind)

    def landmark_set(self, points: np.ndarray):
        """The landmarks as the engine's input (``core/types.py``); ``kind`` = band index."""
        from ..core.types import LandmarkSet
        x, s, k = self.run(points)
        return LandmarkSet(x, kind=k, meta=dict(kind=self.kind, score=s))


EXTRACTOR = TopviewCorners
