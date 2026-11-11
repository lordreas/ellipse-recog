"""``scan_context``: Scan Context (Kim and Kim, IROS 2018) over map keyframes (plan section 8.5).

Ring-sector grid (20 rings x 60 sectors, 80 m) of the maximum point height;
ring-key retrieval of the top-k map keyframes (no temporal exclusion), then
the column shift with the smallest cosine distance gives place and yaw.
Retrieval-only: the estimate is the keyframe pose rotated by the yaw offset.

``filter_voxel`` > 0 removes isolated points before the descriptor is computed, for map and query
alike: points in voxels of that size holding fewer than ``filter_min_points`` points, within
``filter_range`` metres of the sensor (0 = everywhere). The maximum-height descriptor is sensitive
to sparse high returns (overhead wires, airborne snow); see docs/boreas_log.md.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register
from ..geometry import rot_z


def scan_context(points: np.ndarray, rings=20, sectors=60, max_range=80.0, lidar_height=2.0) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    r = np.hypot(p[:, 0], p[:, 1])
    keep = (r > 0.5) & (r < max_range)
    p, r = p[keep], r[keep]
    a = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
    ri = np.minimum((r / max_range * rings).astype(int), rings - 1)
    si = np.minimum((a / (2 * np.pi) * sectors).astype(int), sectors - 1)
    sc = np.zeros(rings * sectors)
    np.maximum.at(sc, ri * sectors + si, np.maximum(p[:, 2] + lidar_height, 0))
    return sc.reshape(rings, sectors)


def remove_isolated(p: np.ndarray, voxel: float, min_points: int, max_range: float) -> np.ndarray:
    key = np.floor(p / voxel).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    lin = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= min_points
    if max_range > 0:
        keep |= np.hypot(p[:, 0], p[:, 1]) > max_range
    return p[keep]


def ring_key(sc: np.ndarray) -> np.ndarray:
    return sc.mean(axis=1)


def sc_distance(q: np.ndarray, c: np.ndarray) -> tuple[float, int]:
    """Smallest column-wise cosine distance over all column shifts of the query; returns (distance, shift)."""
    sectors = q.shape[1]
    shifts = np.stack([np.roll(q, s, axis=1) for s in range(sectors)])          # (S, R, C)
    num = (shifts * c[None]).sum(1)
    den = np.linalg.norm(shifts, axis=1) * np.linalg.norm(c, axis=0)[None]
    valid = den > 0
    cos = np.where(valid, num / np.where(valid, den, 1), 0)
    n = valid.sum(1)
    sim = np.where(n > 0, cos.sum(1) / np.maximum(n, 1), 0)
    s = int(np.argmax(sim))
    return 1.0 - float(sim[s]), s


@register('scan_context')
class ScanContext(PlaceRecognizer):
    def __init__(self, rings=20, sectors=60, max_range=80.0, top_k=10, lidar_height=2.0,
                 filter_voxel=0.0, filter_min_points=3, filter_range=25.0):
        super().__init__(rings=rings, sectors=sectors, max_range=max_range, top_k=top_k, lidar_height=lidar_height)
        if filter_voxel > 0:                       # only then part of the config, so existing maps stay valid
            self.params.update(filter_voxel=filter_voxel, filter_min_points=filter_min_points,
                               filter_range=filter_range)

    def map_key(self) -> dict:
        return {k: v for k, v in self.config().items() if k not in ('name', 'top_k')}

    def needs_images_for_map(self) -> bool:
        return False

    def _sc(self, points):
        p = self.params
        if p.get('filter_voxel', 0) > 0:
            points = remove_isolated(np.asarray(points, dtype=np.float64), p['filter_voxel'], p['filter_min_points'],
                                     p['filter_range'])
        return scan_context(points, p['rings'], p['sectors'], p['max_range'], p['lidar_height'])

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        scs, poses = [], []
        for mf in frames:
            scs.append(self._sc(mf.frame.points))
            poses.append(mf.T_map_lidar)
        np.savez(workdir / 'scan_context.npz', sc=np.stack(scs).astype(np.float32), poses=np.stack(poses))

    def load_map(self, workdir: Path) -> None:
        z = np.load(workdir / 'scan_context.npz')
        self.sc, self.poses = z['sc'].astype(np.float64), z['poses']
        self.keys = np.stack([ring_key(s) for s in self.sc])
        self.tree = cKDTree(self.keys)

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        q = self._sc(frame.points)
        t1 = time.perf_counter()
        _, cand = self.tree.query(ring_key(q), k=min(self.params['top_k'], len(self.keys)))
        cand = np.atleast_1d(cand)
        t2 = time.perf_counter()
        best = (np.inf, -1, 0)
        for c in cand:
            d, s = sc_distance(q, self.sc[c])
            if d < best[0]:
                best = (d, int(c), s)
        d, c, s = best
        yaw = s * 2 * np.pi / self.params['sectors']
        T = self.poses[c].copy()
        T[:3, :3] = T[:3, :3] @ rot_z(yaw)
        timing = {'frontend_s': t1 - t0, 'retrieve_s': t2 - t1, 'verify_s': time.perf_counter() - t2}
        return Estimate(T, 1.0 - d, timing, {'text': f'keyframe {c} shift {s} distance {d:.3f}'})
