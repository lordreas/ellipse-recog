"""Objects from one camera image and monocular depth (camera-only variant of the L3 objects).

The depth map comes from a cache written by ``scripts/boreas/mono_depth_da3.py`` (Depth Anything 3,
metric model; its own environment). Pixels are back-projected with the known intrinsics, pixels at
depth discontinuities are dropped, and the resulting point cloud goes through the same ground
removal, clustering and compactness filter as the LiDAR objects.

``scale``:

- ``"model"`` (query side): the depth is used as the model returns it. Positions are in a frame
  centred at the camera with the axes of the LiDAR frame (z up), correct up to one scale factor.
  No LiDAR point is read.
- ``"lidar"`` (map side): the depth map is multiplied by the median ratio of LiDAR depth to model
  depth at the projected LiDAR points, and positions are returned in the LiDAR frame. This gives
  the map metric scale, as the LiDAR depth does for the keypoints of the ``visual`` baseline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..api import Frame
from ..boreas.paths import work_root
from .base import Extractor, Landmarks, normalise
from .image_corners import project_lidar
from .lidar_corners import voxel_downsample
from .objects import cluster, cluster_statistics, height_above_ground


def load_depth(uid: str, tag: str):
    path = work_root() / 'mono_depth' / tag / uid[:2] / f'{uid}.npz'
    if not path.exists():
        raise FileNotFoundError(f'no cached monocular depth for frame {uid} ({path}); run scripts/boreas/mono_depth_da3.py')
    z = np.load(path)
    return z['depth'].astype(np.float32), (z['sky'] if 'sky' in z.files else None)


def camera_offset(frame: Frame) -> np.ndarray:
    """Position of the LiDAR origin in the camera-centred frame with LiDAR axes (metres)."""
    return frame.T_cam_lidar[:3, :3].T @ frame.T_cam_lidar[:3, 3]


class MonoObjects(Extractor):
    kind = 'mono_objects'

    def __init__(self, depth='da3metric-1008', scale='model', max_range=40.0, edge_rel=0.04, voxel=0.15,
                 min_height=0.3, max_height=6.0, max_footprint=4.0, min_extent_z=0.25, min_points=6):
        super().__init__(depth=depth, scale=scale, max_range=max_range, edge_rel=edge_rel, voxel=voxel,
                         min_height=min_height, max_height=max_height, max_footprint=max_footprint,
                         min_extent_z=min_extent_z, min_points=min_points)

    def extract(self, frame: Frame) -> Landmarks:
        P = self.params
        d, sky = load_depth(frame.uid, P['depth'])
        h, w = d.shape
        if not frame.image.size:
            raise ValueError('mono_objects needs the image (for its size)')
        H, W = frame.image.shape[:2]
        sx, sy = w / W, h / H
        fx, fy, cx, cy = frame.K[0, 0] * sx, frame.K[1, 1] * sy, frame.K[0, 2] * sx, frame.K[1, 2] * sy
        s = 1.0
        if P['scale'] == 'lidar':
            uv, z = project_lidar(frame)
            zm = d[np.minimum((uv[:, 1] * sy).astype(int), h - 1), np.minimum((uv[:, 0] * sx).astype(int), w - 1)]
            ok = np.isfinite(zm) & (zm > 1.0) & (z < 60)
            if ok.sum() < 100:
                return Landmarks.empty(self.kind)
            s = float(np.median(z[ok] / zm[ok]))
        valid = np.isfinite(d) & (d > 1.0)
        if sky is not None and sky.shape == d.shape:
            valid &= ~sky
        # pixels on depth discontinuities ("flying pixels") would bridge objects and background
        rel = np.zeros_like(d)
        rel[:, 1:] = np.maximum(rel[:, 1:], np.abs(d[:, 1:] - d[:, :-1]) / np.minimum(d[:, 1:], d[:, :-1]))
        rel[:, :-1] = np.maximum(rel[:, :-1], rel[:, 1:])
        dv = np.abs(d[1:] - d[:-1]) / np.minimum(d[1:], d[:-1])
        rel[1:] = np.maximum(rel[1:], dv)
        rel[:-1] = np.maximum(rel[:-1], dv)
        valid &= rel < P['edge_rel']
        v_, u_ = np.nonzero(valid)
        z = d[v_, u_].astype(np.float64) * s
        pc = np.c_[(u_ + 0.5 - cx) / fx * z, (v_ + 0.5 - cy) / fy * z, z]
        p = pc @ frame.T_cam_lidar[:3, :3]                    # camera-centred, LiDAR axes: R_lc @ p_cam
        if P['scale'] == 'lidar':
            p = p - camera_offset(frame)                      # LiDAR frame
        r = np.linalg.norm(p[:, :2], axis=1)
        p = p[(r > 2.5) & (r < P['max_range'])]
        if len(p) < P['min_points']:
            return Landmarks.empty(self.kind)
        hg = height_above_ground(p)
        p = p[(hg > P['min_height']) & (hg < P['max_height'])]
        if len(p) < P['min_points']:
            return Landmarks.empty(self.kind)
        v = voxel_downsample(p, P['voxel'])
        xyz, sal, size, geom, _ = cluster_statistics(v, cluster(v), P)
        if not xyz:
            return Landmarks.empty(self.kind)
        return Landmarks(np.asarray(xyz, np.float32), np.asarray(sal, np.float32), np.asarray(size, np.float32),
                         {'geom': normalise(np.asarray(geom))}, self.kind)
