"""L2: image keypoints lifted to 3D with the frame's own LiDAR depth (plan section 7).

Detector: ``shi_tomasi`` (classical) or ``superpoint`` (learned, via the
LightGlue package). Depth: LiDAR points projected into the image within
``radius_px`` of the keypoint; the nearest depth is taken as the surface, the
keypoint is rejected if the points around it disagree by more than
``max_depth_jump`` (relative; a depth discontinuity or occlusion), and the
depth is the median of the points on that surface. The 3D point is the
keypoint's ray at that depth, expressed in the LiDAR frame.

Features (selectable): ``rgb`` (mean colour of a 9 x 9 patch), ``desc`` (the
detector's descriptor, SuperPoint only), ``dino`` (DINOv2 patch feature at the
keypoint), ``clip`` (CLIP embedding of a square crop around the keypoint).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..api import Frame
from .base import Extractor, Landmarks, normalise


def project_lidar(frame: Frame):
    T = frame.T_cam_lidar
    pc = frame.points.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    ok = pc[:, 2] > 1.0
    pc = pc[ok]
    uvw = pc @ frame.K.T
    uv = uvw[:, :2] / uvw[:, 2:]
    h, w = frame.image.shape[:2]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv[inside], pc[inside, 2]


def lift(frame: Frame, kp: np.ndarray, radius_px: float = 6.0, max_depth_jump: float = 0.08,
         min_points: int = 2, proj=None) -> np.ndarray:
    """3D LiDAR-frame positions of keypoints (K, 2) in pixels; NaN where depth is not reliable."""
    uv, z = proj if proj is not None else project_lidar(frame)
    out = np.full((len(kp), 3), np.nan)
    if not len(uv) or not len(kp):
        return out
    nbrs = cKDTree(uv).query_ball_point(kp, radius_px)
    Kinv = np.linalg.inv(frame.K)
    T_lc = np.linalg.inv(frame.T_cam_lidar)
    for i, nb in enumerate(nbrs):
        if len(nb) < min_points:
            continue
        d = z[nb]
        dmin = d.min()
        surf = d[d <= dmin * (1 + max_depth_jump)]
        if len(surf) < min_points or (d.max() - dmin) / dmin > 3 * max_depth_jump and len(surf) < 0.5 * len(d):
            continue
        depth = float(np.median(surf))
        pc = depth * (Kinv @ np.array([kp[i, 0], kp[i, 1], 1.0]))
        out[i] = T_lc[:3, :3] @ pc + T_lc[:3, 3]
    return out


def shi_tomasi(image: np.ndarray, n: int, min_dist: int, scale: float):
    import cv2
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if scale != 1:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    c = cv2.goodFeaturesToTrack(g, maxCorners=n, qualityLevel=0.01, minDistance=max(1, int(min_dist * scale)),
                                blockSize=5)
    if c is None:
        return np.zeros((0, 2)), np.zeros(0)
    kp = c[:, 0, :].astype(np.float64) / scale
    return kp, np.linspace(1, 0.5, len(kp))           # returned in decreasing quality order


class ImageCorners(Extractor):
    kind = 'image_corners'

    def __init__(self, detector='shi_tomasi', n_max=1000, min_dist=12, scale=0.5, radius_px=6.0,
                 max_depth_jump=0.08, max_range=60.0, features=('rgb',), clip_model='ViT-B-16', crop_px=96):
        super().__init__(detector=detector, n_max=n_max, min_dist=min_dist, scale=scale, radius_px=radius_px,
                         max_depth_jump=max_depth_jump, max_range=max_range, features=list(features),
                         clip_model=clip_model if 'clip' in features else None, crop_px=crop_px)

    def extract(self, frame: Frame) -> Landmarks:
        P = self.params
        desc = None
        if P['detector'] == 'shi_tomasi':
            kp, score = shi_tomasi(frame.image, P['n_max'], P['min_dist'], P['scale'])
        elif P['detector'] == 'superpoint':
            from .appearance import superpoint_features
            kp, score, desc = superpoint_features(frame.image, P['n_max'], P['scale'])
        else:
            raise ValueError(P['detector'])
        xyz = lift(frame, kp, P['radius_px'], P['max_depth_jump'])
        ok = np.isfinite(xyz).all(1) & (np.linalg.norm(xyz[:, :2], axis=1) < P['max_range'])
        kp, score, xyz = kp[ok], score[ok], xyz[ok]
        if desc is not None:
            desc = desc[ok]
        if not len(kp):
            return Landmarks.empty(self.kind)
        feats = {}
        if 'rgb' in P['features']:
            feats['rgb'] = normalise(patch_mean(frame.image, kp, 4).astype(np.float32) / 255.0 + 1e-3)
        if 'desc' in P['features'] and desc is not None:
            feats['desc'] = normalise(desc)
        if 'dino' in P['features']:
            from .appearance import dino_at
            feats['dino'] = normalise(dino_at(frame.image, kp))
        if 'clip' in P['features']:
            from .appearance import clip_crops
            feats['clip'] = normalise(clip_crops(frame.image, kp, P['crop_px'], P['clip_model']))
        return Landmarks(xyz.astype(np.float32), np.asarray(score, np.float32), np.zeros(len(kp), np.float32),
                         feats, self.kind)


def patch_mean(image: np.ndarray, kp: np.ndarray, half: int) -> np.ndarray:
    h, w = image.shape[:2]
    out = np.zeros((len(kp), 3))
    for i, (u, v) in enumerate(np.round(kp).astype(int)):
        out[i] = image[max(v - half, 0):min(v + half + 1, h), max(u - half, 0):min(u + half + 1, w)].reshape(-1, 3).mean(0)
    return out
