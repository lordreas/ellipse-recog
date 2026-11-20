"""Point landmarks detected independently in one nadir image (drone image resampled to the map resolution, or a
satellite raster). The descriptors of the learned detectors are never used for the lookup.

Detectors (``method``):
- ``superpoint``, ``aliked``, ``disk``: learned keypoints (``lightglue`` package), then radius NMS in metres and
  the strongest ``density`` points per km2 of valid image;
- ``segments``: centroids of SAM automatic masks with an area between ``min_area`` and ``max_area`` m2.
All positions are pixel coordinates of the input image; the caller converts them to metres.
"""
from __future__ import annotations

import math
import os

import numpy as np

os.environ.setdefault('TORCH_HOME', '/home/leonard/git/ellipse-recog/data/work/models/torch')
os.environ.setdefault('HF_HOME', '/home/leonard/git/ellipse-recog/data/work/models/hf')

_MODELS: dict = {}


def _device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _extractor(method: str, max_kp: int):
    import lightglue
    key = (method, max_kp)
    if key not in _MODELS:
        cls = dict(superpoint=lightglue.SuperPoint, aliked=lightglue.ALIKED, disk=lightglue.DISK)[method]
        kw = dict(max_num_keypoints=max_kp)
        if method == 'superpoint':
            kw.update(detection_threshold=0.0005, nms_radius=2)
        elif method == 'aliked':
            kw.update(detection_threshold=0.0)
        elif method == 'disk':
            kw.update(detection_threshold=0.0)
        _MODELS.clear()                              # one model on the GPU at a time
        _MODELS[key] = cls(**kw).eval().to(_device())
    return _MODELS[key]


def radius_nms(xy: np.ndarray, score: np.ndarray, radius: float) -> np.ndarray:
    """Indices kept by greedy NMS (strongest first) with a minimum distance ``radius`` (pixels)."""
    from scipy.spatial import cKDTree
    order = np.argsort(-score)
    if not len(order):
        return order
    tree = cKDTree(xy)
    dead = np.zeros(len(xy), bool)
    keep = []
    for i in order:
        if dead[i]:
            continue
        keep.append(i)
        dead[tree.query_ball_point(xy[i], radius)] = True
    return np.asarray(keep, np.int64)


def keypoints(img: np.ndarray, valid: np.ndarray, method: str, gsd: float, nms_m: float = 4.0,
              density: float = 4000.0, border_m: float = 2.0, max_kp: int = 8192):
    """Learned keypoints with NMS of ``nms_m`` metres; at most ``density`` per km2 of valid area.

    Returns (xy pixels (K, 2), score (K,))."""
    import cv2
    import torch
    ex = _extractor(method, max_kp)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)[None].to(_device())
    with torch.inference_mode():
        out = ex({'image': t})
    xy = out['keypoints'][0].float().cpu().numpy()
    sc = out['keypoint_scores'][0].float().cpu().numpy()
    if not len(xy):
        return np.zeros((0, 2)), np.zeros(0)
    # inside the valid area with a border (image edges and the black frame of the levelled image)
    b = max(1, int(round(border_m / gsd)))
    inner = cv2.erode(valid.astype(np.uint8), np.ones((2 * b + 1, 2 * b + 1), np.uint8)) > 0
    ij = np.clip(np.round(xy).astype(int), 0, [valid.shape[1] - 1, valid.shape[0] - 1])
    ok = inner[ij[:, 1], ij[:, 0]]
    xy, sc = xy[ok], sc[ok]
    keep = radius_nms(xy, sc, nms_m / gsd)
    xy, sc = xy[keep], sc[keep]
    area_km2 = inner.sum() * gsd * gsd / 1e6
    cap = max(1, int(round(density * area_km2)))
    return xy[:cap], sc[:cap]


def segments(img: np.ndarray, valid: np.ndarray, gsd: float, min_area: float = 20.0, max_area: float = 2000.0,
             points_per_side: int = 32, model: str = 'facebook/sam-vit-base', border_m: float = 2.0,
             nms_m: float = 4.0):
    """Centroids of SAM automatic masks (area in m2 between min_area and max_area, not touching the border).

    Returns (xy pixels (K, 2), score (K,) = predicted IoU, area m2 (K,))."""
    import cv2
    from transformers import pipeline
    key = ('sam', model, points_per_side)
    if key not in _MODELS:
        _MODELS.clear()
        _MODELS[key] = pipeline('mask-generation', model=model, device=0 if _device() == 'cuda' else -1)
    gen = _MODELS[key]
    from PIL import Image
    rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    out = gen(rgb, points_per_batch=256, points_per_crop=points_per_side, pred_iou_thresh=0.86,
              stability_score_thresh=0.9)
    b = max(1, int(round(border_m / gsd)))
    inner = cv2.erode(valid.astype(np.uint8), np.ones((2 * b + 1, 2 * b + 1), np.uint8)) > 0
    xy, sc, ar = [], [], []
    for m, s in zip(out['masks'], out['scores']):
        m = np.asarray(m, bool)
        a = m.sum() * gsd * gsd
        if a < min_area or a > max_area:
            continue
        if (m & ~inner).any():
            continue
        yy, xx = np.nonzero(m)
        xy.append((xx.mean(), yy.mean()))
        sc.append(float(s))
        ar.append(a)
    if not xy:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    xy, sc, ar = np.array(xy), np.array(sc), np.array(ar)
    keep = radius_nms(xy, sc, nms_m / gsd)
    return xy[keep], sc[keep], ar[keep]
