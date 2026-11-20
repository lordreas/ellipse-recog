"""SAM segments of one nadir image (drone image resampled to a fixed ground resolution, or a satellite raster):
centroid, area and shape / colour features per segment. Used for objects (roofs, tree crowns, patches) whose
centroid is the landmark. Model: SAM ViT-B (``facebook/sam-vit-base``, Apache-2.0) through ``transformers``.
"""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault('HF_HOME', '/home/leonard/git/ellipse-recog/data/work/models/hf')

FEATURES = ('cx', 'cy', 'area_px', 'score', 'rect', 'solidity', 'elong', 'r', 'g', 'b', 'exg', 'sd', 'border')
_GEN = {}


def generator(model: str = 'facebook/sam-vit-base'):
    if model not in _GEN:
        import warnings
        warnings.filterwarnings('ignore')
        from transformers import pipeline
        _GEN.clear()
        _GEN[model] = pipeline('mask-generation', model=model, device=0)
    return _GEN[model]


def segment_features(img: np.ndarray, valid: np.ndarray, masks, scores, corner_eps: float | None = None):
    """One row of FEATURES per mask (pixel units; colours 0-255 of the BGR image). With ``corner_eps`` (pixels)
    also the outline vertices of every mask (Douglas-Peucker with that tolerance) as rows (mask row, x, y)."""
    import cv2
    inner = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    rows = []
    corners = []
    f = img.astype(np.float32)
    for m, s in zip(masks, scores):
        m = np.asarray(m, bool)
        a = int(m.sum())
        if a < 4:
            continue
        ys, xs = np.nonzero(m)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        rect = a / max(w * h, 1.0)
        hull = cv2.convexHull(c)
        solidity = a / max(cv2.contourArea(hull), 1.0)
        elong = max(w, h) / max(min(w, h), 1.0)
        bgr = f[m].mean(0)
        sd = float(f[m].std(0).mean())
        exg = float(2 * bgr[1] - bgr[0] - bgr[2])
        border = float((~inner[m]).mean())
        if corner_eps is not None:
            v = cv2.approxPolyDP(c, corner_eps, True).reshape(-1, 2)
            if len(v) <= 16:
                corners.extend((len(rows), float(x), float(y)) for x, y in v)
        rows.append((xs.mean(), ys.mean(), a, float(s), rect, solidity, elong, bgr[2], bgr[1], bgr[0], exg, sd, border))
    feats = np.asarray(rows, np.float64).reshape(-1, len(FEATURES))
    if corner_eps is None:
        return feats
    return feats, np.asarray(corners, np.float64).reshape(-1, 3)


def segments(img: np.ndarray, valid: np.ndarray, points_per_batch: int = 64, pred_iou: float = 0.86,
             stability: float = 0.9, corner_eps: float | None = None):
    import cv2
    from PIL import Image
    gen = generator()
    o = gen(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), points_per_batch=points_per_batch,
            pred_iou_thresh=pred_iou, stability_score_thresh=stability)
    return segment_features(img, valid, o['masks'], o['scores'], corner_eps)
