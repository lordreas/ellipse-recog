"""Monocular depth models for the camera-only variant (``vision`` extra); loaded lazily, cached per process.

Each function returns a depth map in metres along the camera z axis, at the resolution of the
input image (H, W), from one RGB image. The absolute scale of such models is only approximate;
callers treat the result as correct up to one scale factor per image.
"""
from __future__ import annotations

import functools

import numpy as np

from . import appearance as A   # sets TORCH_HOME / HF_HOME under WORK_ROOT


@functools.lru_cache(maxsize=None)
def _depth_pro():
    from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
    proc = DepthProImageProcessorFast.from_pretrained('apple/DepthPro-hf')
    model = DepthProForDepthEstimation.from_pretrained('apple/DepthPro-hf').eval().to(A.torch_device()).half()
    return proc, model


def depth_pro(image: np.ndarray, focal_px: float | None = None) -> np.ndarray:
    """Depth Pro (Apple, 2024). If the true focal length in pixels is given, the depth is rescaled to it."""
    import torch
    proc, model = _depth_pro()
    h, w = image.shape[:2]
    inputs = proc(images=image, return_tensors='pt').to(A.torch_device())
    with torch.no_grad():
        out = model(pixel_values=inputs['pixel_values'].half())
    post = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
    depth = post['predicted_depth'].float().cpu().numpy()
    if focal_px is not None and post.get('focal_length') is not None:
        depth = depth * (focal_px / float(post['focal_length']))
    return depth


MODELS = {'depth_pro': depth_pro}


def mono_depth(image: np.ndarray, model: str = 'depth_pro', focal_px: float | None = None) -> np.ndarray:
    return MODELS[model](image, focal_px)
