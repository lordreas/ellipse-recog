"""Today's objects plus three-plane corners in one landmark set (experiment of docs/spires_e2e.md, 2026-11-19).

The user's idea: corners are rare but precise, so they are added to the objects. The set is the objects of
:mod:`objects` (frozen values, unchanged) followed by the corners of :mod:`plane_corners`; ``Landmarks.tag`` is 0 for
an object and 1 for a corner. A corner within ``dedup`` of an object of the same scan is dropped as a duplicate (the
object stays). ``dedup`` defaults to the corner extractor's own duplicate rule (``nms_radius`` = 0.4 m: corners closer
than this are merged); the object extractor has no duplicate rule.

Features: the objects' ``geom`` rows, NaN rows (missing) for the corners. Saliency and size: those of each extractor.
The two parts are read from their own landmark caches (``CachedExtractor``; the object cache of the frozen values
already exists), so the objects are those of the stored runs. Not a default of any method.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..api import Frame
from .base import CachedExtractor, Extractor, Landmarks

TAG_OBJECT, TAG_CORNER = 0, 1


def combine(objects: Landmarks, corners: Landmarks, dedup: float) -> tuple[Landmarks, int]:
    """Objects followed by the corners that lie farther than ``dedup`` from every object; tags 0 / 1. Returns the
    set and the number of corners dropped as duplicates."""
    keep = np.ones(len(corners), bool)
    if len(corners) and len(objects) and dedup > 0:
        d, _ = cKDTree(np.asarray(objects.xyz, np.float64)).query(np.asarray(corners.xyz, np.float64))
        keep = d > dedup
    c = corners.take(np.flatnonzero(keep))
    feats = {}
    for name, f in objects.features.items():
        f = np.asarray(f, np.float32)
        feats[name] = np.concatenate([f, np.full((len(c), f.shape[1]), np.nan, np.float32)])
    tag = np.r_[np.full(len(objects), TAG_OBJECT, np.int8), np.full(len(c), TAG_CORNER, np.int8)]
    lm = Landmarks(np.concatenate([np.asarray(objects.xyz, np.float32), np.asarray(c.xyz, np.float32)]).reshape(-1, 3),
                   np.r_[np.asarray(objects.saliency, np.float32), np.asarray(c.saliency, np.float32)],
                   np.r_[np.asarray(objects.size, np.float32), np.asarray(c.size, np.float32)],
                   feats, ObjectsCorners.kind, objects.extract_s + corners.extract_s, tag)
    return lm, int((~keep).sum())


class ObjectsCorners(Extractor):
    """``objects``: parameters of :class:`objects.Objects`; ``corners``: parameters of
    :class:`plane_corners.PlaneCorners` (the experiment uses ``support_radius = adjacent = 1.6``); ``dedup`` in m.
    ``inner_cache`` (not a parameter): read and write the two parts through their own landmark caches."""
    kind = 'objects_corners'

    def __init__(self, objects: dict | None = None, corners: dict | None = None, dedup: float = 0.4,
                 inner_cache: bool = True):
        from .objects import Objects
        from .plane_corners import PlaneCorners
        super().__init__(objects=dict(objects or {}), corners=dict(corners or {}), dedup=float(dedup))
        self.obj = Objects(**self.params['objects'])
        self.cor = PlaneCorners(**self.params['corners'])
        # complete values in the cache key
        self.params['objects'] = {k: v for k, v in self.obj.config().items() if k != 'kind'}
        self.params['corners'] = {k: v for k, v in self.cor.config().items() if k != 'kind'}
        if inner_cache:
            self.obj, self.cor = CachedExtractor(self.obj), CachedExtractor(self.cor)

    def _run(self, part, frame: Frame) -> Landmarks:
        if isinstance(part, CachedExtractor):
            return part(frame)
        return part.extract(frame)

    def extract(self, frame: Frame) -> Landmarks:
        lm, _ = combine(self._run(self.obj, frame), self._run(self.cor, frame), self.params['dedup'])
        return lm


EXTRACTOR = ObjectsCorners
