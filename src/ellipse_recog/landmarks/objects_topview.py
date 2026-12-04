"""Extractor kind ``objects_topview``: the objects of ``objects.Objects`` (processor, every option of it, e.g.
``link_slope`` and ``ground_cell``) and the top-view corners of ``topview_cuda`` as one landmark set, as
``frontend_cuda`` with both detectors (tag 0 objects, 1 corners; score = object saliency, |corner response|).
New kind, off by default (docs/nclt_diagnosis.md)."""
from __future__ import annotations

import numpy as np

from .base import Extractor, Landmarks
from .frontend_cuda import TopviewCuda
from .objects import Objects


class ObjectsTopview(Extractor):
    kind = 'objects_topview'

    def __init__(self, objects: dict | None = None, topview: dict | None = None):
        super().__init__(objects=dict(objects or {}), topview=dict(topview or {}))
        self.o = Objects(**(objects or {}))
        self.t = TopviewCuda(**(topview or {}))

    def extract(self, frame) -> Landmarks:
        if len(frame.points) < 3:
            return Landmarks.empty(self.kind)
        a, b = self.o.extract(frame), self.t.extract(frame)
        x = np.concatenate([np.asarray(a.xyz, np.float32).reshape(-1, 3), np.asarray(b.xyz, np.float32).reshape(-1, 3)])
        s = np.concatenate([np.asarray(a.saliency, np.float32), np.abs(np.asarray(b.saliency, np.float32))])
        z = np.concatenate([np.asarray(a.size, np.float32), np.zeros(len(b.xyz), np.float32)])
        tag = np.r_[np.zeros(len(a.xyz), np.int8), np.ones(len(b.xyz), np.int8)]
        return Landmarks(x, s, z, {}, self.kind, 0.0, tag)


EXTRACTOR = ObjectsTopview
