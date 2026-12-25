"""Extractor kind ``objects_topview``: the objects of ``objects.Objects`` (processor, every option of it, e.g.
``link_slope`` and ``ground_cell``) and the top-view corners of ``topview_cuda`` as one landmark set, as
``frontend_cuda`` with both detectors (tag 0 objects, 1 corners; score = object saliency, |corner response|).
New kind, off by default (docs/nclt_diagnosis.md).

Run time (docs/runtime_frontend.md, 2026-12-25): when the object values are those that ``FrontendCuda`` supports
(grid ground, Euclidean clusters, centroid position, no appearance feature), both detectors run in one
``FrontendCuda`` call (objects on the GPU, bit-identical to ``objects.Objects``: docs/runtime_cuda.md 10.3 and
docs/runtime_frontend.md). The kind and its parameters (the cache key) do not change. ``gpu_objects=False`` keeps the
processor objects (reference)."""
from __future__ import annotations

import numpy as np

from .base import Extractor, Landmarks
from .frontend_cuda import OBJECT_DEFAULTS, OBJECT_SENSOR, FrontendCuda, TopviewCuda
from .objects import Objects


class ObjectsTopview(Extractor):
    kind = 'objects_topview'

    def __init__(self, objects: dict | None = None, topview: dict | None = None, gpu_objects: bool = True):
        super().__init__(objects=dict(objects or {}), topview=dict(topview or {}))
        self.o = Objects(**(objects or {}))
        self.t = TopviewCuda(**(topview or {}))
        self.fe = None
        po = {k: v for k, v in self.o.params.items() if not (k in ('clip_model', 'sam_model') and v is None)}
        if po.pop('clip', False):
            gpu_objects = False
        if gpu_objects and set(po) <= set(OBJECT_DEFAULTS) | set(OBJECT_SENSOR):
            # the processor detector's values (its defaults included) as the GPU detector's values
            self.fe = FrontendCuda(objects=po, topview=dict(self.t.params))

    def extract(self, frame) -> Landmarks:
        if len(frame.points) < 3:
            return Landmarks.empty(self.kind)
        if self.fe is not None:
            out = self.fe.run([np.asarray(frame.points, np.float32)])
            xa, sa, za, _ = out['objects']
            xb, sb, _ = out['topview']
            xb = np.asarray(xb, np.float32).reshape(-1, 3)
            sb = np.asarray(sb, np.float32)
        else:
            a, b = self.o.extract(frame), self.t.extract(frame)
            xa, sa, za = a.xyz, a.saliency, a.size
            xb, sb = b.xyz, b.saliency
        x = np.concatenate([np.asarray(xa, np.float32).reshape(-1, 3), np.asarray(xb, np.float32).reshape(-1, 3)])
        s = np.concatenate([np.asarray(sa, np.float32), np.abs(np.asarray(sb, np.float32))])
        z = np.concatenate([np.asarray(za, np.float32), np.zeros(len(xb), np.float32)])
        tag = np.r_[np.zeros(len(xa), np.int8), np.ones(len(xb), np.int8)]
        return Landmarks(x, s, z, {}, self.kind, 0.0, tag)


EXTRACTOR = ObjectsTopview
