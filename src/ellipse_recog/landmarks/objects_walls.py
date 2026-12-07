"""Extractor kind ``objects_walls`` (docs/wall_landmarks.md, off by default; no frozen method uses it): the landmarks of
a base extractor of method U (``frontend_cuda`` or ``objects_topview``: objects tag 0, top-view corners tag 1) with the
top-view corners replaced by wall landmarks of :mod:`wall_edges` (wall edges and, with ``ends``, the ends of the wall
segments), or, with ``keep_corners``, the wall landmarks added as a third type. A front-end only (no matching).

Tags: objects 0; wall landmarks 1 (``keep_corners`` off: variant W) or corners 1 and wall landmarks 2 (variant W+).
Saliency of a wall landmark: the shorter wall of an edge, the wall length of an end; size 0.

The base part is read from its own landmark cache (``CachedExtractor`` under WORK_ROOT/landmarks, the cache of the U
runs) so that the objects are those of the stored U runs; a missing entry is computed and written there, as a U run
would do.
"""
from __future__ import annotations

import numpy as np

from ..api import Frame
from .base import CachedExtractor, Extractor, Landmarks, make_extractor
from .wall_edges import WallEdges


class ObjectsWalls(Extractor):
    kind = 'objects_walls'

    def __init__(self, base: dict | None = None, walls: dict | None = None, ends: bool = True,
                 keep_corners: bool = False, inner_cache: bool = True):
        base = dict(base or {'kind': 'frontend_cuda'})
        super().__init__(base=base, walls=dict(walls or {}), ends=bool(ends), keep_corners=bool(keep_corners))
        b = dict(base)
        self.base = make_extractor(b.pop('kind'), **b)
        self.walls = WallEdges(**self.params['walls'])
        self.params['walls'] = {k: v for k, v in self.walls.params.items()}     # complete values in the cache key
        if inner_cache:
            self.base = CachedExtractor(self.base)

    def _base(self, frame: Frame) -> Landmarks:
        if isinstance(self.base, CachedExtractor):
            return self.base(frame)
        return self.base.extract(frame)

    def wall_landmarks(self, points) -> tuple[np.ndarray, np.ndarray]:
        """(xyz (M, 3), saliency (M,)) of the wall landmarks of a levelled cloud."""
        r = self.walls.run(points)
        x, s = [r['xyz']], [r['score']]
        if self.params['ends'] and len(r['ends']):
            seg = r['segments']
            # an end keeps the length of its segment as saliency (ends: first all low ends, then all high ends, minus
            # those near an edge; the length is looked up by the nearest segment end)
            if len(seg):
                c, d, L = seg[:, :2], seg[:, 2:4], seg[:, 4]
                tips = np.concatenate([c - 0.5 * L[:, None] * d, c + 0.5 * L[:, None] * d])
                dd = np.linalg.norm(r['ends'][:, None, :2] - tips[None], axis=2)
                sal = np.r_[L, L][dd.argmin(1)]
            else:
                sal = np.zeros(len(r['ends']))
            x.append(r['ends'])
            s.append(sal)
        return np.concatenate(x).reshape(-1, 3), np.concatenate(s)

    def extract(self, frame: Frame) -> Landmarks:
        b = self._base(frame)
        bx = np.asarray(b.xyz, np.float32).reshape(-1, 3)
        btag = np.zeros(len(bx), np.int8) if b.tag is None else np.asarray(b.tag, np.int8)
        keep = np.ones(len(bx), bool) if self.params['keep_corners'] else btag == 0
        if len(frame.points) >= 50:
            wx, ws = self.wall_landmarks(frame.points)
        else:
            wx, ws = np.zeros((0, 3)), np.zeros(0)
        wtag = 2 if self.params['keep_corners'] else 1
        x = np.concatenate([bx[keep], wx.astype(np.float32)])
        s = np.r_[np.asarray(b.saliency, np.float32)[keep], ws.astype(np.float32)]
        z = np.r_[np.asarray(b.size, np.float32)[keep], np.zeros(len(wx), np.float32)]
        tag = np.r_[btag[keep], np.full(len(wx), wtag, np.int8)]
        return Landmarks(x, s, z, {}, self.kind, 0.0, tag)


EXTRACTOR = ObjectsWalls
