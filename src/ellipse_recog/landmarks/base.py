"""Landmarks shared by the group-1 methods (plan section 7), and their cache."""
from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..api import Frame
from ..boreas.paths import work_root


@dataclass
class Landmarks:
    xyz: np.ndarray                  # (M, 3) float32, query frame
    saliency: np.ndarray             # (M,) higher = more reliable
    size: np.ndarray                 # (M,) extent in metres, 0 for point features
    features: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (M, D) float32, L2-normalised; NaN row = missing
    kind: str = ''
    extract_s: float = 0.0
    tag: np.ndarray | None = None    # (M,) int8 kind of each landmark (0 = object, 1 = corner); None = all of one kind.
                                     # Only the map builder (merge per tag) and the tag weight of the tuple selection
                                     # read it (methods/ours_gpu.py ``tag_weight``)

    def __len__(self) -> int:
        return len(self.xyz)

    def take(self, idx) -> 'Landmarks':
        return Landmarks(self.xyz[idx], self.saliency[idx], self.size[idx],
                         {k: v[idx] for k, v in self.features.items()}, self.kind, self.extract_s,
                         None if self.tag is None else self.tag[idx])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        import os
        tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')   # unique per process: caches are shared
        extra = {} if self.tag is None else {'tag': np.asarray(self.tag, np.int8)}
        np.savez(tmp, xyz=self.xyz, saliency=self.saliency, size=self.size, kind=np.array(self.kind),
                 extract_s=np.array(self.extract_s), **extra,
                 **{f'f_{k}': v.astype(np.float16) for k, v in self.features.items()})
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> 'Landmarks':
        z = np.load(path)
        feats = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith('f_')}
        return cls(z['xyz'], z['saliency'], z['size'], feats, str(z['kind']), float(z['extract_s']),
                   z['tag'] if 'tag' in z.files else None)

    @classmethod
    def empty(cls, kind: str) -> 'Landmarks':
        return cls(np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), {}, kind)


def normalise(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float32)
    n = np.linalg.norm(f, axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = f / n
    out[~np.isfinite(out).all(axis=-1)] = np.nan
    return out


class Extractor(ABC):
    kind = 'base'

    def __init__(self, **params):
        self.params = dict(params)

    def config(self) -> dict:
        return {'kind': self.kind, **self.params}

    def config_hash(self) -> str:
        return hashlib.sha1(json.dumps(self.config(), sort_keys=True, default=str).encode()).hexdigest()[:10]

    @abstractmethod
    def extract(self, frame: Frame) -> Landmarks: ...


class CachedExtractor:
    """Landmarks per (extractor config, frame uid) under WORK_ROOT/landmarks/.

    Extraction time is stored with the entry and reported on every cache hit.
    """

    def __init__(self, extractor: Extractor, root: Path | None = None):
        self.extractor = extractor
        self.dir = (root or work_root() / 'landmarks') / f'{extractor.kind}-{extractor.config_hash()}'
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg = self.dir / 'config.json'
        if not cfg.exists():
            cfg.write_text(json.dumps(extractor.config(), indent=1, default=str))

    def path(self, uid: str) -> Path:
        return self.dir / uid[:2] / f'{uid}.npz'

    def __call__(self, frame: Frame) -> Landmarks:
        p = self.path(frame.uid)
        if p.exists():
            try:
                return Landmarks.load(p)
            except (OSError, ValueError, KeyError):
                p.unlink(missing_ok=True)
        t0 = time.perf_counter()
        lm = self.extractor.extract(frame)
        lm.extract_s = time.perf_counter() - t0
        lm.save(p)
        return lm


def make_extractor(kind: str, **params) -> Extractor:
    if kind == 'lidar_corners':
        from .lidar_corners import LidarCorners
        return LidarCorners(**params)
    if kind == 'image_corners':
        from .image_corners import ImageCorners
        return ImageCorners(**params)
    if kind == 'objects':
        from .objects import Objects
        return Objects(**params)
    if kind == 'mono_objects':
        from .mono_objects import MonoObjects
        return MonoObjects(**params)
    try:                                      # other kinds: module ``<kind>.py`` with ``EXTRACTOR = <its class>``
        import importlib
        mod = importlib.import_module(f'{__package__}.{kind}')
    except ModuleNotFoundError as e:
        raise KeyError(kind) from e
    return mod.EXTRACTOR(**params)
