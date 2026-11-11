"""The one interface every place-recognition method implements (plan section 6).

A query is one LiDAR scan and one aligned camera image; the answer is the
pose of the scan in the map, or "not in map". There is no pose prior.

Rules that keep the comparison honest:

- :class:`Frame` carries no pose, sequence name or time stamp.
- ``build_map`` is the only place a method sees poses (map frames only).
- ``localize`` returns one pose and a score; the evaluator decides acceptance.
"""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


@dataclass(frozen=True, eq=False)
class Frame:
    uid: str                  # opaque hash of (sequence, stamp); cache key only
    points: np.ndarray        # (N, 3) float32, query frame, motion-compensated
    intensity: np.ndarray     # (N,) float32
    ring: np.ndarray          # (N,) uint8
    image: np.ndarray         # (H, W, 3) uint8 RGB, rectified
    K: np.ndarray             # (3, 3)
    T_cam_lidar: np.ndarray   # (4, 4): p_cam = T_cam_lidar @ p_lidar


@dataclass(frozen=True, eq=False)
class MapFrame:               # map building only
    frame: Frame
    T_map_lidar: np.ndarray   # (4, 4) ground truth


@dataclass(eq=False)
class Estimate:
    T_map_lidar: np.ndarray | None              # None = "not in map"
    score: float = -np.inf                      # higher = more confident; -inf when None
    timing: dict[str, float] = field(default_factory=dict)   # frontend_s, retrieve_s, verify_s, ...
    debug: dict[str, Any] = field(default_factory=dict)      # small overlay payload (plan section 10)

    @classmethod
    def none(cls, **timing: float) -> 'Estimate':
        return cls(None, -np.inf, dict(timing))


class PlaceRecognizer(ABC):
    """Base class. Subclasses set ``name`` and implement the four methods."""

    name: str = 'base'

    def __init__(self, **params: Any):
        self.params = dict(params)

    def config(self) -> dict:
        """Complete parameters, for the manifest and the map cache key."""
        return {'name': self.name, **self.params}

    def config_hash(self) -> str:
        return hashlib.sha1(json.dumps(self.config(), sort_keys=True, default=str).encode()).hexdigest()[:12]

    def map_key(self) -> dict:
        """The part of the configuration the map depends on (default: all of it)."""
        return self.config()

    @abstractmethod
    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None: ...

    @abstractmethod
    def load_map(self, workdir: Path) -> None: ...

    @abstractmethod
    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate: ...

    def map_frame_stride(self) -> int:
        """Use every n-th map keyframe (methods with dense maps may thin them)."""
        return 1

    def needs_images_for_map(self) -> bool:
        return True

    def close(self) -> None:
        """Release external resources (processes, GPU memory)."""


_REGISTRY: dict[str, Callable[..., PlaceRecognizer]] = {}


def register(name: str):
    def deco(factory):
        _REGISTRY[name] = factory
        return factory
    return deco


def make_method(name: str, params: dict | None = None) -> PlaceRecognizer:
    from . import methods  # noqa: F401  (populates the registry)
    base = name.split('@')[0]
    if base not in _REGISTRY:
        raise KeyError(f'unknown method {name!r}; known: {sorted(_REGISTRY)}')
    m = _REGISTRY[base](**(params or {}))
    m.name = name
    m.registry_name = base     # maps are cached per registry method and map key, so variants share them
    return m


def registered() -> list[str]:
    from . import methods  # noqa: F401
    return sorted(_REGISTRY)
