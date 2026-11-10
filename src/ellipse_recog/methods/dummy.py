"""Reference methods that are given ground truth at construction (plan sections 8 and 8.5).

They are the only methods that see ground truth, through ``set_ground_truth``
(called by the runner with a table uid -> (T_map_lidar, label)), never through
``localize``. ``oracle`` and ``abstain`` test the harness and never appear in
reports; ``keyframe_oracle`` is a reference row: the best any keyframe
retrieval can do.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register


class _GroundTruthMethod(PlaceRecognizer):
    uses_ground_truth = True

    def set_ground_truth(self, table: dict[str, tuple[np.ndarray, str]]) -> None:
        self._gt = table

    def needs_images_for_map(self) -> bool:
        return False


@register('oracle')
class Oracle(_GroundTruthMethod):
    """Returns the true pose for in-map queries and "not in map" for absent ones."""

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        workdir.mkdir(parents=True, exist_ok=True)

    def load_map(self, workdir: Path) -> None:
        pass

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        T, label = self._gt[frame.uid]
        if label == 'absent':
            return Estimate.none()
        return Estimate(np.array(T), 1.0, {}, {'text': 'oracle'})

    def map_frame_stride(self) -> int:
        return 10**9


@register('abstain')
class Abstain(PlaceRecognizer):
    def build_map(self, frames, workdir: Path) -> None:
        workdir.mkdir(parents=True, exist_ok=True)

    def load_map(self, workdir: Path) -> None:
        pass

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        return Estimate.none()

    def map_frame_stride(self) -> int:
        return 10**9

    def needs_images_for_map(self) -> bool:
        return False


@register('keyframe_oracle')
class KeyframeOracle(_GroundTruthMethod):
    """Nearest map keyframe position with the true orientation (ceiling of retrieval-only methods)."""

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        poses = np.stack([f.T_map_lidar for f in frames])
        np.save(workdir / 'keyframes.npy', poses)

    def load_map(self, workdir: Path) -> None:
        self.keyframes = np.load(workdir / 'keyframes.npy')
        self.tree = cKDTree(self.keyframes[:, :3, 3])

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        T, label = self._gt[frame.uid]
        d, i = self.tree.query(T[:3, 3])
        if label == 'absent':
            return Estimate.none()
        out = np.array(T)
        out[:3, 3] = self.keyframes[i, :3, 3]
        return Estimate(out, 1.0, {}, {'text': f'keyframe {i} at {d:.1f} m'})
