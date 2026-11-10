"""Small planar quad helpers used by the tuple-hash core.

Moved unchanged from ``synthetic/qpi.py`` and ``synthetic/legacy2d/ellipse_matcher.py``
so that ``tuplehash`` depends on nothing synthetic. Both modules re-import them.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class HashingError(ValueError):
    """Raised when a tuple cannot produce a stable geometric hash."""


def _quad_unit_square_coordinates(
    points: np.ndarray,
    a_idx: int,
    b_idx: int,
    c_idx: int,
    d_idx: int,
) -> np.ndarray:
    a = points[a_idx]
    b = points[b_idx]
    diagonal = b - a
    length_sq = float(diagonal @ diagonal)
    if length_sq <= 1e-12:
        raise HashingError("degenerate quad diagonal")
    perp = np.array([-diagonal[1], diagonal[0]], dtype=np.float64)

    def convert(point: np.ndarray) -> tuple[float, float]:
        rel = point - a
        along = float(rel @ diagonal) / length_sq
        across = float(rel @ perp) / length_sq
        return along + across, along - across

    x_c, y_c = convert(points[c_idx])
    x_d, y_d = convert(points[d_idx])
    return np.array([x_c, y_c, x_d, y_d], dtype=np.float64)


class FeatureKernel(Protocol):
    def __call__(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Return a [0, 1] weight for each aligned (4, D) candidate."""
        ...


@dataclass(frozen=True)
class GaussianFeatureKernel:
    """RBF of mean squared component error; bandwidth has feature units.

    This is a dimension-normalized similarity, not a calibrated probability.
    For RGB, supply floating-point values in [0, 1].
    """

    bandwidth: float = 0.08

    def __post_init__(self) -> None:
        if not math.isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("feature bandwidth must be finite and positive")

    def __call__(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        delta = np.asarray(candidates, dtype=float) - np.asarray(query, dtype=float)
        return np.exp(-np.mean(delta * delta, axis=(-2, -1)) / (2 * self.bandwidth**2))


def canonical_quad_batch(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized existing Astrometry quad convention for generic quads.

    Returns hashes, canonical point permutations, and a validity mask. Exact
    geometric symmetries do not admit a unique geometric vertex labeling.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 3 or xy.shape[1:] != (4, 2):
        raise ValueError("xy must have shape (N, 4, 2)")
    pairs = np.array(list(itertools.combinations(range(4), 2)))
    delta = xy[:, pairs[:, 1]] - xy[:, pairs[:, 0]]
    d2 = np.sum(delta * delta, axis=2)
    longest = np.argmax(d2, axis=1)
    ab = pairs[longest].copy()
    remaining = np.array([[i for i in range(4) if i not in pair] for pair in pairs])
    cd = remaining[longest].copy()
    row = np.arange(len(xy))
    a = xy[row, ab[:, 0]]
    diagonal = xy[row, ab[:, 1]] - a
    length2 = np.maximum(d2[row, longest], 1e-30)
    rel = xy[row[:, None], cd] - a[:, None]
    perp = np.column_stack([-diagonal[:, 1], diagonal[:, 0]])
    along = np.sum(rel * diagonal[:, None], axis=2) / length2[:, None]
    across = np.sum(rel * perp[:, None], axis=2) / length2[:, None]
    coords = np.stack([along + across, along - across], axis=2)
    flip = coords[:, :, 0].sum(axis=1) > 1
    coords[flip] = 1 - coords[flip]
    ab[flip] = ab[flip, ::-1]
    swap = coords[:, 0, 0] > coords[:, 1, 0]
    coords[swap] = coords[swap, ::-1]
    cd[swap] = cd[swap, ::-1]
    valid = (np.isfinite(xy).all(axis=(1, 2)) & (d2.min(axis=1) > 1e-12)
             & (np.sum((coords - 0.5)**2, axis=2) <= 0.5 + 1e-12).all(axis=1))
    return coords.reshape(-1, 4), np.column_stack([ab, cd]), valid


def hash_ball_feasible(hashes: np.ndarray, radius: float) -> np.ndarray:
    """Conservative intersection test against the canonical descriptor domain.

    The two ordering half-spaces have orthogonal normals. The two diameter
    disks occupy disjoint coordinate pairs. Each gives a lower bound on the
    distance to the valid domain. A rejected ball cannot contain an index hash;
    an accepted ball may still be empty. Bounds are NOT summed across these
    overlapping constraints. This is not a measurement-probability estimate.
    """
    h = np.asarray(hashes, dtype=float).reshape(-1, 4)
    gap = np.maximum(h[:, 0] - h[:, 2], 0)
    total = np.maximum(h[:, 0] + h[:, 2] - 1, 0)
    ordering_d2 = (gap**2 + total**2) / 2
    disk_distance = np.maximum(np.linalg.norm(h.reshape(-1, 2, 2) - .5, axis=2) - np.sqrt(.5), 0)
    disk_d2 = np.sum(disk_distance**2, axis=1)
    return (ordering_d2 <= radius**2 + 1e-12) & (disk_d2 <= radius**2 + 1e-12)


def quad_query_variants(points: np.ndarray, noise_std_m: float, *,
                        radius: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Probe both AB directions and CD orders, plus near-tied diagonals.

    Each hypothesis keeps its own correspondence; colors are never averaged
    across incompatible vertex assignments. Variants are one sampled quad.
    """
    pairs = list(itertools.combinations(range(4), 2))
    lengths = np.array([np.linalg.norm(points[b] - points[a]) for a, b in pairs])
    hashes, orders = [], []
    for (a, b), length in zip(pairs, lengths, strict=True):
        if length < max(lengths.max() - 6 * noise_std_m, 1e-6):
            continue
        remaining = [i for i in range(4) if i not in (a, b)]
        for aa, bb in ((a, b), (b, a)):
            for c, d in (remaining, remaining[::-1]):
                hashes.append(_quad_unit_square_coordinates(points, aa, bb, c, d))
                orders.append([aa, bb, c, d])
    hashes = np.asarray(hashes).reshape(-1, 4)
    orders = np.asarray(orders, dtype=np.int64).reshape(-1, 4)
    if radius is not None:
        keep = hash_ball_feasible(hashes, radius)
        hashes, orders = hashes[keep], orders[keep]
    return hashes, orders
