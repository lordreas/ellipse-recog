"""Geometry-only hypothesis verification inspired by Astrometry.net.

This is a 2D point-map adaptation, not a reproduction of Astrometry.net's sky
model. Its Bernoulli evidence score is an approximation and is calibrated on
separate queries. In particular, overlapping neighborhoods are not independent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.legacy2d.recognition import estimate_transform
from ellipse_recog.tuplehash.budget import ComputeBudget


@dataclass(frozen=True)
class VerificationConfig:
    radius_m: float = .16
    foreground_match_probability: float = .8
    stop_log_ratio: float = math.log(1e9)
    min_independent_inliers: int = 6
    refine: bool = True

    def validate(self) -> None:
        if not math.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("verification radius must be finite and positive")
        if not 0 < self.foreground_match_probability < 1:
            raise ValueError("foreground match probability must be in (0, 1)")
        if not math.isfinite(self.stop_log_ratio) or self.stop_log_ratio <= 0:
            raise ValueError("stop_log_ratio must be finite and positive")
        if self.min_independent_inliers < 1:
            raise ValueError("min_independent_inliers must be positive")


class GeometryVerifier:
    """Score every retrieved pose using non-seed query points, without colors.

    The four generating query/map vertices are excluded from evidence, and
    repeated assignments to one map point count only once. For uniform Poisson
    clutter, the chance of a neighbor within r is p0 = 1-exp(-rho*pi*r*r).
    Confidence is a foreground/background log likelihood ratio, not a posterior.
    """

    def __init__(self, map_xy: np.ndarray, query_xy: np.ndarray, density: float,
                 config: VerificationConfig | None = None, *, map_tree: cKDTree | None = None):
        self.config = config or VerificationConfig()
        self.config.validate()
        if not math.isfinite(density) or density <= 0:
            raise ValueError("density must be finite and positive")
        self.map_xy, self.query_xy = np.asarray(map_xy), np.asarray(query_xy)
        self.tree = map_tree if map_tree is not None else cKDTree(map_xy)
        self.p0 = float(-np.expm1(-density * np.pi * self.config.radius_m**2))
        if self.p0 >= self.config.foreground_match_probability:
            raise ValueError("verification radius/density makes the background as likely as the foreground")
        self.log_hit = math.log(self.config.foreground_match_probability / self.p0)
        self.log_miss = math.log((1 - self.config.foreground_match_probability) / (1 - self.p0))
        self._best: dict | None = None
        self._best_rank = (-float("inf"), -float("inf"))
        self.first_accepted: dict | None = None
        self.checked = 0

    def update(self, poses: np.ndarray, query_vertices: np.ndarray, map_vertices: np.ndarray,
               *, stop_on_accept: bool = False, budget: ComputeBudget | None = None) -> None:
        if len(poses) == 0 or len(self.query_xy) <= 4:
            return
        batch = 64 if stop_on_accept else 512
        for start in range(0, len(poses), batch):
            if budget is not None and budget.expired:
                return
            p = poses[start:start + batch]
            qv, mv = query_vertices[start:start + batch], map_vertices[start:start + batch]
            c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
            rotations = np.stack([c, -s, s, c], axis=1).reshape(-1, 2, 2)
            transformed = np.einsum("nij,kj->nki", rotations, self.query_xy) + p[:, None, :2]
            distances, nearest = self.tree.query(transformed, k=1)
            allowed = distances <= self.config.radius_m
            allowed[np.arange(len(p))[:, None], qv] = False
            allowed &= ~np.any(nearest[:, :, None] == mv[:, None, :], axis=2)
            # Count unique map assignments in a batch. Most hypotheses are
            # clutter; only the winner and first accepted pose need refinement.
            targets = np.where(allowed, nearest, len(self.map_xy))
            order = np.lexsort((distances, targets), axis=1)
            targets = np.take_along_axis(targets, order, axis=1)
            ordered_distances = np.take_along_axis(distances, order, axis=1)
            unique = (targets != len(self.map_xy))
            unique[:, 1:] &= targets[:, 1:] != targets[:, :-1]
            counts = unique.sum(axis=1)
            trials = len(self.query_xy) - np.array([len(np.unique(vertices)) for vertices in qv])
            scores = counts * self.log_hit + (trials - counts) * self.log_miss
            rms2 = np.sum(np.where(unique, ordered_distances**2, 0), axis=1) / np.maximum(counts, 1)
            rms2[counts == 0] = np.inf
            ready = (scores >= self.config.stop_log_ratio) & (counts >= self.config.min_independent_inliers)
            first = int(np.flatnonzero(ready)[0]) if ready.any() else None
            end = first + 1 if stop_on_accept and first is not None else len(p)
            self.checked += end
            best = int(np.lexsort((rms2[:end], -scores[:end]))[0])
            chosen = {best}
            if self.first_accepted is None and first is not None:
                chosen.add(first)
            for i in sorted(chosen):
                rank = (float(scores[i]), -float(rms2[i]))
                if rank <= self._best_rank and not (ready[i] and self.first_accepted is None):
                    continue
                hits = order[i, unique[i]]
                pose = p[i].copy()
                if self.config.refine and counts[i] >= 3:
                    # Evidence is frozen before fitting verification points.
                    transform = estimate_transform(self.query_xy[hits], self.map_xy[nearest[i, hits]])
                    rotation = np.asarray(transform["rotation"])
                    pose = np.array([*transform["translation_m"], math.atan2(rotation[1, 0], rotation[0, 0])])
                prediction = {"pose": pose.tolist(), "support": int(counts[i]), "score": float(scores[i]),
                              "confidence": float(scores[i]), "runner_up_score": None, "stop_ready": bool(ready[i]),
                              "verification_points": int(trials[i])}
                if budget is not None and budget.expired:
                    return
                if rank > self._best_rank:
                    self._best, self._best_rank = prediction, rank
                if ready[i] and self.first_accepted is None:
                    self.first_accepted = prediction
            if stop_on_accept and self.first_accepted is not None:
                return

    def best(self) -> dict | None:
        return self._best
