"""The contract between the shared matching engine and the demo front-ends (phase of 2026-11-12).

One engine does all matching and all place-recognition logic for every demo: tuples, descriptors, lookup,
votes, groups, pooled fit, count, decision. A front-end only turns sensor data into a :class:`LandmarkSet`
and never adds matching logic of its own. Two tuple variants share one code path:

- ``dim = 3``: 4-point tuples, the 6-number ``frame`` descriptor of ``tuplehash``, pose in 6 DoF;
- ``dim = 2``: 4-point tuples, the ``astrometry`` quad of ``tuplehash``, pose in (x, y, heading).

A pose maps the query frame into the map frame: ``p_map = s * R @ p_query + t`` (``s = 1`` unless a scale
option is on). The engine itself is ``core/engine.py`` (``Engine(map, cfg).localize(query) -> Result``).
The defaults of :class:`EngineConfig` are the frozen values of ``ours_vote`` on Boreas.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(eq=False)
class LandmarkSet:
    """Landmarks of one query, or of one map, in the set's own frame."""
    x: np.ndarray                          # (N, d) float64 positions, d = 2 or 3
    cov: np.ndarray | None = None          # (N, d, d) covariance per landmark; None = unknown (EngineConfig.sigma applies)
    kind: np.ndarray | None = None         # (N,) int class per landmark, -1 = none; never used for retrieval
    scale_sigma: float = 0.0               # relative standard deviation of ONE scale factor common to the whole set
    views: list[np.ndarray] | None = None  # map only: one index array per map view (scan, window, tile); tuples are
                                           # formed inside a view. None = one neighbour rule over all landmarks
    meta: dict[str, Any] = field(default_factory=dict)
    feat: np.ndarray | None = None         # (N, D) unit appearance vector per landmark (CLIP, ...); never used for
                                           # retrieval, only to verify pairs (EngineConfig.extra['feat_min_cos'])

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=np.float64)
        if self.feat is not None and len(self.feat) != len(self.x):
            raise ValueError('feat must have one row per landmark')
        if self.x.ndim != 2 or self.x.shape[1] not in (2, 3):
            raise ValueError('x must be (N, 2) or (N, 3)')
        if self.cov is not None:
            self.cov = np.asarray(self.cov, dtype=np.float64)
            if self.cov.shape != (len(self.x), self.dim, self.dim):
                raise ValueError('cov must be (N, d, d)')

    @property
    def dim(self) -> int:
        return self.x.shape[1]

    def __len__(self) -> int:
        return len(self.x)


@dataclass
class EngineConfig:
    """Every value that may differ between demos. No demo changes the logic, only these values."""
    dim: int = 3
    # tuples: each landmark with every 3 of its `take` nearest landmarks (map: inside a view)
    take: int = 5
    neighborhood_radius: float | None = 25.0
    min_span: float | None = 4.0
    max_span: float | None = 40.0
    query_cap: int = 1024
    order_slack: float = 0.6               # slack of the ordering rule (6 x noise of tuplehash)
    # lookup in descriptor space
    gate: str = 'radius'                   # 'radius': fixed hash_radius | 'covariance': chi-square gate from the covariances
    hash_radius: float = 0.8
    gate_quantile: float = 0.95
    sigma: float = 0.15                    # isotropic standard deviation of a landmark without covariance
    # candidate pose from the 4 pairs
    fit_radius: float = 0.5
    # votes
    vote_weight: str = 'count'             # 'count' | 'agreement' | 'likelihood'
    vote_cell: float = 3.0
    vote_angle_deg: float = 10.0
    vote_dof: str = 'planar'               # 'planar': (x, y, heading), the Boreas rule | 'full': position cell, then
                                           # orientation agreement | 'gravity': (x, y, z, heading)
    groups: int = 8
    # scale (monocular, camera height, plan scale)
    scale: str = 'none'                    # 'none' | 'normalised' (descriptor divided by |AB|) | 'term' (scale term in the covariance)
    vote_scale: bool = False               # scale as one more vote dimension, similarity fit in the groups
    # pooled fit, count, decision
    pool_radii: tuple[float, ...] = (4.0, 0.8, 0.8)
    count_radius: float = 0.8
    final_radius: float = 0.4
    decision: str = 'line'                 # 'line': count >= accept_count + accept_slope * N | 'likelihood' |
                                           # 'nfa': decision without a line (ratio rule and a-contrario bound)
    accept_count: float = 20.0
    accept_slope: float = 0.16
    log_odds_threshold: float = 20.7       # 'likelihood': natural log of 1e9
    extra: dict[str, Any] = field(default_factory=dict)   # new options go here first; promote them once settled


@dataclass(eq=False)
class Result:
    """Answer of the engine for one query. ``R is None`` means "not in map"."""
    R: np.ndarray | None = None            # (d, d)
    t: np.ndarray | None = None            # (d,)
    s: float = 1.0
    cov: np.ndarray | None = None          # covariance of the pose, if the engine computes one
    accepted: bool = False
    score: float = -np.inf                 # margin of the accepted group over its threshold
    count: int = 0                         # matched query landmarks of the best group
    n: int = 0                             # query landmarks
    matches: np.ndarray | None = None      # (K, 2) query index, map index of the best group
    groups: dict[str, np.ndarray] = field(default_factory=dict)   # per group: R, t, s, votes, count (best first)
    votes: dict[str, np.ndarray] = field(default_factory=dict)    # per candidate: t, rotation, weight, group (for the vote cloud)
    stats: dict[str, float] = field(default_factory=dict)         # tuples, probes, candidates, fits
    timing: dict[str, float] = field(default_factory=dict)        # seconds per stage
