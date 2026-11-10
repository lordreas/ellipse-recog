"""Quad-only radius retrieval and feature-weighted SE(2) voting.

Point identities are local array indices, never ground-truth correspondences.
Appearance is an arbitrary (N, D) floating-point array, separate from geometry.
"""

from __future__ import annotations

import itertools
import heapq
import math
from dataclasses import dataclass, field
from time import perf_counter
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.ellipse_matcher import _quad_unit_square_coordinates

from ellipse_recog.verification import GeometryVerifier, VerificationConfig
from ellipse_recog.compute_budget import ComputeBudget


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


@dataclass(frozen=True)
class VotingConfig:
    neighbors: int = 5
    min_span_m: float = 0.8
    max_span_m: float = 4.0
    hash_radius: float = 0.08
    position_noise_std_m: float = 0.04
    fit_rms_m: float = 0.16
    translation_bin_m: float = 0.3
    rotation_bin_deg: float = 5.0
    feature_bandwidth: float = 0.08
    symmetry_mode: str = "feasible"
    query_sampling: str = "feasible"
    query_neighbors: int | None = 3
    selection: str = "geometry"
    query_priority: str = "span"
    index_quads_per_point: float | None = None
    selection_radius_m: float | None = None
    selection_feature_scale_m: float = 4.0

    def validate(self) -> None:
        if not 3 <= self.neighbors <= (12 if self.selection == "geometry" else 32):
            raise ValueError("neighbors must be 3–12 for geometry or 3–32 for feature selection")
        for name in ("min_span_m", "max_span_m", "hash_radius", "fit_rms_m",
                     "translation_bin_m", "rotation_bin_deg", "feature_bandwidth",
                     "selection_feature_scale_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_span_m <= self.min_span_m:
            raise ValueError("max_span_m must exceed min_span_m")
        if not 0 < self.rotation_bin_deg <= 180:
            raise ValueError("rotation_bin_deg must be in (0, 180]")
        if not math.isfinite(self.position_noise_std_m) or self.position_noise_std_m < 0:
            raise ValueError("position_noise_std_m must be finite and nonnegative")
        if self.symmetry_mode not in {"all", "feasible"}:
            raise ValueError("symmetry_mode must be all or feasible")
        if self.query_sampling not in {"random", "feasible"}:
            raise ValueError("query_sampling must be random or feasible")
        if self.query_neighbors is not None and not 3 <= self.query_neighbors <= 12:
            raise ValueError("query_neighbors must be between 3 and 12")
        if self.selection not in {"geometry", "joint_distance"}:
            raise ValueError("unknown quad selection rule")
        if self.query_priority not in {"random", "span"}:
            raise ValueError("query_priority must be random or span")
        if self.index_quads_per_point is not None and (not math.isfinite(self.index_quads_per_point) or self.index_quads_per_point <= 0):
            raise ValueError("index_quads_per_point must be finite and positive")
        if self.selection_radius_m is not None and (not math.isfinite(self.selection_radius_m) or self.selection_radius_m <= 0):
            raise ValueError("selection_radius_m must be finite and positive")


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


def local_quad_pool(xy: np.ndarray, config: VotingConfig, *, query: bool = False,
                    features: np.ndarray | None = None) -> np.ndarray:
    """Enumerate unique quads from each point and triples of nearby neighbors.

    Map and query apply the same feature rule, with map-side redundancy.
    No ground truth or map/query point identities enter neighbor selection.
    """
    if len(xy) < 4:
        return np.empty((0, 4), dtype=np.int64)
    requested_neighbors = (config.query_neighbors if query and config.query_neighbors is not None
                           and config.selection == "geometry" else config.neighbors)
    k = min(requested_neighbors, len(xy) - 1)
    _, near = cKDTree(xy).query(xy, k=k + 1)
    # Explicitly remove self: duplicate coordinates can alter KD-tree tie order.
    near = np.array([row[row != i][:k] for i, row in enumerate(near)])
    if config.selection != "geometry":
        if features is None:
            raise ValueError("feature selection requires features")
        _, features = validate_points(xy, features)
    selected_k = min(k, 3 if query else 5) if config.selection == "joint_distance" else k
    combinations = np.array(list(itertools.combinations(range(selected_k), 3)))
    batches = []
    for start in range(0, len(xy), 8192):
        anchors = np.arange(start, min(start + 8192, len(xy)))
        neighbors = near[anchors]
        spatial_d2 = np.sum((xy[neighbors] - xy[anchors, None])**2, axis=2)
        eligible = (np.ones_like(spatial_d2, dtype=bool) if config.selection_radius_m is None
                    else spatial_d2 <= config.selection_radius_m**2)

        def rank(score: np.ndarray) -> np.ndarray:
            order = np.argsort(np.where(eligible, score, np.inf), axis=1, kind="stable")
            return np.take_along_axis(neighbors, order, axis=1)

        if config.selection == "joint_distance":
            distances = np.mean((features[neighbors] - features[anchors, None])**2, axis=2)
            ranked = [rank(spatial_d2 + config.selection_feature_scale_m**2 * distances)]
        else:
            ranked = [neighbors]
        triples = np.concatenate([ranked_near[:, :selected_k][:, combinations] for ranked_near in ranked], axis=1)
        anchor_column = np.broadcast_to(anchors[:, None, None], triples.shape[:2] + (1,))
        tuples = np.sort(np.concatenate([anchor_column, triples], axis=2).reshape(-1, 4), axis=1)
        pts = xy[tuples]
        span = np.sqrt(np.max(np.sum((pts[:, :, None] - pts[:, None, :])**2, axis=3), axis=(1, 2)))
        _, _, valid = canonical_quad_batch(pts)
        if query:
            # No hard diameter-circle rejection at noisy query time. All base
            # hypotheses are checked in radius search and metric SE(2) fitting.
            valid = np.isfinite(pts).all(axis=(1, 2))
        valid &= (span >= config.min_span_m) & (span <= config.max_span_m)
        if config.selection_radius_m is not None:
            # Sorted tuple IDs no longer reveal the anchor, so apply eligibility
            # before sorting by checking the corresponding ranked triples.
            triplet_d2 = np.sum((xy[triples] - xy[anchors, None, None])**2, axis=3)
            valid &= np.all(triplet_d2 <= config.selection_radius_m**2, axis=2).ravel()
        batches.append(tuples[valid])
    return np.unique(np.concatenate(batches), axis=0)


@dataclass
class QuadIndex:
    xy: np.ndarray
    features: np.ndarray
    tuples: np.ndarray
    hashes: np.ndarray
    tree: cKDTree

    @classmethod
    def build(cls, xy: np.ndarray, features: np.ndarray, config: VotingConfig) -> QuadIndex:
        config.validate()
        xy, features = validate_points(xy, features)
        tuples = local_quad_pool(xy, config, features=features)
        if config.index_quads_per_point is not None:
            limit = int(config.index_quads_per_point * len(xy))
            if len(tuples) > limit:
                rows = np.sort(np.random.default_rng(2718).choice(len(tuples), limit, replace=False))
                tuples = tuples[rows]
        hash_parts, order_parts = [], []
        for start in range(0, len(tuples), 8192):
            part = tuples[start:start + 8192]
            hashes, order, valid = canonical_quad_batch(xy[part])
            hash_parts.append(hashes[valid])
            order_parts.append(np.take_along_axis(part, order, axis=1)[valid])
        hashes = np.concatenate(hash_parts) if hash_parts else np.empty((0, 4))
        ordered = np.concatenate(order_parts) if order_parts else np.empty((0, 4), dtype=np.int64)
        return cls(xy, features, ordered, hashes, cKDTree(hashes))


def validate_points(xy: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy, features = np.asarray(xy, dtype=float), np.asarray(features, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("coordinates must have shape (N, 2)")
    if features.ndim != 2 or len(features) != len(xy) or features.shape[1] == 0:
        raise ValueError("features must have shape (N, D), D > 0")
    if not np.isfinite(xy).all() or not np.isfinite(features).all():
        raise ValueError("coordinates and features must be finite")
    return xy, features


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


def sample_query_quads(xy: np.ndarray, config: VotingConfig, budget: int, seed: int,
                       features: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Random prefixes, optionally skipping geometrically impossible lookups.

    Rejection happens before the counted lookup budget. The cost of constructing
    and screening the pool is included in query preparation, not hidden.
    """
    pool = local_quad_pool(xy, config, query=True, features=features)
    pool_size = len(pool)
    ordered = pool[np.random.default_rng(seed).permutation(len(pool))]
    if len(ordered) and config.query_priority != "random":
        pairs = np.array(list(itertools.combinations(range(4), 2)))
        values = xy[ordered]
        quality = np.max(np.sum((values[:, pairs[:, 0]] - values[:, pairs[:, 1]])**2, axis=2), axis=1)
        ordered = ordered[np.argsort(-quality, kind="stable")]
    if config.query_sampling == "random":
        return ordered[:budget], pool_size
    selected = []
    for quad in ordered:
        hashes, _ = quad_query_variants(xy[quad], config.position_noise_std_m, radius=config.hash_radius)
        if len(hashes):
            selected.append(quad)
        if len(selected) == budget:
            break
    return np.asarray(selected, dtype=np.int64).reshape(-1, 4), pool_size


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass
class PoseCluster:
    anchor: np.ndarray
    # One maximum contribution per distinct sampled query quad, per method.
    votes: dict[int, tuple[float, float, np.ndarray, float, np.ndarray, int, int]] = field(default_factory=dict)
    plain_score: float = 0.0
    color_score: float = 0.0

    def add(self, sample: int, weight: float, residual: float, pose: np.ndarray, hypothesis: int = -1) -> None:
        old = self.votes.get(sample)
        if old is None:
            self.votes[sample] = (weight, residual, pose, residual, pose, hypothesis, hypothesis)
            self.plain_score += 1
            self.color_score += weight
        else:
            w, r_color, p_color, r_plain, p_plain, h_color, h_plain = old
            if (weight, -residual) > (w, -r_color):
                self.color_score += weight - w
                w, r_color, p_color = weight, residual, pose
                h_color = hypothesis
            if residual < r_plain:
                r_plain, p_plain = residual, pose
                h_plain = hypothesis
            self.votes[sample] = (w, r_color, p_color, r_plain, p_plain, h_color, h_plain)

    def prediction(self, method: str) -> dict:
        colored = method == "color_qpi"
        weights = np.array([v[0] if colored else 1.0 for v in self.votes.values()])
        poses = np.array([v[2] if colored else v[4] for v in self.votes.values()])
        weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(weights), 1 / len(weights))
        translation = np.sum(poses[:, :2] * weights[:, None], axis=0)
        angle = math.atan2(float(np.sum(np.sin(poses[:, 2]) * weights)),
                           float(np.sum(np.cos(poses[:, 2]) * weights)))
        representative = max(self.votes.values(), key=lambda v: (v[0], -v[1]) if colored else (-v[3],))
        return {"pose": [*translation.tolist(), angle], "support": len(self.votes),
                "hypothesis_id": representative[5 if colored else 6],
                "score": self.color_score if colored else self.plain_score}


class PoseVotes:
    """Fixed-anchor clusters with neighboring-cell search and circular angles."""

    def __init__(self, config: VotingConfig):
        self.config = config
        self.angle_tol = math.radians(config.rotation_bin_deg)
        self.angle_cells = max(1, int(2 * np.pi / self.angle_tol))
        self.angle_width = 2 * np.pi / self.angle_cells
        self.cells: dict[tuple[int, int, int], list[int]] = {}
        self.clusters: list[PoseCluster] = []
        self.neighbor_cells = tuple(itertools.product((-1, 0, 1), repeat=3))

    def _cell(self, pose: np.ndarray) -> tuple[int, int, int]:
        x = math.floor(float(pose[0]) / self.config.translation_bin_m)
        y = math.floor(float(pose[1]) / self.config.translation_bin_m)
        angle = int((pose[2] % (2 * np.pi)) / self.angle_width) % self.angle_cells
        return int(x), int(y), angle

    def add(self, pose: np.ndarray, sample: int, weight: float, residual: float, hypothesis: int = -1) -> None:
        cell = self._cell(pose)
        best, best_distance = None, float("inf")
        px, py, pa = map(float, pose)
        translation2 = self.config.translation_bin_m**2
        for dx, dy, da in self.neighbor_cells:
            key = (cell[0] + dx, cell[1] + dy, (cell[2] + da) % self.angle_cells)
            for idx in self.cells.get(key, ()):
                anchor = self.clusters[idx].anchor
                dt2 = ((px - float(anchor[0]))**2 + (py - float(anchor[1]))**2) / translation2
                dr = abs((pa - float(anchor[2]) + math.pi) % (2 * math.pi) - math.pi) / self.angle_tol
                distance = dt2 + dr * dr
                if dt2 <= 1 and dr <= 1 and distance < best_distance:
                    best, best_distance = idx, distance
        if best is None:
            best = len(self.clusters)
            self.clusters.append(PoseCluster(pose.copy()))
            self.cells.setdefault(cell, []).append(best)
        self.clusters[best].add(sample, weight, residual, pose, hypothesis)

    def best(self, method: str) -> dict | None:
        if not self.clusters:
            return None
        # Color does not change clustering or the baseline's geometric tie break.
        def rank(cluster: PoseCluster) -> tuple[float, float]:
            score = cluster.color_score if method == "color_qpi" else cluster.plain_score
            return score, -min(v[3] for v in cluster.votes.values())
        ordered = heapq.nlargest(2, self.clusters, key=rank)
        result = ordered[0].prediction(method)
        runner_up = rank(ordered[1])[0] if len(ordered) > 1 else 0.0
        result["runner_up_score"] = runner_up
        result["confidence"] = result["score"] - runner_up
        return result


def query_votes(index: QuadIndex, xy: np.ndarray, features: np.ndarray, budgets: tuple[int, ...],
                config: VotingConfig, *, seed: int = 0,
                kernel: FeatureKernel | None = None,
                geometry_verifier: GeometryVerifier | None = None,
                verification: VerificationConfig | None = None, density: float = 1.0,
                map_tree: cKDTree | None = None, only_method: str | None = None,
                early_exit: bool = False, time_budget_s: float | None = None) -> dict[int, dict]:
    """Evaluate common sample prefixes; record first stopping point without censoring curves.

    No ground truth enters this function. Radius lookup is exhaustive. Timing
    separates common geometry from feature scoring; joint cluster update time
    is shared and is not represented as two independent end-to-end runtimes.
    """
    clock = ComputeBudget(time_budget_s)
    if time_budget_s is not None and (only_method is None or not early_exit):
        raise ValueError("timed queries require one method and actual early exit")
    config.validate()
    xy, features = validate_points(xy, features)
    if features.shape[1] != index.features.shape[1]:
        raise ValueError("query and map feature dimensions must match")
    if not budgets or any(b < 1 for b in budgets):
        raise ValueError("budgets must contain positive sample counts")
    if only_method not in {None, "plain_qpi", "color_qpi", "verified_qpi"}:
        raise ValueError("unknown method")
    if only_method == "verified_qpi" and geometry_verifier is None:
        raise ValueError("verified_qpi requires a geometry_verifier")
    kernel = kernel or GaussianFeatureKernel(config.feature_bandwidth)
    started = perf_counter()
    pool, pool_size = sample_query_quads(xy, config, max(budgets), seed, features)
    if geometry_verifier is not None:
        verification, map_tree = geometry_verifier.config, geometry_verifier.tree
    map_tree = map_tree if map_tree is not None else cKDTree(index.xy)
    verifiers = {method: GeometryVerifier(index.xy, xy, density, verification, map_tree=map_tree)
                 for method in ("plain_qpi", "color_qpi") if only_method in {None, method}}
    verified_ids = {method: set() for method in verifiers}
    hypotheses = []
    verification_times = {method: 0.0 for method in verifiers}
    verification_counts = {method: 0 for method in verifiers}
    preparation_s = perf_counter() - started
    votes = PoseVotes(config)
    stats = {"ball_candidates": 0, "candidate_correspondences": 0, "pose_votes": 0,
             "lookup_s": 0.0, "fit_s": 0.0, "feature_s": 0.0, "voting_s": 0.0,
             "verification_s": 0.0, "hash_probes": 0, "query_pool_size": pool_size,
             "prepare_s": preparation_s}
    stopped: dict[str, dict | None] = {method: None for method in verifiers}
    if geometry_verifier is not None and only_method in {None, "verified_qpi"}:
        stopped["verified_qpi"] = None
    output: dict[int, dict] = {}

    def best_for(method: str) -> dict | None:
        if method == "verified_qpi":
            return geometry_verifier.best()
        return verifiers[method].best()

    def snapshot(samples: int) -> dict:
        methods = {method: {"best": best_for(method), "early_stop": stopped[method],
                            "vote_best": votes.best(method) if method != "verified_qpi" else None,
                            "verification_s": verification_times.get(method, stats["verification_s"]),
                            "verification_count": (geometry_verifier.checked if method == "verified_qpi"
                                                   else verification_counts[method])}
                   for method in stopped}
        return {"samples_used": samples, **stats, "search_s": perf_counter() - started - preparation_s,
                "methods": methods, "elapsed_s": clock.elapsed, "timed_out": clock.expired,
                "budget_s": time_budget_s, "overrun_s": clock.overrun}

    samples_processed = 0
    for sample, quad in enumerate(pool, start=1):
        if clock.expired:
            break
        samples_processed = sample
        start = perf_counter()
        hashes, orders = quad_query_variants(xy[quad], config.position_noise_std_m,
                                             radius=config.hash_radius if config.symmetry_mode == "feasible" else None)
        stats["hash_probes"] += len(hashes)
        hits = index.tree.query_ball_point(hashes, config.hash_radius)
        if clock.expired:
            break
        # Canonical variants can hit the same row. Preserve distinct
        # correspondences, but count each retrieved map quad once diagnostically.
        row_indices, source_orders = [], []
        for order, rows in zip(orders, hits, strict=True):
            row_indices.extend(rows)
            source_orders.extend([quad[order]] * len(rows))
        stats["ball_candidates"] += len(set(row_indices))
        stats["candidate_correspondences"] += len(row_indices)
        stats["lookup_s"] += perf_counter() - start
        if row_indices:
            start = perf_counter()
            rows = np.asarray(row_indices)
            source_orders = np.asarray(source_orders)
            source, target = xy[source_orders], index.xy[index.tuples[rows]]
            sc, tc = source.mean(axis=1), target.mean(axis=1)
            s, t = source - sc[:, None], target - tc[:, None]
            angle = np.arctan2(np.sum(s[:, :, 0] * t[:, :, 1] - s[:, :, 1] * t[:, :, 0], axis=1),
                               np.sum(s * t, axis=(1, 2)))
            cosine, sine = np.cos(angle), np.sin(angle)
            rotation = np.stack([cosine, -sine, sine, cosine], axis=1).reshape(-1, 2, 2)
            translation = tc - np.einsum("nij,nj->ni", rotation, sc)
            transformed = np.einsum("nij,nkj->nki", rotation, source) + translation[:, None]
            residual = np.sqrt(np.mean(np.sum((transformed - target)**2, axis=2), axis=1))
            keep = residual <= config.fit_rms_m
            poses = np.column_stack([translation, angle])[keep]
            stats["fit_s"] += perf_counter() - start
            if clock.expired:
                break
            if "verified_qpi" in stopped:
                start = perf_counter()
                geometry_verifier.update(poses, source_orders[keep], index.tuples[rows[keep]],
                                         stop_on_accept=early_exit, budget=clock)
                stats["verification_s"] += perf_counter() - start
            start = perf_counter()
            weights = (kernel(features[source_orders[keep]], index.features[index.tuples[rows[keep]]])
                       if "color_qpi" in stopped else np.ones(len(poses)))
            if weights.shape != (len(poses),) or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
                raise ValueError("feature kernel must return finite weights in [0, 1]")
            stats["feature_s"] += perf_counter() - start
            start = perf_counter()
            if verifiers:
                for pose, weight, rms, qv, mv in zip(poses, weights, residual[keep], source_orders[keep], index.tuples[rows[keep]], strict=True):
                    if clock.expired:
                        break
                    hypothesis_id = len(hypotheses)
                    hypotheses.append((pose, qv, mv))
                    votes.add(pose, sample, float(weight), float(rms), hypothesis_id)
            stats["pose_votes"] += len(poses)
            stats["voting_s"] += perf_counter() - start
        # Voting proposes a representative fitted from exactly four points.
        # Acceptance ALWAYS checks additional points; pose agreement never stops.
        for method, verifier in verifiers.items():
            candidate = votes.best(method)
            if candidate is not None and candidate["hypothesis_id"] not in verified_ids[method]:
                h = candidate["hypothesis_id"]
                verified_ids[method].add(h)
                pose, qv, mv = hypotheses[h]
                start = perf_counter()
                verifier.update(pose[None], qv[None], mv[None], budget=clock)
                verification_times[method] += perf_counter() - start
                verification_counts[method] += 1
        for method in stopped:
            if stopped[method] is None:
                best = (geometry_verifier if method == "verified_qpi" else verifiers[method]).first_accepted
                if best is not None and best["stop_ready"]:
                    stopped[method] = {"samples_used": sample, "prediction": best,
                                       "ball_candidates": stats["ball_candidates"]}
        if sample in budgets:
            output[sample] = snapshot(sample)
        if early_exit and all(stop is not None for stop in stopped.values()):
            break
    for budget in budgets:
        if budget not in output:
            output[budget] = snapshot(samples_processed)
    return output
