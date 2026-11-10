from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.legacy2d.config import RecognitionConfig
from ellipse_recog.synthetic.legacy2d.ellipse_matcher import HashingError, TupleHash, compute_tuple_hash
from ellipse_recog.synthetic.legacy2d.indexing import LoadedIndex, load_index
from ellipse_recog.synthetic.legacy2d.storage import (
    column_numpy,
    read_all_points,
    read_json,
    read_map_metadata,
    read_query_metadata,
    read_query_points,
    write_json,
)
from ellipse_recog.synthetic.legacy2d.timing import timed


@dataclass(frozen=True)
class RecognitionContext:
    """Loaded state shared across one or more query recognition calls."""

    dataset_dir: Path
    index_dir: Path
    query_dir: Path | None
    index: LoadedIndex
    map_xy: np.ndarray
    map_point_ids: np.ndarray
    map_tree: cKDTree


def recognize_query(
    dataset_dir: Path,
    index_dir: Path,
    query_dir: Path,
    *,
    query_id: int = 0,
    config: RecognitionConfig | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Recognize one query against a tuple index and optionally write JSON."""

    with timed("recognize query"):
        config = config or RecognitionConfig()
        config.validate()
        context = load_recognition_context(dataset_dir, index_dir, query_dir, config)

        with timed("read query"):
            query_table = read_query_points(query_dir, query_id=query_id)
            query_xy = np.column_stack([column_numpy(query_table, "x"), column_numpy(query_table, "y")]).astype(
                np.float64
            )
        result = recognize_query_xy(context, query_id=query_id, query_xy=query_xy, config=config)
        if out_path is not None:
            _write_recognition_result(out_path, result)
        return result


def load_recognition_context(
    dataset_dir: Path,
    index_dir: Path,
    query_dir: Path | None,
    config: RecognitionConfig,
) -> RecognitionContext:
    """Load index and map consensus data shared by recognition calls."""

    with timed("load recognition context"):
        config.validate()
        index = load_index(index_dir)
        _validate_index_compatibility(index.metadata, config)
        with timed("validate metadata"):
            map_metadata = read_map_metadata(dataset_dir)
            _validate_source_map(index.metadata, map_metadata, "index")
            if query_dir is not None:
                query_metadata = read_query_metadata(query_dir)
                _validate_source_map(query_metadata, map_metadata, "query set")
        with timed("read map for consensus"):
            map_table = read_all_points(dataset_dir)
            map_xy = np.column_stack([column_numpy(map_table, "x"), column_numpy(map_table, "y")]).astype(np.float64)
            map_point_ids = column_numpy(map_table, "point_id").astype(np.uint64)
        with timed("build map kd-tree"):
            map_tree = cKDTree(map_xy)
        return RecognitionContext(
            dataset_dir=dataset_dir,
            index_dir=index_dir,
            query_dir=query_dir,
            index=index,
            map_xy=map_xy,
            map_point_ids=map_point_ids,
            map_tree=map_tree,
        )


def load_static_recognition_context(
    dataset_dir: Path,
    index_dir: Path,
    config: RecognitionConfig,
) -> RecognitionContext:
    """Load recognition state for dynamic in-memory queries."""

    return load_recognition_context(dataset_dir, index_dir, None, config)


def recognize_query_xy(
    context: RecognitionContext,
    *,
    query_id: int,
    query_xy: np.ndarray,
    config: RecognitionConfig,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Recognize an already-loaded query point array against a loaded context."""

    with timed("recognize query xy"):
        config.validate()
        query_xy = np.asarray(query_xy, dtype=np.float64)
        if len(query_xy) < config.tuple_size:
            raise ValueError(f"query {query_id} has too few points for {config.hash_kind}")

        rng = np.random.default_rng(config.seed)
        with timed("sample query tuples"):
            query_tuples = sample_query_tuples(query_xy, config, rng)
        best: dict[str, Any] | None = None
        candidates_log: list[dict[str, Any]] = []
        tested = 0
        with timed("test query candidates"):
            for query_indices in query_tuples:
                try:
                    query_hash = compute_tuple_hash(
                        query_xy[query_indices],
                        scale_invariant=config.scale_invariant,
                        max_tuple_span_m=config.max_tuple_span_m,
                    )
                except HashingError:
                    continue
                ordered_query_indices = query_indices[query_hash.ordered_indices]
                ordered_query_xy = query_xy[ordered_query_indices]
                with timed("kd-tree lookup"):
                    candidates = _nearest_index_rows(context.index, query_hash, config.index_neighbors)
                for distance, row_idx in candidates:
                    map_tuple_xy = context.index.tuple_xy[row_idx]
                    with timed("estimate transform"):
                        transform = estimate_transform(ordered_query_xy, map_tuple_xy, model=config.transform_model)
                    with timed("score consensus"):
                        transformed = apply_transform(query_xy, transform)
                        neighbor_distance, neighbor_index = context.map_tree.query(transformed, k=1)
                        inliers = neighbor_distance <= config.ransac_inlier_threshold_m
                        score = int(np.count_nonzero(inliers))
                    tested += 1
                    candidate = {
                        "candidate_id": tested - 1,
                        "query_tuple_indices": ordered_query_indices.astype(int).tolist(),
                        "query_tuple_xy": ordered_query_xy.astype(float).tolist(),
                        "query_raw_hash": query_hash.raw_hash.astype(float).tolist(),
                        "query_normalized_hash": query_hash.normalized_hash.astype(float).tolist(),
                        "index_row": int(row_idx),
                        "index_point_ids": context.index.point_ids[row_idx],
                        "index_tuple_xy": map_tuple_xy.astype(float).tolist(),
                        "index_raw_hash": context.index.table["raw_hash"][row_idx].as_py(),
                        "index_normalized_hash": context.index.table["normalized_hash"][row_idx].as_py(),
                        "hash_distance": float(distance),
                        "inlier_count": score,
                        "inlier_fraction": float(score / len(query_xy)),
                        "transform": transform,
                    }
                    if include_diagnostics:
                        candidate.update(
                            _candidate_diagnostics(
                                transformed,
                                neighbor_index,
                                neighbor_distance,
                                inliers,
                                ordered_query_indices,
                                ordered_query_xy,
                                context,
                                row_idx,
                            )
                        )
                    candidates_log.append(candidate)
                    if best is None or score > best["inlier_count"] or (
                        score == best["inlier_count"] and float(distance) < best["hash_distance"]
                    ):
                        best = candidate

        success_min_inliers = max(config.tuple_size, int(np.ceil(config.success_inlier_fraction * len(query_xy))))
        for candidate in candidates_log:
            candidate["successful"] = candidate["inlier_count"] >= success_min_inliers
        if best is not None:
            best = dict(best)
            best["successful"] = best["inlier_count"] >= success_min_inliers

        return {
            "kind": "recognition_result",
            "query_id": int(query_id),
            "source_dataset": str(context.dataset_dir),
            "source_index": str(context.index_dir),
            "source_queries": str(context.query_dir) if context.query_dir is not None else None,
            "config": config.to_json(),
            "tested_candidates": int(tested),
            "success_min_inliers": int(success_min_inliers),
            "successful_candidates": int(sum(1 for candidate in candidates_log if candidate["successful"])),
            "candidates": candidates_log,
            "best": best,
        }


def _candidate_diagnostics(
    transformed_query_xy: np.ndarray,
    nearest_map_indices: np.ndarray,
    nearest_map_distances_m: np.ndarray,
    inlier_mask: np.ndarray,
    ordered_query_indices: np.ndarray,
    ordered_query_xy: np.ndarray,
    context: RecognitionContext,
    index_row: int,
) -> dict[str, Any]:
    nearest_map_indices = np.asarray(nearest_map_indices, dtype=np.int64)
    nearest_map_distances_m = np.asarray(nearest_map_distances_m, dtype=np.float64)
    inlier_mask = np.asarray(inlier_mask, dtype=bool)
    matched_tuple_vertices: list[dict[str, Any]] = []
    map_tuple_xy = context.index.tuple_xy[index_row]
    map_tuple_ids = context.index.point_ids[index_row]
    for local_rank, (query_index, query_point, map_point, map_point_id) in enumerate(
        zip(ordered_query_indices, ordered_query_xy, map_tuple_xy, map_tuple_ids, strict=True)
    ):
        matched_tuple_vertices.append(
            {
                "rank": int(local_rank),
                "query_index": int(query_index),
                "query_xy": np.asarray(query_point, dtype=np.float64).astype(float).tolist(),
                "map_point_id": int(map_point_id),
                "map_xy": np.asarray(map_point, dtype=np.float64).astype(float).tolist(),
            }
        )
    return {
        "transformed_query_xy": np.asarray(transformed_query_xy, dtype=np.float64).astype(float).tolist(),
        "nearest_map_point_ids": context.map_point_ids[nearest_map_indices].astype(int).tolist(),
        "nearest_map_distances_m": nearest_map_distances_m.astype(float).tolist(),
        "inlier_mask": inlier_mask.astype(bool).tolist(),
        "inlier_query_indices": np.flatnonzero(inlier_mask).astype(int).tolist(),
        "matched_tuple_vertices": matched_tuple_vertices,
    }


def _write_recognition_result(out_path: Path, result: dict[str, Any]) -> None:
    with timed("write prediction json"):
        existing = read_json(out_path) if out_path.exists() else {"kind": "recognition_results", "results": []}
        existing["results"] = [
            record for record in existing.get("results", []) if record.get("query_id") != result["query_id"]
        ]
        existing["results"].append(result)
        write_json(out_path, existing)


def sample_query_tuples(
    query_xy: np.ndarray,
    config: RecognitionConfig,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Sample local query tuples that satisfy the configured span window."""

    if len(query_xy) < config.tuple_size:
        return []
    tuples: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    max_attempts = config.query_tuple_samples * 100
    while len(tuples) < config.query_tuple_samples and attempts < max_attempts:
        attempts += 1
        indices = rng.choice(len(query_xy), size=config.tuple_size, replace=False).astype(np.int64)
        span = _tuple_span(query_xy[indices])
        if not config.min_tuple_span_m <= span <= config.max_tuple_span_m:
            continue
        key = tuple(sorted(int(idx) for idx in indices))
        if key in seen:
            continue
        seen.add(key)
        tuples.append(indices)
    return tuples


def estimate_transform(source_xy: np.ndarray, target_xy: np.ndarray, *, model: str = "se2") -> dict[str, Any]:
    """Estimate an SE2 or Sim2 transform from source points to target points."""

    source = np.asarray(source_xy, dtype=np.float64)
    target = np.asarray(target_xy, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source_xy and target_xy must both have shape (N, 2)")
    if len(source) < 2:
        raise ValueError("at least two points are required")

    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)
    source_centered = source - source_centroid
    target_centered = target - target_centroid
    covariance = source_centered.T @ target_centered
    u_mat, singular_values, vt_mat = np.linalg.svd(covariance)
    rotation = vt_mat.T @ u_mat.T
    orientation = 1.0
    if np.linalg.det(rotation) < 0:
        orientation = -1.0
        vt_mat[-1, :] *= -1.0
        rotation = vt_mat.T @ u_mat.T

    if model == "sim2":
        denominator = float(np.sum(source_centered**2))
        # The reflection correction must also enter Umeyama's scale estimate.
        scale = float((singular_values[0] + orientation * singular_values[1]) / denominator) if denominator > 0 else 1.0
    elif model == "se2":
        scale = 1.0
    else:
        raise ValueError("model must be 'se2' or 'sim2'")

    translation = target_centroid - scale * (rotation @ source_centroid)
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = scale * rotation
    matrix[:2, 2] = translation
    return {
        "model": model,
        "scale": scale,
        "rotation": rotation.tolist(),
        "translation_m": translation.tolist(),
        "matrix": matrix.tolist(),
    }


def apply_transform(points_xy: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    """Apply a transform dictionary returned by estimate_transform."""

    matrix = np.asarray(transform["matrix"], dtype=np.float64)
    points = np.asarray(points_xy, dtype=np.float64)
    homogeneous = np.column_stack([points, np.ones(len(points), dtype=np.float64)])
    transformed = homogeneous @ matrix.T
    return transformed[:, :2]


def _nearest_index_rows(index: LoadedIndex, query_hash: TupleHash, neighbors: int) -> list[tuple[float, int]]:
    if index.table.num_rows == 0:
        return []
    k = min(neighbors, index.table.num_rows)
    distances, row_indices = index.tree.query(query_hash.normalized_hash, k=k)
    distances = np.atleast_1d(distances)
    row_indices = np.atleast_1d(row_indices)
    return [(float(distance), int(row_idx)) for distance, row_idx in zip(distances, row_indices, strict=True)]


def _validate_index_compatibility(index_metadata: dict[str, Any], config: RecognitionConfig) -> None:
    index_kind = index_metadata.get("hash_kind")
    index_scale_invariant = bool(index_metadata.get("scale_invariant", False))
    if index_kind != config.hash_kind:
        raise ValueError(f"recognition hash_kind={config.hash_kind!r} does not match index hash_kind={index_kind!r}")
    if config.hash_kind == "ellipse5" and index_scale_invariant != config.scale_invariant:
        raise ValueError(
            "recognition scale_invariant="
            f"{config.scale_invariant} does not match index scale_invariant={index_scale_invariant}"
        )


def _validate_source_map(metadata: dict[str, Any], map_metadata: dict[str, Any], label: str) -> None:
    source = metadata.get("source_map_id")
    target = map_metadata.get("map_id")
    if source is not None and target is not None and source != target:
        raise ValueError(f"{label} source_map_id={source!r} does not match dataset map_id={target!r}")


def _tuple_span(points: np.ndarray) -> float:
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    return float(np.max(distances))
