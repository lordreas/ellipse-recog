from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.legacy2d.config import SCHEMA_VERSION, IndexConfig
from ellipse_recog.synthetic.legacy2d.ellipse_matcher import ELLIPSE_HASH_CANONICALIZATION, HashingError, compute_tuple_hash
from ellipse_recog.synthetic.legacy2d.storage import (
    column_numpy,
    metadata_path,
    prepare_output_dir,
    read_all_points,
    read_json,
    read_map_metadata,
    write_json,
)
from ellipse_recog.synthetic.legacy2d.timing import timed


INDEX_FILENAME = "tuples.parquet"


@dataclass(frozen=True)
class LoadedIndex:
    """Index table plus an in-memory KD-tree over normalized hashes."""

    index_dir: Path
    metadata: dict[str, Any]
    table: pa.Table
    normalized_hashes: np.ndarray
    tree: cKDTree
    point_ids: list[list[int]]
    tuple_xy: list[np.ndarray]


def build_index(
    dataset_dir: Path,
    out_dir: Path,
    config: IndexConfig,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build a sampled tuple index from a ground-truth map."""

    with timed("build index"):
        config.validate()
        with timed("read map"):
            map_metadata = read_map_metadata(dataset_dir)
            points = read_all_points(dataset_dir)
            coords = np.column_stack([column_numpy(points, "x"), column_numpy(points, "y")]).astype(np.float64)
            point_ids = column_numpy(points, "point_id").astype(np.uint64)
        with timed("prepare output"):
            prepare_output_dir(out_dir, overwrite=overwrite)

        with timed("sample and hash valid index tuples"):
            rows, sampled_count = _sample_valid_index_rows(coords, point_ids, config)
        with timed("write index parquet"):
            table = _index_table_from_rows(rows)
            pq.write_table(table, out_dir / INDEX_FILENAME, compression="zstd", use_dictionary=True)

        with timed("write index metadata"):
            valid_appearances = _valid_appearances_from_rows(rows, point_ids, len(coords))
            metadata = {
                "kind": "tuple_index",
                "schema_version": SCHEMA_VERSION,
                "source_dataset": str(dataset_dir),
                "source_map_id": map_metadata.get("map_id"),
                "hash_kind": config.hash_kind,
                "tuple_size": config.tuple_size,
                "scale_invariant": bool(config.ellipse.scale_invariant) if config.hash_kind == "ellipse5" else True,
                "hash_dimensions": config.hash_dimensions,
                "hash_canonicalization": (
                    ELLIPSE_HASH_CANONICALIZATION
                    if config.hash_kind == "ellipse5"
                    else "astrometry_quad_canonical"
                ),
                "diagnostic_columns": ["focal_distance_m"] if config.hash_kind == "ellipse5" else [],
                "count": int(table.num_rows),
                "storage": {"format": "single_parquet", "compression": "zstd", "path": INDEX_FILENAME},
                "coverage": {
                    "requested_gamma": float(config.gamma),
                    "sampled_tuple_candidates": int(sampled_count),
                    "valid_mean_appearances": float(valid_appearances.mean()) if len(valid_appearances) else 0.0,
                    "valid_min_appearances": int(valid_appearances.min()) if len(valid_appearances) else 0,
                    "valid_uncovered_points": int(np.count_nonzero(valid_appearances == 0)),
                    "valid_unique_covered_points": int(np.count_nonzero(valid_appearances > 0)),
                },
                "config": config.to_json(),
            }
            write_json(metadata_path(out_dir), metadata)
        return metadata


def load_index(index_dir: Path) -> LoadedIndex:
    """Load index Parquet data and rebuild the normalized-hash KD-tree."""

    with timed("load index"):
        metadata = read_json(metadata_path(index_dir))
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported index schema version: {metadata.get('schema_version')}")
        with timed("read index parquet"):
            table = pq.read_table(index_dir / metadata["storage"]["path"])
        with timed("rebuild index kd-tree"):
            normalized_hashes = np.asarray(table["normalized_hash"].to_pylist(), dtype=np.float32)
            if normalized_hashes.ndim == 1:
                normalized_hashes = normalized_hashes.reshape(0, len(metadata["hash_dimensions"]))
            tree = (
                cKDTree(normalized_hashes)
                if len(normalized_hashes)
                else cKDTree(np.zeros((1, len(metadata["hash_dimensions"]))))
            )
        with timed("decode index tuples"):
            tuple_x = table["tuple_x"].to_pylist()
            tuple_y = table["tuple_y"].to_pylist()
            tuple_xy = [np.column_stack([x, y]).astype(np.float64) for x, y in zip(tuple_x, tuple_y, strict=True)]
            point_ids = [[int(value) for value in values] for values in table["point_ids"].to_pylist()]
        return LoadedIndex(
            index_dir=index_dir,
            metadata=metadata,
            table=table,
            normalized_hashes=normalized_hashes,
            tree=tree,
            point_ids=point_ids,
            tuple_xy=tuple_xy,
        )


def sample_index_tuples(coords: np.ndarray, config: IndexConfig) -> list[np.ndarray]:
    """Sample local map tuples while favoring points with low coverage."""

    if len(coords) < config.tuple_size:
        return []
    rng = np.random.default_rng(config.seed)
    tree = cKDTree(coords)
    target_tuple_count = int(math.ceil(config.gamma * len(coords) / config.tuple_size))
    appearances = np.zeros(len(coords), dtype=np.int32)
    tuples: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    shuffled = rng.permutation(len(coords))
    cursor = 0
    failed_coverage_passes = 0

    # An impossible budget (isolated points, span bounds, or fewer unique tuples
    # than requested) used to keep the first part of this condition true forever.
    max_stalled_attempts = max(len(coords), config.max_sample_attempts)
    while failed_coverage_passes < max_stalled_attempts and (
        len(tuples) < target_tuple_count or (config.ensure_coverage and np.any(appearances == 0))
    ):
        if config.ensure_coverage and np.any(appearances == 0):
            while cursor < len(shuffled) and appearances[shuffled[cursor]] > 0:
                cursor += 1
            if cursor < len(shuffled):
                anchor = int(shuffled[cursor])
                cursor += 1
            else:
                uncovered = np.flatnonzero(appearances == 0)
                anchor = int(rng.choice(uncovered))
        else:
            anchor = int(rng.integers(0, len(coords)))

        sampled = _sample_tuple_around_anchor(coords, tree, appearances, anchor, config, rng)
        if sampled is None:
            failed_coverage_passes += 1
            if len(tuples) >= target_tuple_count:
                break
            continue
        key = tuple(sorted(int(idx) for idx in sampled))
        if key in seen:
            failed_coverage_passes += 1
            if len(tuples) >= target_tuple_count and not np.any(appearances == 0):
                break
            continue

        seen.add(key)
        tuples.append(sampled)
        appearances[sampled] += 1
        failed_coverage_passes = 0

    return tuples


def _sample_valid_index_rows(
    coords: np.ndarray,
    point_ids: np.ndarray,
    config: IndexConfig,
) -> tuple[list[dict[str, Any]], int]:
    target_appearances = int(math.ceil(config.gamma * len(coords)))
    valid_appearances = np.zeros(len(coords), dtype=np.int32)
    point_id_to_row = {int(point_id): idx for idx, point_id in enumerate(point_ids)}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    sampled_count = 0

    for round_idx in range(config.max_sampling_rounds):
        round_config = IndexConfig(
            hash_kind=config.hash_kind,
            gamma=config.gamma,
            min_tuple_span_m=config.min_tuple_span_m,
            max_tuple_span_m=config.max_tuple_span_m,
            seed=config.seed + round_idx,
            ensure_coverage=config.ensure_coverage,
            max_sample_attempts=config.max_sample_attempts,
            max_sampling_rounds=config.max_sampling_rounds,
            ellipse=config.ellipse,
        )
        sampled = sample_index_tuples(coords, round_config)
        sampled_count += len(sampled)
        batch_rows = _hash_sampled_tuples(coords, point_ids, sampled, config, start_tuple_id=len(rows), seen=seen)
        rows.extend(batch_rows)
        for row in batch_rows:
            for point_id in row["point_ids"]:
                valid_appearances[point_id_to_row[int(point_id)]] += 1
        enough_appearances = int(valid_appearances.sum()) >= target_appearances
        enough_coverage = not config.ensure_coverage or not np.any(valid_appearances == 0)
        if enough_appearances and enough_coverage:
            break
    return rows, sampled_count


def _sample_tuple_around_anchor(
    coords: np.ndarray,
    tree: cKDTree,
    appearances: np.ndarray,
    anchor: int,
    config: IndexConfig,
    rng: np.random.Generator,
) -> np.ndarray | None:
    candidates = np.asarray(tree.query_ball_point(coords[anchor], config.max_tuple_span_m), dtype=np.int64)
    candidates = candidates[candidates != anchor]
    if len(candidates) < config.tuple_size - 1:
        return None

    undercovered = candidates[appearances[candidates] == 0]
    primary = undercovered if len(undercovered) >= config.tuple_size - 1 else candidates
    for _ in range(config.max_sample_attempts):
        selected = rng.choice(primary, size=config.tuple_size - 1, replace=False)
        indices = np.concatenate(([anchor], selected)).astype(np.int64)
        span = _tuple_span(coords[indices])
        if config.min_tuple_span_m <= span <= config.max_tuple_span_m:
            return indices

    if primary is not candidates:
        for _ in range(config.max_sample_attempts):
            selected = rng.choice(candidates, size=config.tuple_size - 1, replace=False)
            indices = np.concatenate(([anchor], selected)).astype(np.int64)
            span = _tuple_span(coords[indices])
            if config.min_tuple_span_m <= span <= config.max_tuple_span_m:
                return indices
    return None


def _hash_sampled_tuples(
    coords: np.ndarray,
    point_ids: np.ndarray,
    sampled_tuples: list[np.ndarray],
    config: IndexConfig,
    *,
    start_tuple_id: int = 0,
    seen: set[tuple[int, ...]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen = seen if seen is not None else set()
    for indices in sampled_tuples:
        key = tuple(sorted(int(point_id) for point_id in point_ids[indices]))
        if key in seen:
            continue
        try:
            result = compute_tuple_hash(
                coords[indices],
                scale_invariant=config.ellipse.scale_invariant,
                max_tuple_span_m=config.max_tuple_span_m,
            )
        except HashingError:
            continue
        seen.add(key)
        ordered_indices = indices[result.ordered_indices]
        ordered_xy = coords[ordered_indices]
        rows.append(
            {
                "tuple_id": start_tuple_id + len(rows),
                "point_ids": [int(point_id) for point_id in point_ids[ordered_indices]],
                "tuple_x": ordered_xy[:, 0].astype(np.float32).tolist(),
                "tuple_y": ordered_xy[:, 1].astype(np.float32).tolist(),
                "raw_hash": result.raw_hash.astype(np.float32).tolist(),
                "normalized_hash": result.normalized_hash.astype(np.float32).tolist(),
                "focal_distance_m": float(result.diagnostics.get("focal_distance_m", np.nan)),
            }
        )
    return rows


def _valid_appearances_from_rows(rows: list[dict[str, Any]], point_ids: np.ndarray, point_count: int) -> np.ndarray:
    point_id_to_row = {int(point_id): idx for idx, point_id in enumerate(point_ids)}
    appearances = np.zeros(point_count, dtype=np.int32)
    for row in rows:
        for point_id in row["point_ids"]:
            appearances[point_id_to_row[int(point_id)]] += 1
    return appearances


def _index_table_from_rows(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pydict(
        {
            "tuple_id": [row["tuple_id"] for row in rows],
            "point_ids": [row["point_ids"] for row in rows],
            "tuple_x": [row["tuple_x"] for row in rows],
            "tuple_y": [row["tuple_y"] for row in rows],
            "raw_hash": [row["raw_hash"] for row in rows],
            "normalized_hash": [row["normalized_hash"] for row in rows],
            "focal_distance_m": [row["focal_distance_m"] for row in rows],
        },
        schema=pa.schema(
            [
                pa.field("tuple_id", pa.int64()),
                pa.field("point_ids", pa.list_(pa.uint64())),
                pa.field("tuple_x", pa.list_(pa.float32())),
                pa.field("tuple_y", pa.list_(pa.float32())),
                pa.field("raw_hash", pa.list_(pa.float32())),
                pa.field("normalized_hash", pa.list_(pa.float32())),
                pa.field("focal_distance_m", pa.float32()),
            ]
        ),
    )


def _tuple_span(points: np.ndarray) -> float:
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    return float(np.max(distances))
