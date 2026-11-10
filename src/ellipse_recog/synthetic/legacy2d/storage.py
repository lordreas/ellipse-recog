from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ellipse_recog.synthetic.legacy2d.config import SCHEMA_VERSION


POINT_SCHEMA = pa.schema(
    [
        pa.field("point_id", pa.uint64()),
        pa.field("x", pa.float32()),
        pa.field("y", pa.float32()),
        pa.field("radius", pa.float32()),
        pa.field("r", pa.uint8()),
        pa.field("g", pa.uint8()),
        pa.field("b", pa.uint8()),
        pa.field("tile_x", pa.int32()),
        pa.field("tile_y", pa.int32()),
    ]
)

QUERY_SCHEMA = pa.schema(
    [
        pa.field("query_id", pa.int32()),
        pa.field("source_point_id", pa.uint64()),
        pa.field("x", pa.float32()),
        pa.field("y", pa.float32()),
        pa.field("radius", pa.float32()),
        pa.field("r", pa.uint8()),
        pa.field("g", pa.uint8()),
        pa.field("b", pa.uint8()),
    ]
)

POINT_COLUMNS = [field.name for field in POINT_SCHEMA]
QUERY_COLUMNS = [field.name for field in QUERY_SCHEMA]


def prepare_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite and any(path.iterdir()):
            raise FileExistsError(f"{path} already exists and is not empty; pass overwrite=True")
        if overwrite:
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def point_tile_path(dataset_dir: Path, tile_x: int, tile_y: int) -> Path:
    return dataset_dir / "points" / f"tile_x_{tile_x:06d}_tile_y_{tile_y:06d}.parquet"


def query_points_path(query_dir: Path) -> Path:
    return query_dir / "queries.parquet"


def metadata_path(dataset_dir: Path) -> Path:
    return dataset_dir / "metadata.json"


def empty_table(schema: pa.Schema) -> pa.Table:
    arrays = [pa.array([], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", use_dictionary=True)


def read_map_metadata(dataset_dir: Path) -> dict[str, Any]:
    metadata = read_json(metadata_path(dataset_dir))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported map schema version: {metadata.get('schema_version')}")
    return metadata


def read_query_metadata(query_dir: Path) -> dict[str, Any]:
    metadata = read_json(metadata_path(query_dir))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported query schema version: {metadata.get('schema_version')}")
    return metadata


def list_tile_paths(dataset_dir: Path, metadata: dict[str, Any] | None = None) -> list[Path]:
    metadata = metadata or read_map_metadata(dataset_dir)
    return [dataset_dir / tile["path"] for tile in metadata.get("tiles", [])]


def read_all_points(dataset_dir: Path) -> pa.Table:
    paths = list_tile_paths(dataset_dir)
    if not paths:
        return empty_table(POINT_SCHEMA)
    return pq.read_table(paths, schema=POINT_SCHEMA)


def read_query_points(query_dir: Path, query_id: int | None = None) -> pa.Table:
    path = query_points_path(query_dir)
    if not path.exists():
        return empty_table(QUERY_SCHEMA)
    table = pq.read_table(path, schema=QUERY_SCHEMA)
    if query_id is None or table.num_rows == 0:
        return table
    ids = column_numpy(table, "query_id")
    return table.filter(pa.array(ids == query_id))


def column_numpy(table: pa.Table, name: str) -> np.ndarray:
    return table[name].combine_chunks().to_numpy(zero_copy_only=False)


def tile_range_for_circle(
    center_x: float,
    center_y: float,
    radius_m: float,
    *,
    width_m: float,
    height_m: float,
    tile_size_m: float,
) -> tuple[range, range]:
    max_tile_x = max(0, math.ceil(width_m / tile_size_m) - 1)
    max_tile_y = max(0, math.ceil(height_m / tile_size_m) - 1)
    min_tx = max(0, int(math.floor((center_x - radius_m) / tile_size_m)))
    max_tx = min(max_tile_x, int(math.floor((center_x + radius_m) / tile_size_m)))
    min_ty = max(0, int(math.floor((center_y - radius_m) / tile_size_m)))
    max_ty = min(max_tile_y, int(math.floor((center_y + radius_m) / tile_size_m)))
    return range(min_tx, max_tx + 1), range(min_ty, max_ty + 1)


def read_tiles(dataset_dir: Path, tile_xs: Iterable[int], tile_ys: Iterable[int]) -> pa.Table:
    paths: list[Path] = []
    for tile_x in tile_xs:
        for tile_y in tile_ys:
            path = point_tile_path(dataset_dir, tile_x, tile_y)
            if path.exists():
                paths.append(path)
    if not paths:
        return empty_table(POINT_SCHEMA)
    return pq.read_table(paths, schema=POINT_SCHEMA)


def read_circular_crop(
    dataset_dir: Path,
    center_x: float,
    center_y: float,
    radius_m: float,
    metadata: dict[str, Any] | None = None,
) -> pa.Table:
    metadata = metadata or read_map_metadata(dataset_dir)
    config = metadata["config"]
    tile_xs, tile_ys = tile_range_for_circle(
        center_x,
        center_y,
        radius_m,
        width_m=float(config["width_m"]),
        height_m=float(config["height_m"]),
        tile_size_m=float(config["tile_size_m"]),
    )
    candidates = read_tiles(dataset_dir, tile_xs, tile_ys)
    if candidates.num_rows == 0:
        return candidates
    x = column_numpy(candidates, "x")
    y = column_numpy(candidates, "y")
    mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius_m**2
    return candidates.filter(pa.array(mask))


def read_map_sample(dataset_dir: Path, max_points: int = 100_000, seed: int = 0) -> pa.Table:
    metadata = read_map_metadata(dataset_dir)
    total = int(metadata.get("count", 0))
    if total <= max_points:
        return read_all_points(dataset_dir)

    rng = np.random.default_rng(seed)
    sampled_tables: list[pa.Table] = []
    for tile in metadata.get("tiles", []):
        tile_count = int(tile["count"])
        if tile_count == 0:
            continue
        target = int(round(max_points * tile_count / total))
        if target == 0 and rng.random() < max_points / total:
            target = 1
        if target == 0:
            continue

        table = pq.read_table(dataset_dir / tile["path"], schema=POINT_SCHEMA)
        if target < table.num_rows:
            indices = np.sort(rng.choice(table.num_rows, size=target, replace=False))
            table = table.take(pa.array(indices, type=pa.int64()))
        sampled_tables.append(table)

    if not sampled_tables:
        return empty_table(POINT_SCHEMA)
    return pa.concat_tables(sampled_tables)


def point_table_from_arrays(
    *,
    point_id: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    radius: np.ndarray,
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    tile_x: np.ndarray,
    tile_y: np.ndarray,
) -> pa.Table:
    return pa.Table.from_pydict(
        {
            "point_id": point_id,
            "x": x,
            "y": y,
            "radius": radius,
            "r": r,
            "g": g,
            "b": b,
            "tile_x": tile_x,
            "tile_y": tile_y,
        },
        schema=POINT_SCHEMA,
    )


def query_table_from_arrays(
    *,
    query_id: np.ndarray,
    source_point_id: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    radius: np.ndarray,
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
) -> pa.Table:
    return pa.Table.from_pydict(
        {
            "query_id": query_id,
            "source_point_id": source_point_id,
            "x": x,
            "y": y,
            "radius": radius,
            "r": r,
            "g": g,
            "b": b,
        },
        schema=QUERY_SCHEMA,
    )
