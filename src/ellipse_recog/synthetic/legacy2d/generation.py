from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ellipse_recog.synthetic.legacy2d.config import SCHEMA_VERSION, MapConfig
from ellipse_recog.synthetic.legacy2d.storage import (
    metadata_path,
    point_table_from_arrays,
    point_tile_path,
    prepare_output_dir,
    write_json,
    write_parquet,
)
from ellipse_recog.synthetic.legacy2d.timing import timed


def generate_ground_truth_map(
    out_dir: Path,
    config: MapConfig | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate and persist a tiled colored point map."""

    with timed("generate ground-truth map"):
        config = config or MapConfig()
        config.validate()
        with timed("prepare output"):
            prepare_output_dir(out_dir, overwrite=overwrite)

        with timed("sample point arrays"):
            rng = np.random.default_rng(config.seed)
            area_m2 = config.width_m * config.height_m
            point_count = int(rng.poisson(config.rho * area_m2))

            point_id = np.arange(point_count, dtype=np.uint64)
            x = (rng.random(point_count, dtype=np.float32) * config.width_m).astype(np.float32)
            y = (rng.random(point_count, dtype=np.float32) * config.height_m).astype(np.float32)
            colors = rng.integers(0, 256, size=(point_count, 3), dtype=np.uint8)

        with timed("assign tiles"):
            n_tiles_x = max(1, math.ceil(config.width_m / config.tile_size_m))
            n_tiles_y = max(1, math.ceil(config.height_m / config.tile_size_m))
            tile_x = np.minimum((x / config.tile_size_m).astype(np.int32), n_tiles_x - 1)
            tile_y = np.minimum((y / config.tile_size_m).astype(np.int32), n_tiles_y - 1)
            tile_id = tile_x.astype(np.int64) * n_tiles_y + tile_y.astype(np.int64)
            order = np.argsort(tile_id, kind="stable")

            sorted_tile_id = tile_id[order]
            boundaries = np.flatnonzero(np.diff(sorted_tile_id)) + 1
            starts = np.concatenate(([0], boundaries))
            ends = np.concatenate((boundaries, [point_count]))

        tiles: list[dict[str, Any]] = []
        with timed("write parquet tiles"):
            for start, end in zip(starts, ends, strict=True):
                if start == end:
                    continue
                indices = order[start:end]
                tx = int(tile_x[indices[0]])
                ty = int(tile_y[indices[0]])
                radius = np.full(indices.size, config.point_radius_m, dtype=np.float32)
                table = point_table_from_arrays(
                    point_id=point_id[indices],
                    x=x[indices],
                    y=y[indices],
                    radius=radius,
                    r=colors[indices, 0],
                    g=colors[indices, 1],
                    b=colors[indices, 2],
                    tile_x=tile_x[indices],
                    tile_y=tile_y[indices],
                )
                path = point_tile_path(out_dir, tx, ty)
                write_parquet(table, path)
                tiles.append(
                    {
                        "tile_x": tx,
                        "tile_y": ty,
                        "count": int(indices.size),
                        "path": str(path.relative_to(out_dir)),
                    }
                )

        with timed("write map metadata"):
            metadata = {
                "kind": "ground_truth_map",
                "schema_version": SCHEMA_VERSION,
                "map_id": out_dir.name,
                "count": point_count,
                "bounds": {
                    "min_x_m": 0.0,
                    "min_y_m": 0.0,
                    "max_x_m": float(config.width_m),
                    "max_y_m": float(config.height_m),
                },
                "columns": [
                    "point_id",
                    "x",
                    "y",
                    "radius",
                    "r",
                    "g",
                    "b",
                    "tile_x",
                    "tile_y",
                ],
                "storage": {
                    "format": "parquet_tiles",
                    "compression": "zstd",
                    "points_path": "points",
                    "tile_path_template": "points/tile_x_{tile_x:06d}_tile_y_{tile_y:06d}.parquet",
                },
                "config": config.to_json(),
                "tiles": tiles,
            }
            write_json(metadata_path(out_dir), metadata)
        return metadata
