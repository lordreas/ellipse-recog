from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from ellipse_recog.synthetic.legacy2d.config import SCHEMA_VERSION, QueryConfig
from ellipse_recog.synthetic.legacy2d.storage import (
    column_numpy,
    metadata_path,
    query_points_path,
    query_table_from_arrays,
    read_circular_crop,
    read_map_metadata,
    prepare_output_dir,
    write_json,
    write_parquet,
)
from ellipse_recog.synthetic.legacy2d.timing import timed


def generate_query_set(
    dataset_dir: Path,
    out_dir: Path,
    config: QueryConfig | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate noisy, centered, randomly rotated local query crops."""

    with timed("generate query set"):
        config = config or QueryConfig()
        config.validate()
        with timed("read map metadata"):
            map_metadata = read_map_metadata(dataset_dir)
            map_config = map_metadata["config"]
            width_m = float(map_config["width_m"])
            height_m = float(map_config["height_m"])

        if config.keep_fully_inside:
            if config.crop_radius_m * 2 > width_m or config.crop_radius_m * 2 > height_m:
                raise ValueError("crop_radius_m is too large to keep crops fully inside the map")
            min_x = config.crop_radius_m
            max_x = width_m - config.crop_radius_m
            min_y = config.crop_radius_m
            max_y = height_m - config.crop_radius_m
        else:
            min_x = 0.0
            max_x = width_m
            min_y = 0.0
            max_y = height_m

        with timed("prepare output"):
            prepare_output_dir(out_dir, overwrite=overwrite)
        rng = np.random.default_rng(config.seed)

        query_ids: list[np.ndarray] = []
        source_ids: list[np.ndarray] = []
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        radii: list[np.ndarray] = []
        reds: list[np.ndarray] = []
        greens: list[np.ndarray] = []
        blues: list[np.ndarray] = []
        query_records: list[dict[str, Any]] = []

        with timed("extract and transform crops"):
            for query_id in range(config.count):
                center_x = float(rng.uniform(min_x, max_x))
                center_y = float(rng.uniform(min_y, max_y))
                with timed("read circular crop"):
                    crop = read_circular_crop(dataset_dir, center_x, center_y, config.crop_radius_m, map_metadata)
                candidate_count = crop.num_rows

                with timed("dropout"):
                    if candidate_count:
                        keep_mask = rng.random(candidate_count) >= config.dropout_fraction
                        kept = crop.filter(pa.array(keep_mask))
                    else:
                        kept = crop

                kept_count = kept.num_rows
                rotation_rad = float(rng.uniform(-math.pi, math.pi))
                cos_t = math.cos(rotation_rad)
                sin_t = math.sin(rotation_rad)

                if kept_count:
                    with timed("noise and local transform"):
                        source_point_id = column_numpy(kept, "point_id").astype(np.uint64, copy=False)
                        noisy_x = column_numpy(kept, "x").astype(np.float64, copy=True)
                        noisy_y = column_numpy(kept, "y").astype(np.float64, copy=True)
                        if config.position_noise_std_m > 0:
                            noisy_x += rng.normal(0.0, config.position_noise_std_m, size=kept_count)
                            noisy_y += rng.normal(0.0, config.position_noise_std_m, size=kept_count)

                        rgb = np.column_stack(
                            [
                                column_numpy(kept, "r"),
                                column_numpy(kept, "g"),
                                column_numpy(kept, "b"),
                            ]
                        ).astype(np.float64)
                        if config.color_noise_std > 0:
                            rgb += rng.normal(0.0, config.color_noise_std, size=rgb.shape)
                        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

                        centroid_x = float(noisy_x.mean())
                        centroid_y = float(noisy_y.mean())
                        centered_x = noisy_x - centroid_x
                        centered_y = noisy_y - centroid_y
                        local_x = cos_t * centered_x - sin_t * centered_y
                        local_y = sin_t * centered_x + cos_t * centered_y

                    query_ids.append(np.full(kept_count, query_id, dtype=np.int32))
                    source_ids.append(source_point_id)
                    xs.append(local_x.astype(np.float32))
                    ys.append(local_y.astype(np.float32))
                    radii.append(column_numpy(kept, "radius").astype(np.float32, copy=False))
                    reds.append(rgb[:, 0])
                    greens.append(rgb[:, 1])
                    blues.append(rgb[:, 2])
                else:
                    centroid_x = center_x
                    centroid_y = center_y

                query_records.append(
                    {
                        "query_id": query_id,
                        "crop_center_m": [center_x, center_y],
                        "crop_radius_m": float(config.crop_radius_m),
                        "rotation_rad": rotation_rad,
                        "centroid_map_m": [centroid_x, centroid_y],
                        "num_points_before_dropout": int(candidate_count),
                        "num_points": int(kept_count),
                        "dropout_fraction": float(config.dropout_fraction),
                        "position_noise_std_m": float(config.position_noise_std_m),
                        "color_noise_std": float(config.color_noise_std),
                    }
                )

        with timed("assemble query table"):
            if query_ids:
                table = query_table_from_arrays(
                    query_id=np.concatenate(query_ids),
                    source_point_id=np.concatenate(source_ids),
                    x=np.concatenate(xs),
                    y=np.concatenate(ys),
                    radius=np.concatenate(radii),
                    r=np.concatenate(reds),
                    g=np.concatenate(greens),
                    b=np.concatenate(blues),
                )
            else:
                table = query_table_from_arrays(
                    query_id=np.array([], dtype=np.int32),
                    source_point_id=np.array([], dtype=np.uint64),
                    x=np.array([], dtype=np.float32),
                    y=np.array([], dtype=np.float32),
                    radius=np.array([], dtype=np.float32),
                    r=np.array([], dtype=np.uint8),
                    g=np.array([], dtype=np.uint8),
                    b=np.array([], dtype=np.uint8),
                )

        with timed("write queries"):
            write_parquet(table, query_points_path(out_dir))
            metadata = {
                "kind": "query_set",
                "schema_version": SCHEMA_VERSION,
                "source_map_id": map_metadata.get("map_id"),
                "source_dataset": str(dataset_dir),
                "count": int(config.count),
                "points_count": int(table.num_rows),
                "columns": [
                    "query_id",
                    "source_point_id",
                    "x",
                    "y",
                    "radius",
                    "r",
                    "g",
                    "b",
                ],
                "storage": {
                    "format": "single_parquet",
                    "compression": "zstd",
                    "points_path": "queries.parquet",
                },
                "config": config.to_json(),
                "queries": query_records,
            }
            write_json(metadata_path(out_dir), metadata)
        return metadata
