from pathlib import Path

import numpy as np

from ellipse_recog.synthetic.legacy2d.config import MapConfig
from ellipse_recog.synthetic.legacy2d.generation import generate_ground_truth_map
from ellipse_recog.synthetic.legacy2d.storage import POINT_COLUMNS, column_numpy, read_all_points, read_map_metadata


def test_map_generation_is_deterministic(tmp_path: Path) -> None:
    config = MapConfig(width_m=20, height_m=10, rho=0.5, tile_size_m=5, seed=42)
    first = tmp_path / "first"
    second = tmp_path / "second"

    first_meta = generate_ground_truth_map(first, config)
    second_meta = generate_ground_truth_map(second, config)
    first_table = read_all_points(first)
    second_table = read_all_points(second)

    assert first_meta["count"] == second_meta["count"]
    assert first_table.num_rows == second_table.num_rows
    for column in POINT_COLUMNS:
        np.testing.assert_array_equal(column_numpy(first_table, column), column_numpy(second_table, column))


def test_map_generation_bounds_schema_and_density(tmp_path: Path) -> None:
    config = MapConfig(width_m=30, height_m=20, rho=1.0, point_radius_m=0.2, tile_size_m=7, seed=7)
    dataset_dir = tmp_path / "map"
    metadata = generate_ground_truth_map(dataset_dir, config)
    table = read_all_points(dataset_dir)

    assert metadata["count"] == table.num_rows
    assert set(table.column_names) == set(POINT_COLUMNS)
    assert abs(table.num_rows - config.width_m * config.height_m * config.rho) < 100
    assert np.all(column_numpy(table, "x") >= 0)
    assert np.all(column_numpy(table, "x") < config.width_m)
    assert np.all(column_numpy(table, "y") >= 0)
    assert np.all(column_numpy(table, "y") < config.height_m)
    np.testing.assert_allclose(column_numpy(table, "radius"), config.point_radius_m)
    assert read_map_metadata(dataset_dir)["storage"]["format"] == "parquet_tiles"
