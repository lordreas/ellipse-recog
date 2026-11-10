from pathlib import Path

import numpy as np

from ellipse_recog.synthetic.legacy2d.config import MapConfig, QueryConfig
from ellipse_recog.synthetic.legacy2d.generation import generate_ground_truth_map
from ellipse_recog.synthetic.legacy2d.queries import generate_query_set
from ellipse_recog.synthetic.legacy2d.storage import (
    column_numpy,
    read_circular_crop,
    read_query_metadata,
    read_query_points,
)


def _make_dense_map(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "map"
    generate_ground_truth_map(
        dataset_dir,
        MapConfig(width_m=25, height_m=25, rho=3.0, point_radius_m=0.1, tile_size_m=5, seed=10),
    )
    return dataset_dir


def test_circular_crop_uses_metric_radius(tmp_path: Path) -> None:
    dataset_dir = _make_dense_map(tmp_path)
    crop = read_circular_crop(dataset_dir, 12.5, 12.5, 4.0)

    x = column_numpy(crop, "x")
    y = column_numpy(crop, "y")
    assert crop.num_rows > 0
    assert np.all((x - 12.5) ** 2 + (y - 12.5) ** 2 <= 4.0**2)


def test_queries_are_centered_and_keep_source_ids(tmp_path: Path) -> None:
    dataset_dir = _make_dense_map(tmp_path)
    query_dir = tmp_path / "queries"

    metadata = generate_query_set(
        dataset_dir,
        query_dir,
        QueryConfig(
            count=3,
            crop_radius_m=4.0,
            dropout_fraction=0.0,
            position_noise_std_m=0.0,
            color_noise_std=0.0,
            seed=22,
        ),
    )
    table = read_query_points(query_dir)

    assert metadata["points_count"] == table.num_rows
    assert table.num_rows > 0
    assert np.all(column_numpy(table, "source_point_id") >= 0)
    for query_id in range(3):
        query = read_query_points(query_dir, query_id=query_id)
        assert query.num_rows == metadata["queries"][query_id]["num_points"]
        np.testing.assert_allclose(column_numpy(query, "x").mean(), 0.0, atol=1e-6)
        np.testing.assert_allclose(column_numpy(query, "y").mean(), 0.0, atol=1e-6)


def test_dropout_and_color_noise_are_applied(tmp_path: Path) -> None:
    dataset_dir = _make_dense_map(tmp_path)
    no_dropout_dir = tmp_path / "no_dropout"
    dropout_dir = tmp_path / "dropout"
    no_noise_dir = tmp_path / "no_noise"
    color_noise_dir = tmp_path / "color_noise"

    base_config = QueryConfig(
        count=1,
        crop_radius_m=6.0,
        dropout_fraction=0.0,
        position_noise_std_m=0.0,
        color_noise_std=0.0,
        seed=5,
    )
    generate_query_set(dataset_dir, no_dropout_dir, base_config)
    generate_query_set(
        dataset_dir,
        dropout_dir,
        QueryConfig(
            count=1,
            crop_radius_m=6.0,
            dropout_fraction=0.5,
            position_noise_std_m=0.0,
            color_noise_std=0.0,
            seed=5,
        ),
    )
    generate_query_set(dataset_dir, no_noise_dir, base_config)
    generate_query_set(
        dataset_dir,
        color_noise_dir,
        QueryConfig(
            count=1,
            crop_radius_m=6.0,
            dropout_fraction=0.0,
            position_noise_std_m=0.0,
            color_noise_std=20.0,
            seed=5,
        ),
    )

    assert read_query_points(dropout_dir).num_rows < read_query_points(no_dropout_dir).num_rows
    assert read_query_metadata(dropout_dir)["queries"][0]["dropout_fraction"] == 0.5

    no_noise = read_query_points(no_noise_dir)
    color_noise = read_query_points(color_noise_dir)
    assert no_noise.num_rows == color_noise.num_rows
    changed = (
        (column_numpy(no_noise, "r") != column_numpy(color_noise, "r"))
        | (column_numpy(no_noise, "g") != column_numpy(color_noise, "g"))
        | (column_numpy(no_noise, "b") != column_numpy(color_noise, "b"))
    )
    assert np.any(changed)
