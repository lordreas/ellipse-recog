import numpy as np

from ellipse_recog.synthetic.legacy2d.visualization import _candidate_hash_geometries, _quad_polygon_from_ordered_tuple, _selected_candidate_records


def _candidate(candidate_id: int, center_x: float, *, successful: bool, inliers: int) -> dict[str, object]:
    return {
        "candidate_id": candidate_id,
        "successful": successful,
        "inlier_count": inliers,
        "index_tuple_xy": [
            [center_x + 1.0, 0.0],
            [center_x + 0.0, 1.0],
            [center_x - 1.0, 0.0],
            [center_x + 0.0, -1.0],
            [center_x + 0.5, 0.5],
        ],
    }


def test_selected_candidate_records_hide_off_crop_map_ellipses() -> None:
    prediction = {
        "candidates": [
            _candidate(0, 0.0, successful=True, inliers=10),
            _candidate(1, 50.0, successful=True, inliers=30),
            _candidate(2, 1.0, successful=False, inliers=1),
        ]
    }

    selected = _selected_candidate_records(
        prediction,
        10,
        map_crop_center=np.array([0.0, 0.0]),
        map_crop_radius_m=5.0,
    )

    assert [candidate["candidate_id"] for candidate in selected] == [0, 2]


def test_quad_polygon_uses_astrometry_display_order() -> None:
    ordered_quad = np.array(
        [
            [0.0, 0.0],
            [4.0, 0.0],
            [1.0, 1.0],
            [3.0, 1.0],
        ]
    )

    polygon = _quad_polygon_from_ordered_tuple(ordered_quad)

    np.testing.assert_allclose(
        polygon,
        np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [4.0, 0.0],
                [3.0, 1.0],
                [0.0, 0.0],
            ]
        ),
    )


def test_quad_candidate_geometries_are_polygons() -> None:
    candidate = {
        "query_tuple_xy": [[0.0, 0.0], [4.0, 0.0], [1.0, 1.0], [3.0, 1.0]],
        "index_tuple_xy": [[10.0, 0.0], [14.0, 0.0], [11.0, 1.0], [13.0, 1.0]],
        "transform": {
            "matrix": [[1.0, 0.0, 10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
    }

    geometries = _candidate_hash_geometries(candidate, np.empty((0, 2)), "quad4")

    assert geometries is not None
    map_polygon, query_polygon, prediction_polygon = geometries
    assert map_polygon.shape == (5, 2)
    np.testing.assert_allclose(query_polygon, _quad_polygon_from_ordered_tuple(np.asarray(candidate["query_tuple_xy"])))
    np.testing.assert_allclose(prediction_polygon, map_polygon)
