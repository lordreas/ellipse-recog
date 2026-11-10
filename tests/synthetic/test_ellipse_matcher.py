import numpy as np
import pytest

from ellipse_recog.synthetic.legacy2d.config import EllipseMatcherConfig
from ellipse_recog.synthetic.legacy2d.ellipse_matcher import compute_ellipse_quintuple_hash, fit_ellipse_to_quintuple


def _ellipse_points(scale: float = 1.0) -> np.ndarray:
    angles = np.array([0.2, 1.1, 2.0, 3.4, 5.0])
    major = 4.0 * scale
    minor = 1.7 * scale
    center = np.array([3.0, -2.0]) * scale
    rotation_angle = 0.55
    rotation = np.array(
        [
            [np.cos(rotation_angle), -np.sin(rotation_angle)],
            [np.sin(rotation_angle), np.cos(rotation_angle)],
        ]
    )
    local = np.column_stack([major * np.cos(angles), minor * np.sin(angles)])
    return center + local @ rotation.T


def _ellipse_points_from_angles(angles: np.ndarray) -> np.ndarray:
    major = 5.0
    minor = 1.5
    center = np.array([1.2, -0.7])
    rotation_angle = 0.35
    rotation = np.array(
        [
            [np.cos(rotation_angle), -np.sin(rotation_angle)],
            [np.sin(rotation_angle), np.cos(rotation_angle)],
        ]
    )
    local = np.column_stack([major * np.cos(angles), minor * np.sin(angles)])
    return center + local @ rotation.T


def test_scale_invariant_ellipse_hash_drops_focal_distance() -> None:
    points = _ellipse_points()
    scale_aware = compute_ellipse_quintuple_hash(
        points,
        EllipseMatcherConfig(scale_invariant=False),
        max_tuple_span_m=8.0,
    )
    scale_invariant = compute_ellipse_quintuple_hash(
        points,
        EllipseMatcherConfig(scale_invariant=True),
        max_tuple_span_m=8.0,
    )

    assert scale_aware.raw_hash.shape == (7,)
    assert scale_invariant.raw_hash.shape == (6,)
    assert scale_aware.diagnostics["focal_distance_m"] > 0
    assert scale_invariant.diagnostics["focal_distance_m"] > 0
    np.testing.assert_allclose(scale_aware.raw_hash[1:], scale_invariant.raw_hash, rtol=1e-5, atol=1e-5)


def test_scale_invariant_hash_is_unchanged_by_uniform_scaling() -> None:
    base = compute_ellipse_quintuple_hash(
        _ellipse_points(scale=1.0),
        EllipseMatcherConfig(scale_invariant=True),
        max_tuple_span_m=8.0,
    )
    scaled = compute_ellipse_quintuple_hash(
        _ellipse_points(scale=3.0),
        EllipseMatcherConfig(scale_invariant=True),
        max_tuple_span_m=24.0,
    )

    np.testing.assert_allclose(base.raw_hash, scaled.raw_hash, rtol=1e-5, atol=1e-5)


def test_scale_aware_hash_only_changes_focal_component_under_uniform_scaling() -> None:
    base = compute_ellipse_quintuple_hash(
        _ellipse_points(scale=1.0),
        EllipseMatcherConfig(scale_invariant=False),
        max_tuple_span_m=8.0,
    )
    scaled = compute_ellipse_quintuple_hash(
        _ellipse_points(scale=3.0),
        EllipseMatcherConfig(scale_invariant=False),
        max_tuple_span_m=24.0,
    )

    assert scaled.raw_hash[0] == pytest.approx(3.0 * base.raw_hash[0], rel=1e-5)
    np.testing.assert_allclose(base.raw_hash[1:], scaled.raw_hash[1:], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(base.normalized_hash, scaled.normalized_hash, rtol=1e-5, atol=1e-5)


def test_ellipse_hash_starts_at_point_closest_to_major_axis_extremum() -> None:
    angles = np.array([1.1, 2.2, 3.05, 4.4, 5.2])
    points = _ellipse_points_from_angles(angles)
    result = compute_ellipse_quintuple_hash(points, EllipseMatcherConfig(scale_invariant=True), max_tuple_span_m=12.0)
    fit = fit_ellipse_to_quintuple(points)
    local = (points - fit.center) @ fit.rotation
    expected = int(np.argmax(np.abs(local[:, 0])))

    assert int(result.ordered_indices[0]) == expected
    assert result.diagnostics["arc_start_major_projection_abs_m"] == pytest.approx(abs(local[expected, 0]))
