from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe, ellipeinc

from ellipse_recog.config import EllipseMatcherConfig
from ellipse_recog.timing import timed


ELLIPSE_HASH_CANONICALIZATION = "major_axis_extremum"


class HashingError(ValueError):
    """Raised when a tuple cannot produce a stable geometric hash."""


@dataclass(frozen=True)
class TupleHash:
    """A tuple hash plus the canonical tuple order used for matching."""

    raw_hash: np.ndarray
    normalized_hash: np.ndarray
    ordered_indices: np.ndarray
    diagnostics: dict[str, float]


@dataclass(frozen=True)
class EllipseFit:
    """Metric parameters of an ellipse fitted to a quintuple."""

    center: np.ndarray
    major_axis_m: float
    minor_axis_m: float
    rotation: np.ndarray
    focal_distance_m: float


def compute_tuple_hash(
    points_xy: np.ndarray,
    *,
    scale_invariant: bool = False,
    max_tuple_span_m: float = 1.0,
) -> TupleHash:
    """Dispatch tuple hashing based on tuple length."""

    with timed("compute_tuple_hash"):
        points = np.asarray(points_xy, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise HashingError("points_xy must have shape (N, 2)")
        if len(points) == 5:
            return compute_ellipse_quintuple_hash(
                points,
                EllipseMatcherConfig(scale_invariant=scale_invariant),
                max_tuple_span_m=max_tuple_span_m,
            )
        if len(points) == 4:
            return compute_astrometry_quad_hash(points)
        raise HashingError(f"unsupported tuple length: {len(points)}")


def fit_ellipse_to_quintuple(points_xy: np.ndarray) -> EllipseFit:
    """Fit an ellipse through five points using the conic-pencil construction."""

    points = np.asarray(points_xy, dtype=np.float64)
    if points.shape != (5, 2):
        raise HashingError("ellipse fitting requires exactly five points")
    params = _ellipse_parameters(_fit_conic_from_five_points(points))
    major_axis_m = float(params["axes"][0])
    minor_axis_m = float(params["axes"][1])
    focal_distance_m = 2.0 * float(np.sqrt(max(major_axis_m**2 - minor_axis_m**2, 0.0)))
    return EllipseFit(
        center=params["center"],
        major_axis_m=major_axis_m,
        minor_axis_m=minor_axis_m,
        rotation=params["rotation"],
        focal_distance_m=focal_distance_m,
    )


def ellipse_curve_from_quintuple(points_xy: np.ndarray, samples: int = 160) -> np.ndarray:
    """Return sampled points on the ellipse fitted through a quintuple."""

    fit = fit_ellipse_to_quintuple(points_xy)
    theta = np.linspace(0.0, 2.0 * np.pi, samples)
    local = np.column_stack([fit.major_axis_m * np.cos(theta), fit.minor_axis_m * np.sin(theta)])
    return fit.center + local @ fit.rotation.T


def compute_ellipse_quintuple_hash(
    points_xy: np.ndarray,
    config: EllipseMatcherConfig | None = None,
    *,
    max_tuple_span_m: float = 1.0,
) -> TupleHash:
    """Fit an ellipse through five points and compute the quintuple hash.

    The fit is built from the conic pencil through the first four points. Two
    degenerate conics are formed from pairs of lines, and the fifth point fixes
    the linear combination within that pencil.
    """

    with timed("ellipse5_hash"):
        config = config or EllipseMatcherConfig()
        points = np.asarray(points_xy, dtype=np.float64)
        if points.shape != (5, 2):
            raise HashingError("ellipse quintuple hashing requires exactly five points")
        if max_tuple_span_m <= 0:
            raise HashingError("max_tuple_span_m must be positive")

        fit = fit_ellipse_to_quintuple(points)
        center = fit.center
        rotation = fit.rotation
        major_axis_m = fit.major_axis_m
        minor_axis_m = fit.minor_axis_m
        if not np.isfinite(major_axis_m) or not np.isfinite(minor_axis_m) or minor_axis_m <= 0:
            raise HashingError("invalid ellipse axes")

        local = (points - center) @ rotation
        theta = np.mod(np.arctan2(local[:, 1] / minor_axis_m, local[:, 0] / major_axis_m), 2.0 * np.pi)
        order = np.argsort(theta, kind="stable")
        sorted_theta = theta[order]
        arc_lengths = np.array(
            [
                _ellipse_arc_delta(sorted_theta[i], sorted_theta[(i + 1) % 5], major_axis_m, minor_axis_m)
                for i in range(5)
            ],
            dtype=np.float64,
        )
        circumference = float(arc_lengths.sum())
        if not np.isfinite(circumference) or circumference <= 0:
            raise HashingError("invalid ellipse circumference")

        arc_fractions = arc_lengths / circumference
        start = _canonical_arc_start(local[order, 0], arc_fractions)
        canonical_arcs = np.roll(arc_fractions, -start)
        canonical_order = np.roll(order, -start)

        focal_distance_m = fit.focal_distance_m
        log_axis_ratio = float(np.log(major_axis_m / minor_axis_m))
        if config.scale_invariant:
            raw_hash = np.concatenate(([log_axis_ratio], canonical_arcs)).astype(np.float32)
            normalized_hash = raw_hash.copy()
        else:
            raw_hash = np.concatenate(([focal_distance_m, log_axis_ratio], canonical_arcs)).astype(np.float32)
            normalized_hash = raw_hash.copy()
            normalized_hash[0] = np.float32(focal_distance_m / max_tuple_span_m)

        return TupleHash(
            raw_hash=raw_hash,
            normalized_hash=normalized_hash,
            ordered_indices=canonical_order.astype(np.int64),
            diagnostics={
                "focal_distance_m": focal_distance_m,
                "major_axis_m": major_axis_m,
                "minor_axis_m": minor_axis_m,
                "log_axis_ratio": log_axis_ratio,
                "arc_start_major_projection_abs_m": float(abs(local[canonical_order[0], 0])),
            },
        )


def compute_astrometry_quad_hash(points_xy: np.ndarray) -> TupleHash:
    """Compute the scale-invariant four-point hash used by Astrometry.net."""

    with timed("quad4_hash"):
        points = np.asarray(points_xy, dtype=np.float64)
        if points.shape != (4, 2):
            raise HashingError("quad hashing requires exactly four points")

        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        pair = np.unravel_index(np.argmax(distances), distances.shape)
        if pair[0] == pair[1] or distances[pair] <= 0:
            raise HashingError("degenerate quad")
        remaining = [idx for idx in range(4) if idx not in pair]

        options: list[tuple[np.ndarray, np.ndarray]] = []
        for a_idx, b_idx in (pair, (pair[1], pair[0])):
            for c_idx, d_idx in (remaining, remaining[::-1]):
                coords = _quad_unit_square_coordinates(points, a_idx, b_idx, c_idx, d_idx)
                x_c, y_c, x_d, y_d = coords
                if x_c <= x_d and x_c + x_d <= 1.0:
                    if _inside_quad_diameter_circle(x_c, y_c) and _inside_quad_diameter_circle(x_d, y_d):
                        options.append((np.array([a_idx, b_idx, c_idx, d_idx], dtype=np.int64), coords))

        if not options:
            raise HashingError("quad does not satisfy canonical Astrometry.net constraints")

        ordered_indices, raw = min(options, key=lambda item: tuple(item[1]))
        raw_hash = raw.astype(np.float32)
        return TupleHash(
            raw_hash=raw_hash,
            normalized_hash=raw_hash.copy(),
            ordered_indices=ordered_indices,
            diagnostics={},
        )


def _fit_conic_from_five_points(points: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([points, np.ones(5, dtype=np.float64)])
    p0, p1, p2, p3, p4 = homogeneous
    c1 = _degenerate_conic(_line_through(p0, p1), _line_through(p2, p3))
    c2 = _degenerate_conic(_line_through(p0, p2), _line_through(p1, p3))
    numerator = float(p4 @ c1 @ p4)
    denominator = float(p4 @ c2 @ p4)
    if abs(denominator) < 1e-12:
        raise HashingError("fifth point does not determine a stable conic pencil scale")
    conic = c1 - (numerator / denominator) * c2
    return 0.5 * (conic + conic.T)


def _line_through(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    line = np.cross(a, b)
    norm = np.linalg.norm(line[:2])
    if norm < 1e-12:
        raise HashingError("duplicate points cannot define a line")
    return line / norm


def _degenerate_conic(line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray:
    return 0.5 * (np.outer(line_a, line_b) + np.outer(line_b, line_a))


def _ellipse_parameters(conic: np.ndarray) -> dict[str, np.ndarray]:
    quadratic = conic[:2, :2]
    linear = conic[:2, 2]
    constant = float(conic[2, 2])
    if abs(np.linalg.det(quadratic)) < 1e-12:
        raise HashingError("degenerate conic quadratic block")

    center = -np.linalg.solve(quadratic, linear)
    centered_constant = float(center @ quadratic @ center + 2.0 * linear @ center + constant)
    rhs = -centered_constant
    if rhs < 0:
        quadratic = -quadratic
        rhs = -rhs

    eigvals, eigvecs = np.linalg.eigh(quadratic)
    if rhs <= 1e-12 or np.any(eigvals <= 1e-12):
        raise HashingError("five points did not form an ellipse")

    axes = np.sqrt(rhs / eigvals)
    order = np.argsort(axes)[::-1]
    axes = axes[order]
    eigvecs = eigvecs[:, order]
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 1] *= -1.0
    return {"center": center, "axes": axes, "rotation": eigvecs}


def _ellipse_arc_delta(theta0: float, theta1: float, major_axis_m: float, minor_axis_m: float) -> float:
    delta = (theta1 - theta0) % (2.0 * np.pi)
    return _ellipse_arc_from_zero(theta0 + delta, major_axis_m, minor_axis_m) - _ellipse_arc_from_zero(
        theta0,
        major_axis_m,
        minor_axis_m,
    )


def _ellipse_arc_from_zero(theta: float, major_axis_m: float, minor_axis_m: float) -> float:
    circumference = 4.0 * major_axis_m * float(ellipe(1.0 - (minor_axis_m / major_axis_m) ** 2))
    turns = np.floor(theta / (2.0 * np.pi))
    rem = theta - turns * 2.0 * np.pi
    m = 1.0 - (minor_axis_m / major_axis_m) ** 2
    segment = major_axis_m * float(ellipeinc(np.pi / 2.0, m) - ellipeinc(np.pi / 2.0 - rem, m))
    return float(turns * circumference + segment)


def _canonical_arc_start(sorted_major_axis_projection: np.ndarray, arc_fractions: np.ndarray) -> int:
    """Choose the first CCW arc from the point closest to a major-axis extremum.

    The five points are already sorted counterclockwise on the ellipse. Segment
    `i` starts at sorted point `i`, so the canonical segment 0 is the segment
    whose start point has the largest absolute projection on the major axis.
    Ties are deterministic via the lexicographically smallest rolled arc vector.
    """

    extremeness = np.abs(sorted_major_axis_projection)
    maximum = np.max(extremeness)
    candidates = np.flatnonzero(np.isclose(extremeness, maximum, rtol=0.0, atol=1e-9))
    if len(candidates) == 1:
        return int(candidates[0])
    return int(min(candidates, key=lambda candidate: tuple(np.roll(arc_fractions, -int(candidate)))))


def _quad_unit_square_coordinates(
    points: np.ndarray,
    a_idx: int,
    b_idx: int,
    c_idx: int,
    d_idx: int,
) -> np.ndarray:
    a = points[a_idx]
    b = points[b_idx]
    diagonal = b - a
    length_sq = float(diagonal @ diagonal)
    if length_sq <= 1e-12:
        raise HashingError("degenerate quad diagonal")
    perp = np.array([-diagonal[1], diagonal[0]], dtype=np.float64)

    def convert(point: np.ndarray) -> tuple[float, float]:
        rel = point - a
        along = float(rel @ diagonal) / length_sq
        across = float(rel @ perp) / length_sq
        return along + across, along - across

    x_c, y_c = convert(points[c_idx])
    x_d, y_d = convert(points[d_idx])
    return np.array([x_c, y_c, x_d, y_d], dtype=np.float64)


def _inside_quad_diameter_circle(x: float, y: float) -> bool:
    return (x - 0.5) ** 2 + (y - 0.5) ** 2 <= 0.5 + 1e-12
