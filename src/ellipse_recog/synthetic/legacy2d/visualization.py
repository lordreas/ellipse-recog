from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ellipse_recog.synthetic.legacy2d.ellipse_matcher import HashingError, ellipse_curve_from_quintuple
from ellipse_recog.synthetic.legacy2d.recognition import apply_transform
from ellipse_recog.synthetic.legacy2d.storage import (
    column_numpy,
    read_circular_crop,
    read_map_metadata,
    read_map_sample,
    read_query_metadata,
    read_query_points,
    read_json,
)
from ellipse_recog.synthetic.legacy2d.timing import timed

POINT_MARKER_SIZE_PX = 4
SUCCESS_COLOR = "green"
FAILURE_COLOR = "red"
DIMMED_HASH_COLOR = "rgba(130,130,130,0.28)"


@dataclass(frozen=True)
class CandidateTraceRecord:
    """Plotly trace metadata used by the candidate focus dropdown."""

    trace_index: int
    candidate_id: int
    base_color: str
    base_opacity: float
    base_width: float


def write_viewer(
    dataset_dir: Path,
    query_dir: Path,
    out_path: Path,
    *,
    query_id: int = 0,
    max_map_points: int = 100_000,
    margin_m: float = 20.0,
    sample_seed: int = 0,
    predictions_path: Path | None = None,
    max_candidate_hashes: int = 120,
    max_candidate_ellipses: int | None = None,
) -> Path:
    """Write an interactive Plotly HTML viewer."""

    with timed("write viewer"):
        if max_candidate_ellipses is not None:
            max_candidate_hashes = max_candidate_ellipses
        map_metadata = read_map_metadata(dataset_dir)
        query_metadata = read_query_metadata(query_dir)
        map_points = read_map_sample(dataset_dir, max_points=max_map_points, seed=sample_seed)
        query_points = read_query_points(query_dir, query_id=query_id)
        prediction_record = _prediction_record(predictions_path, query_id) if predictions_path is not None else None

        width_m = float(map_metadata["config"]["width_m"])
        height_m = float(map_metadata["config"]["height_m"])
        query_record = _query_record(query_metadata, query_id)
        crop_radius = float(query_record.get("crop_radius_m", 1.0)) if query_record else 1.0
        crop_center = query_record.get("crop_center_m") if query_record else None
        crop_points = (
            read_circular_crop(dataset_dir, float(crop_center[0]), float(crop_center[1]), crop_radius, map_metadata)
            if crop_center is not None
            else None
        )

        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=(
                "Ground truth",
                f"Query {query_id}",
                "Prediction overlay",
            ),
            horizontal_spacing=0.05,
        )

        map_x = column_numpy(map_points, "x") if map_points.num_rows else np.array([], dtype=np.float32)
        map_y = column_numpy(map_points, "y") if map_points.num_rows else np.array([], dtype=np.float32)
        map_colors = _rgb_strings(map_points)
        query_x = column_numpy(query_points, "x") if query_points.num_rows else np.array([], dtype=np.float32)
        query_y = column_numpy(query_points, "y") if query_points.num_rows else np.array([], dtype=np.float32)
        query_xy = np.column_stack([query_x, query_y]).astype(np.float64) if len(query_x) else np.empty((0, 2))
        query_colors = _rgb_strings(query_points)
        crop_x = (
            column_numpy(crop_points, "x")
            if crop_points is not None and crop_points.num_rows
            else np.array([], dtype=np.float32)
        )
        crop_y = (
            column_numpy(crop_points, "y")
            if crop_points is not None and crop_points.num_rows
            else np.array([], dtype=np.float32)
        )
        crop_colors = _rgb_strings(crop_points) if crop_points is not None else []

        fig.add_trace(
            go.Scattergl(
                x=map_x,
                y=map_y,
                mode="markers",
                name="Ground truth sample",
                marker={"size": POINT_MARKER_SIZE_PX, "color": map_colors, "opacity": 0.45},
            ),
            row=1,
            col=1,
        )
        if crop_points is not None:
            fig.add_trace(
                go.Scattergl(
                    x=crop_x,
                    y=crop_y,
                    mode="markers",
                    name="Ground truth crop points",
                    marker={"size": POINT_MARKER_SIZE_PX, "color": crop_colors, "opacity": 0.95},
                ),
                row=1,
                col=1,
            )
        if crop_center is not None:
            _add_ground_truth_crop_overlay(fig, float(crop_center[0]), float(crop_center[1]), crop_radius)
        fig.add_trace(
            go.Scattergl(
                x=query_x,
                y=query_y,
                mode="markers",
                name=f"Query {query_id}",
                marker={"size": POINT_MARKER_SIZE_PX, "color": query_colors, "opacity": 0.95},
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scattergl(
                x=map_x,
                y=map_y,
                mode="markers",
                name="Ground truth sample",
                marker={"size": POINT_MARKER_SIZE_PX, "color": map_colors, "opacity": 0.35},
                showlegend=False,
            ),
            row=1,
            col=3,
        )
        if prediction_record and prediction_record.get("best"):
            best_points = apply_transform(query_xy, prediction_record["best"]["transform"])
            fig.add_trace(
                go.Scattergl(
                    x=best_points[:, 0],
                    y=best_points[:, 1],
                    mode="markers",
                    name="Predicted query points",
                    marker={
                        "size": 8,
                        "symbol": "circle-open",
                        "color": "royalblue",
                        "line": {"color": "royalblue", "width": 2},
                    },
                ),
                row=1,
                col=3,
            )
        else:
            fig.add_trace(
                go.Scattergl(
                    x=[],
                    y=[],
                    mode="markers",
                    name="Prediction (empty)",
                    marker={"size": 7, "color": "red", "symbol": "x"},
                ),
                row=1,
                col=3,
            )

        if prediction_record is not None:
            candidate_trace_records = _add_candidate_hash_overlays(
                fig,
                prediction_record,
                query_xy,
                max_candidate_hashes=max_candidate_hashes,
                map_crop_center=np.asarray(crop_center, dtype=np.float64) if crop_center is not None else None,
                map_crop_radius_m=crop_radius if crop_center is not None else None,
            )
        else:
            candidate_trace_records = []

        fig.update_xaxes(range=[-margin_m, width_m + margin_m], title_text="x [m]", row=1, col=1)
        fig.update_yaxes(range=[-margin_m, height_m + margin_m], title_text="y [m]", row=1, col=1)
        fig.update_xaxes(title_text="x local [m]", row=1, col=2)
        fig.update_yaxes(title_text="y local [m]", row=1, col=2)
        if crop_radius > 0:
            fig.update_xaxes(range=[-crop_radius * 1.15, crop_radius * 1.15], row=1, col=2)
            fig.update_yaxes(range=[-crop_radius * 1.15, crop_radius * 1.15], row=1, col=2)
        fig.update_xaxes(range=[-margin_m, width_m + margin_m], title_text="x [m]", row=1, col=3)
        fig.update_yaxes(range=[-margin_m, height_m + margin_m], title_text="y [m]", row=1, col=3)

        fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
        fig.update_yaxes(scaleanchor="x2", scaleratio=1, row=1, col=2)
        fig.update_yaxes(scaleanchor="x3", scaleratio=1, row=1, col=3)
        fig.update_layout(
            title="Synthetic Place Recognition Dataset",
            template="plotly_white",
            width=1550,
            height=620,
            dragmode="pan",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": -0.2,
                "xanchor": "center",
                "x": 0.5,
                "groupclick": "togglegroup",
            },
            margin={"l": 35, "r": 20, "t": 110, "b": 100},
        )
        _add_candidate_focus_menu(fig, candidate_trace_records)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(out_path, include_plotlyjs=True, full_html=True)
        return out_path


def _rgb_strings(table: Any) -> list[str]:
    if table.num_rows == 0:
        return []
    red = column_numpy(table, "r")
    green = column_numpy(table, "g")
    blue = column_numpy(table, "b")
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in zip(red, green, blue, strict=True)]


def _add_ground_truth_crop_overlay(fig: go.Figure, center_x: float, center_y: float, radius_m: float) -> None:
    cross_size = max(radius_m * 0.08, 0.25)
    overlay_line = {"color": "crimson", "width": 4}
    fig.add_shape(
        type="circle",
        x0=center_x - radius_m,
        y0=center_y - radius_m,
        x1=center_x + radius_m,
        y1=center_y + radius_m,
        line=overlay_line,
        fillcolor="rgba(220,20,60,0)",
        layer="above",
        name="Query ground truth crop",
        showlegend=True,
        row=1,
        col=1,
    )
    fig.add_shape(
        type="line",
        x0=center_x - cross_size,
        y0=center_y,
        x1=center_x + cross_size,
        y1=center_y,
        line=overlay_line,
        layer="above",
        row=1,
        col=1,
    )
    fig.add_shape(
        type="line",
        x0=center_x,
        y0=center_y - cross_size,
        x1=center_x,
        y1=center_y + cross_size,
        line=overlay_line,
        layer="above",
        row=1,
        col=1,
    )


def _add_candidate_hash_overlays(
    fig: go.Figure,
    prediction_record: dict[str, Any],
    query_xy: np.ndarray,
    *,
    max_candidate_hashes: int,
    map_crop_center: np.ndarray | None,
    map_crop_radius_m: float | None,
) -> list[CandidateTraceRecord]:
    hash_kind = str(prediction_record.get("config", {}).get("hash_kind", "ellipse5"))
    candidates = _selected_candidate_records(
        prediction_record,
        max_candidate_hashes,
        hash_kind=hash_kind,
        map_crop_center=map_crop_center,
        map_crop_radius_m=map_crop_radius_m,
    )
    if not candidates:
        return []

    trace_records: list[CandidateTraceRecord] = []
    for candidate in candidates:
        color = SUCCESS_COLOR if bool(candidate.get("successful")) else FAILURE_COLOR
        status = "successful" if bool(candidate.get("successful")) else "failed"
        label = _candidate_hash_label(hash_kind, status)
        geometries = _candidate_hash_geometries(candidate, query_xy, hash_kind)
        if geometries is None:
            continue
        map_geometry, query_geometry, prediction_geometry = geometries
        candidate_id = int(candidate.get("candidate_id", len(trace_records)))
        hover = _candidate_hover_text(candidate, hash_kind)
        trace_records.extend(
            [
                _add_hash_trace(
                    fig,
                    map_geometry,
                    row=1,
                    col=1,
                    name=f"{label} #{candidate_id} (map)",
                    color=color,
                    hash_kind=hash_kind,
                    candidate_id=candidate_id,
                    hover_text=hover,
                    showlegend=False,
                ),
                _add_hash_trace(
                    fig,
                    query_geometry,
                    row=1,
                    col=2,
                    name=f"{label} #{candidate_id} (query)",
                    color=color,
                    hash_kind=hash_kind,
                    candidate_id=candidate_id,
                    hover_text=hover,
                    showlegend=False,
                ),
                _add_hash_trace(
                    fig,
                    prediction_geometry,
                    row=1,
                    col=3,
                    name=f"{label} #{candidate_id} (prediction)",
                    color=color,
                    hash_kind=hash_kind,
                    candidate_id=candidate_id,
                    hover_text=hover,
                    showlegend=False,
                ),
            ]
        )
    return trace_records


def _candidate_hash_geometries(
    candidate: dict[str, Any],
    query_xy: np.ndarray,
    hash_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        query_tuple = _candidate_query_tuple(candidate, query_xy)
        index_tuple = np.asarray(candidate["index_tuple_xy"], dtype=np.float64)
        if hash_kind == "quad4":
            query_geometry = _quad_polygon_from_ordered_tuple(query_tuple)
            map_geometry = _quad_polygon_from_ordered_tuple(index_tuple)
        elif hash_kind == "ellipse5":
            query_curve = ellipse_curve_from_quintuple(query_tuple)
            map_geometry = ellipse_curve_from_quintuple(index_tuple)
            query_geometry = query_curve
        else:
            return None
        prediction_geometry = apply_transform(query_geometry, candidate["transform"])
        return map_geometry, query_geometry, prediction_geometry
    except (HashingError, KeyError, ValueError, IndexError):
        return None


def _candidate_query_tuple(candidate: dict[str, Any], query_xy: np.ndarray) -> np.ndarray:
    if "query_tuple_xy" in candidate:
        return np.asarray(candidate["query_tuple_xy"], dtype=np.float64)
    return query_xy[np.asarray(candidate["query_tuple_indices"], dtype=np.int64)]


def _quad_polygon_from_ordered_tuple(points: np.ndarray) -> np.ndarray:
    """Return farthest1, central1, farthest2, central2, farthest1."""

    ordered = np.asarray(points, dtype=np.float64)
    if ordered.shape != (4, 2):
        raise ValueError("quad polygon requires an ordered 4-point tuple")
    return ordered[[0, 2, 1, 3, 0]]


def _add_hash_trace(
    fig: go.Figure,
    geometry: np.ndarray,
    *,
    row: int,
    col: int,
    name: str,
    color: str,
    hash_kind: str,
    candidate_id: int,
    hover_text: str,
    showlegend: bool,
) -> CandidateTraceRecord:
    mode = "lines+markers" if hash_kind == "quad4" else "lines"
    width = 2.5 if hash_kind == "quad4" else 2.0
    opacity = 0.85 if hash_kind == "quad4" else 0.75
    trace_index = len(fig.data)
    fig.add_trace(
        go.Scatter(
            x=geometry[:, 0].astype(float).tolist(),
            y=geometry[:, 1].astype(float).tolist(),
            mode=mode,
            name=name,
            line={"color": color, "width": width},
            marker={"color": color, "size": 7, "symbol": "circle"},
            opacity=opacity,
            showlegend=showlegend,
            legendgroup=f"candidate-{candidate_id}",
            hovertext=hover_text,
            hoverinfo="text",
            meta={"candidate_id": candidate_id, "hash_kind": hash_kind},
        ),
        row=row,
        col=col,
    )
    return CandidateTraceRecord(
        trace_index=trace_index,
        candidate_id=candidate_id,
        base_color=color,
        base_opacity=opacity,
        base_width=width,
    )


def _candidate_hash_label(hash_kind: str, status: str) -> str:
    shape = "Astrometry polygon" if hash_kind == "quad4" else "Ellipse"
    return f"{status.title()} {shape}"


def _candidate_hover_text(candidate: dict[str, Any], hash_kind: str) -> str:
    shape = "Astrometry polygon" if hash_kind == "quad4" else "Ellipse"
    return (
        f"{shape} candidate #{int(candidate.get('candidate_id', -1))}<br>"
        f"inliers: {int(candidate.get('inlier_count', 0))}<br>"
        f"inlier fraction: {float(candidate.get('inlier_fraction', 0.0)):.3f}<br>"
        f"hash distance: {float(candidate.get('hash_distance', float('nan'))):.4g}"
    )


def _add_candidate_focus_menu(fig: go.Figure, trace_records: list[CandidateTraceRecord]) -> None:
    if not trace_records:
        return
    trace_indices = [record.trace_index for record in trace_records]
    candidate_ids = sorted({record.candidate_id for record in trace_records})
    buttons: list[dict[str, Any]] = [
        {
            "label": "Show all hashes",
            "method": "restyle",
            "args": [
                {
                    "opacity": [record.base_opacity for record in trace_records],
                    "line.color": [record.base_color for record in trace_records],
                    "marker.color": [record.base_color for record in trace_records],
                    "line.width": [record.base_width for record in trace_records],
                },
                trace_indices,
            ],
        }
    ]
    for candidate_id in candidate_ids:
        buttons.append(
            {
                "label": f"Focus hash #{candidate_id}",
                "method": "restyle",
                "args": [
                    {
                        "opacity": [
                            1.0 if record.candidate_id == candidate_id else 0.18 for record in trace_records
                        ],
                        "line.color": [
                            record.base_color if record.candidate_id == candidate_id else DIMMED_HASH_COLOR
                            for record in trace_records
                        ],
                        "marker.color": [
                            record.base_color if record.candidate_id == candidate_id else DIMMED_HASH_COLOR
                            for record in trace_records
                        ],
                        "line.width": [
                            max(record.base_width, 4.0) if record.candidate_id == candidate_id else 1.2
                            for record in trace_records
                        ],
                    },
                    trace_indices,
                ],
            }
        )
    fig.update_layout(
        updatemenus=[
            {
                "type": "dropdown",
                "direction": "down",
                "buttons": buttons,
                "x": 0.995,
                "y": 1.16,
                "xanchor": "right",
                "yanchor": "top",
                "showactive": True,
            }
        ],
        annotations=[
            *list(fig.layout.annotations or []),
            {
                "text": "Hash focus",
                "x": 0.835,
                "y": 1.155,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 12, "color": "#2a3f5f"},
            },
        ],
    )


def _selected_candidate_records(
    prediction_record: dict[str, Any],
    limit: int,
    *,
    hash_kind: str | None = None,
    map_crop_center: np.ndarray | None = None,
    map_crop_radius_m: float | None = None,
) -> list[dict[str, Any]]:
    candidates = list(prediction_record.get("candidates", []))
    if not candidates and prediction_record.get("best") is not None:
        candidates = [prediction_record["best"]]
    hash_kind = hash_kind or str(prediction_record.get("config", {}).get("hash_kind", "ellipse5"))
    if map_crop_center is not None and map_crop_radius_m is not None:
        candidates = [
            candidate
            for candidate in candidates
            if _candidate_intersects_map_crop(candidate, map_crop_center, map_crop_radius_m, hash_kind=hash_kind)
        ]
    if limit <= 0 or len(candidates) <= limit:
        candidates.sort(
            key=lambda candidate: (not bool(candidate.get("successful")), -int(candidate.get("inlier_count", 0)))
        )
        return candidates
    candidates.sort(
        key=lambda candidate: (not bool(candidate.get("successful")), -int(candidate.get("inlier_count", 0)))
    )
    return candidates[:limit]


def _candidate_intersects_map_crop(
    candidate: dict[str, Any],
    map_crop_center: np.ndarray,
    map_crop_radius_m: float,
    *,
    hash_kind: str = "ellipse5",
) -> bool:
    try:
        index_tuple = np.asarray(candidate["index_tuple_xy"], dtype=np.float64)
        tuple_distances = np.linalg.norm(index_tuple - map_crop_center, axis=1)
        if np.any(tuple_distances <= map_crop_radius_m):
            return True
        if hash_kind == "ellipse5":
            geometry = ellipse_curve_from_quintuple(index_tuple)
        elif hash_kind == "quad4":
            geometry = _quad_polygon_samples(index_tuple)
        else:
            return False
        geometry_distances = np.linalg.norm(geometry - map_crop_center, axis=1)
        return bool(np.any(geometry_distances <= map_crop_radius_m))
    except (HashingError, KeyError, ValueError):
        return False


def _quad_polygon_samples(index_tuple: np.ndarray, samples_per_edge: int = 24) -> np.ndarray:
    polygon = _quad_polygon_from_ordered_tuple(index_tuple)
    samples: list[np.ndarray] = []
    for start, end in zip(polygon[:-1], polygon[1:], strict=True):
        weights = np.linspace(0.0, 1.0, samples_per_edge, endpoint=False)
        samples.append(start[None, :] * (1.0 - weights[:, None]) + end[None, :] * weights[:, None])
    samples.append(polygon[-1:])
    return np.vstack(samples)


def _query_record(metadata: dict[str, Any], query_id: int) -> dict[str, Any] | None:
    for record in metadata.get("queries", []):
        if int(record["query_id"]) == query_id:
            return record
    return None


def _prediction_record(path: Path, query_id: int) -> dict[str, Any] | None:
    payload = read_json(path)
    for record in payload.get("results", []):
        if int(record.get("query_id", -1)) == query_id:
            if "config" not in record and payload.get("descriptor") == "astrometry_quad4":
                record = dict(record)
                record["config"] = {"hash_kind": "quad4"}
            elif "config" not in record and payload.get("descriptor") == "ellipse5":
                record = dict(record)
                record["config"] = {"hash_kind": "ellipse5"}
            return record
    return None
