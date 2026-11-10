from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash_extensions import EventListener
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.legacy2d.config import RecognitionConfig
from ellipse_recog.synthetic.legacy2d.ellipse_matcher import ELLIPSE_HASH_CANONICALIZATION, HashingError, ellipse_curve_from_quintuple
from ellipse_recog.synthetic.legacy2d.indexing import load_index
from ellipse_recog.synthetic.legacy2d.recognition import RecognitionContext, apply_transform, recognize_query_xy
from ellipse_recog.synthetic.legacy2d.storage import column_numpy, read_all_points, read_map_metadata, read_map_sample
from ellipse_recog.synthetic.legacy2d.visualization import _candidate_hash_geometries, _quad_polygon_from_ordered_tuple


@dataclass(frozen=True)
class WorkbenchConfig:
    """Runtime settings for the local interactive Dash workbench."""

    dataset: Path = Path("data/datasets/default")
    ellipse_index: Path = Path("data/indices/ellipse5")
    quad_index: Path = Path("data/indices/quad4")
    host: str = "127.0.0.1"
    port: int = 8050
    debug: bool = False
    initial_radius_m: float = 5.0
    radius_min_m: float = 1.0
    radius_max_m: float = 20.0
    dropout_fraction: float = 0.1
    query_tuple_samples: int = 500
    index_neighbors: int = 20
    max_candidate_hashes: int = 120
    max_plot_map_points: int = 250_000
    ransac_inlier_threshold_m: float = 0.25
    success_inlier_fraction: float = 0.25
    seed: int = 123


@dataclass(frozen=True)
class MatcherEntry:
    """One matcher row in the app."""

    key: str
    label: str
    tuple_size: int
    context: RecognitionContext
    hash_kind: str
    scale_invariant: bool
    transform_model: str
    min_tuple_span_m: float
    max_tuple_span_m: float


@dataclass(frozen=True)
class WorkbenchState:
    """Data loaded once at app startup."""

    config: WorkbenchConfig
    map_metadata: dict[str, Any]
    map_xy: np.ndarray
    map_point_ids: np.ndarray
    map_tree: cKDTree
    plot_xy: np.ndarray
    plot_sampled: bool
    matchers: dict[str, MatcherEntry]


def run_workbench(config: WorkbenchConfig) -> None:
    """Launch the local Dash server."""

    app = create_workbench_app(config)
    print(f"Starting interactive workbench at http://{config.host}:{config.port}")
    app.run(host=config.host, port=config.port, debug=config.debug)


def create_workbench_app(config: WorkbenchConfig) -> Dash:
    """Create the Dash app without starting the server."""

    state = load_workbench_state(config)
    app = Dash(__name__, assets_folder=str(Path(__file__).parent / "assets"))
    app.title = "Ellipse Recog Workbench"
    initial_center = _default_center(state)
    initial_query = make_query_state(state, initial_center, config.initial_radius_m, config.dropout_fraction)
    app.layout = _layout(state, initial_query)
    _register_callbacks(app, state)
    return app


def load_workbench_state(config: WorkbenchConfig) -> WorkbenchState:
    """Load map data and both matcher indices once."""

    map_metadata = read_map_metadata(config.dataset)
    full_map = read_all_points(config.dataset)
    map_xy = np.column_stack([column_numpy(full_map, "x"), column_numpy(full_map, "y")]).astype(np.float64)
    map_point_ids = column_numpy(full_map, "point_id").astype(np.uint64)
    map_tree = cKDTree(map_xy) if len(map_xy) else cKDTree(np.zeros((1, 2), dtype=np.float64))
    sample = read_map_sample(config.dataset, max_points=config.max_plot_map_points, seed=config.seed)
    plot_xy = np.column_stack([column_numpy(sample, "x"), column_numpy(sample, "y")]).astype(np.float64)
    plot_sampled = len(plot_xy) < len(map_xy)

    ellipse_index = load_index(config.ellipse_index)
    quad_index = load_index(config.quad_index)
    validate_app_indices(map_metadata, ellipse_index.metadata, quad_index.metadata)

    ellipse_scale_invariant = bool(ellipse_index.metadata.get("scale_invariant", False))
    ellipse_context = RecognitionContext(
        dataset_dir=config.dataset,
        index_dir=config.ellipse_index,
        query_dir=None,
        index=ellipse_index,
        map_xy=map_xy,
        map_point_ids=map_point_ids,
        map_tree=map_tree,
    )
    quad_context = RecognitionContext(
        dataset_dir=config.dataset,
        index_dir=config.quad_index,
        query_dir=None,
        index=quad_index,
        map_xy=map_xy,
        map_point_ids=map_point_ids,
        map_tree=map_tree,
    )
    matchers = {
        "ellipse5": MatcherEntry(
            key="ellipse5",
            label="Ellipse quintuple",
            tuple_size=5,
            context=ellipse_context,
            hash_kind="ellipse5",
            scale_invariant=ellipse_scale_invariant,
            transform_model="sim2" if ellipse_scale_invariant else "se2",
            min_tuple_span_m=float(ellipse_index.metadata.get("config", {}).get("min_tuple_span_m", 1.0)),
            max_tuple_span_m=float(ellipse_index.metadata.get("config", {}).get("max_tuple_span_m", 8.0)),
        ),
        "quad4": MatcherEntry(
            key="quad4",
            label="Astrometry quad",
            tuple_size=4,
            context=quad_context,
            hash_kind="quad4",
            scale_invariant=True,
            transform_model="se2",
            min_tuple_span_m=float(quad_index.metadata.get("config", {}).get("min_tuple_span_m", 1.0)),
            max_tuple_span_m=float(quad_index.metadata.get("config", {}).get("max_tuple_span_m", 8.0)),
        ),
    }
    return WorkbenchState(
        config=config,
        map_metadata=map_metadata,
        map_xy=map_xy,
        map_point_ids=map_point_ids,
        map_tree=map_tree,
        plot_xy=plot_xy,
        plot_sampled=plot_sampled,
        matchers=matchers,
    )


def validate_app_indices(
    map_metadata: dict[str, Any],
    ellipse_index_metadata: dict[str, Any],
    quad_index_metadata: dict[str, Any],
) -> None:
    """Validate that both indices are compatible with the app and dataset."""

    map_id = map_metadata.get("map_id")
    checks = [
        ("ellipse index", ellipse_index_metadata, "ellipse5"),
        ("Astrometry index", quad_index_metadata, "quad4"),
    ]
    for label, metadata, expected_kind in checks:
        actual_kind = metadata.get("hash_kind")
        if actual_kind != expected_kind:
            raise ValueError(f"{label} must have hash_kind={expected_kind!r}; found {actual_kind!r}")
        source_map_id = metadata.get("source_map_id")
        if source_map_id != map_id:
            raise ValueError(
                f"{label} source_map_id={source_map_id!r} does not match dataset map_id={map_id!r}"
            )

    canonicalization = ellipse_index_metadata.get("hash_canonicalization")
    if canonicalization != ELLIPSE_HASH_CANONICALIZATION:
        raise ValueError(
            "ellipse index was built with an old or missing canonicalization. "
            "Rebuild it with the current code so metadata has "
            f"hash_canonicalization={ELLIPSE_HASH_CANONICALIZATION!r}."
        )


def make_query_state(
    state: WorkbenchState,
    center: tuple[float, float],
    radius_m: float,
    dropout_fraction: float,
) -> dict[str, Any]:
    """Create a dynamic query crop around a map point selected in the app."""

    radius_m = float(radius_m)
    dropout_fraction = float(dropout_fraction)
    crop_indices = np.asarray(
        state.map_tree.query_ball_point(np.asarray(center, dtype=np.float64), radius_m),
        dtype=np.int64,
    )
    if len(crop_indices):
        crop_indices = crop_indices[np.argsort(state.map_point_ids[crop_indices], kind="stable")]
    crop_xy = state.map_xy[crop_indices] if len(crop_indices) else np.empty((0, 2), dtype=np.float64)
    point_ids = state.map_point_ids[crop_indices] if len(crop_indices) else np.array([], dtype=np.uint64)
    rng = np.random.default_rng(_query_seed(state.config.seed, center, radius_m, dropout_fraction))
    active = rng.random(len(crop_xy)) >= dropout_fraction if len(crop_xy) else np.zeros(0, dtype=bool)
    rotation_rad = float(rng.uniform(-math.pi, math.pi))
    query_state = {
        "center": [float(center[0]), float(center[1])],
        "radius_m": radius_m,
        "dropout_fraction": dropout_fraction,
        "rotation_rad": rotation_rad,
        "crop_indices": crop_indices.astype(int).tolist(),
        "point_ids": point_ids.astype(int).tolist(),
        "map_xy": crop_xy.astype(float).tolist(),
        "active_mask": active.astype(bool).tolist(),
    }
    return recompute_query_local(query_state)


def recompute_query_local(query_state: dict[str, Any]) -> dict[str, Any]:
    """Recenter all cropped points at the active-set centroid and apply fixed rotation."""

    crop_xy = np.asarray(query_state.get("map_xy", []), dtype=np.float64)
    active = np.asarray(query_state.get("active_mask", []), dtype=bool)
    if len(crop_xy) == 0:
        query_state["local_xy"] = []
        query_state["active_count"] = 0
        query_state["centroid_map_m"] = list(query_state.get("center", [0.0, 0.0]))
        return query_state
    if len(active) != len(crop_xy):
        active = np.ones(len(crop_xy), dtype=bool)
        query_state["active_mask"] = active.astype(bool).tolist()
    centroid = crop_xy[active].mean(axis=0) if np.any(active) else crop_xy.mean(axis=0)
    angle = float(query_state.get("rotation_rad", 0.0))
    cos_t = math.cos(angle)
    sin_t = math.sin(angle)
    centered = crop_xy - centroid
    rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    local_xy = centered @ rotation.T
    query_state["local_xy"] = local_xy.astype(float).tolist()
    query_state["active_count"] = int(np.count_nonzero(active))
    query_state["centroid_map_m"] = centroid.astype(float).tolist()
    return query_state


def _layout(state: WorkbenchState, initial_query: dict[str, Any]) -> html.Div:
    sample_note = (
        f"plot sampled {len(state.plot_xy):,}/{len(state.map_xy):,} points; recognition uses the full map"
        if state.plot_sampled
        else f"plotting all {len(state.map_xy):,} map points"
    )
    return html.Div(
        [
            dcc.Store(id="query-state", data=initial_query),
            dcc.Store(id="search-results", data={}),
            html.Div(
                [
                    html.H1("Interactive Place Recognition Workbench"),
                    html.Div(sample_note, id="data-scale-note", className="status-note"),
                ],
                className="header",
            ),
            html.Div(
                [
                    html.Label("Query radius [m]"),
                    dcc.Slider(
                        id="radius-slider",
                        min=state.config.radius_min_m,
                        max=state.config.radius_max_m,
                        step=0.25,
                        value=state.config.initial_radius_m,
                        marks=None,
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                    html.Label("Dropout fraction"),
                    dcc.Slider(
                        id="dropout-slider",
                        min=0.0,
                        max=0.95,
                        step=0.01,
                        value=state.config.dropout_fraction,
                        marks=None,
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                    html.Button("Search", id="search-button", n_clicks=0),
                ],
                className="controls",
            ),
            html.Div(
                [
                    dcc.Graph(id="map-graph", figure=_map_figure(state, initial_query), config={"scrollZoom": True}),
                    EventListener(
                        dcc.Graph(
                            id="query-graph",
                            figure=_query_figure(initial_query),
                            config={"scrollZoom": True, "displayModeBar": True},
                        ),
                        id="query-context-menu",
                        events=[{"event": "contextmenu", "props": ["clientX", "clientY"]}],
                    ),
                ],
                className="top-grid",
            ),
            html.Div(id="search-status"),
            html.Div([_matcher_row(state.matchers["ellipse5"]), _matcher_row(state.matchers["quad4"])], id="results"),
        ],
        className="workbench",
        style={"fontFamily": "Inter, system-ui, sans-serif", "padding": "18px"},
    )


def _matcher_row(entry: MatcherEntry) -> html.Details:
    return html.Details(
        [
            html.Summary(entry.label),
            html.Div(
                [
                    dcc.Dropdown(id=f"{entry.key}-candidate-dropdown", clearable=False),
                    html.Div(id=f"{entry.key}-hash-details", className="hash-details"),
                    dcc.Checklist(
                        id=f"{entry.key}-line-toggle",
                        options=[{"label": "show tuple vertex guides", "value": "lines"}],
                        value=[],
                    ),
                    html.Div(id=f"{entry.key}-status", className="matcher-status"),
                ],
                className="matcher-controls",
            ),
            html.Div(
                [
                    dcc.Graph(id=f"{entry.key}-query-result", config={"scrollZoom": True}),
                    dcc.Graph(id=f"{entry.key}-map-result", config={"scrollZoom": True}),
                ],
                className="matcher-grid",
            ),
        ],
        open=True,
        className="matcher-row",
    )


def _register_callbacks(app: Dash, state: WorkbenchState) -> None:
    @app.callback(
        Output("query-state", "data"),
        Input("map-graph", "clickData"),
        Input("radius-slider", "value"),
        Input("dropout-slider", "value"),
        Input("query-context-menu", "event"),
        State("query-state", "data"),
        State("query-graph", "hoverData"),
        prevent_initial_call=False,
    )
    def update_query_state(
        map_click: dict[str, Any] | None,
        radius_m: float,
        dropout_fraction: float,
        context_event: dict[str, Any] | None,
        current: dict[str, Any] | None,
        hover_data: dict[str, Any] | None,
    ) -> dict[str, Any]:
        triggered = {str(ctx.triggered_id)} if ctx.triggered_id is not None else set()
        current = current or make_query_state(state, _default_center(state), radius_m, dropout_fraction)
        if "query-context-menu" in triggered and context_event:
            toggled = _toggle_hovered_query_point(current, hover_data)
            return recompute_query_local(toggled)
        if "map-graph" in triggered and map_click and map_click.get("points"):
            point = map_click["points"][0]
            center = (float(point["x"]), float(point["y"]))
        else:
            center_values = current.get("center", _default_center(state))
            center = (float(center_values[0]), float(center_values[1]))
        return make_query_state(state, center, float(radius_m), float(dropout_fraction))

    @app.callback(
        Output("map-graph", "figure"),
        Output("query-graph", "figure"),
        Input("query-state", "data"),
    )
    def update_top_figures(query_state: dict[str, Any]) -> tuple[go.Figure, go.Figure]:
        return _map_figure(state, query_state), _query_figure(query_state)

    @app.callback(
        Output("search-results", "data"),
        Output("search-status", "children"),
        Input("search-button", "n_clicks"),
        State("query-state", "data"),
        prevent_initial_call=True,
    )
    def run_search(n_clicks: int, query_state: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if not n_clicks:
            return no_update, ""
        results = _search_all_matchers(state, query_state)
        messages = [f"{payload['label']}: {payload['status']}" for payload in results.values()]
        return results, " | ".join(messages)

    @app.callback(
        Output("ellipse5-candidate-dropdown", "options"),
        Output("ellipse5-candidate-dropdown", "value"),
        Output("ellipse5-hash-details", "children"),
        Output("ellipse5-status", "children"),
        Output("ellipse5-query-result", "figure"),
        Output("ellipse5-map-result", "figure"),
        Output("quad4-candidate-dropdown", "options"),
        Output("quad4-candidate-dropdown", "value"),
        Output("quad4-hash-details", "children"),
        Output("quad4-status", "children"),
        Output("quad4-query-result", "figure"),
        Output("quad4-map-result", "figure"),
        Input("search-results", "data"),
        Input("ellipse5-candidate-dropdown", "value"),
        Input("ellipse5-line-toggle", "value"),
        Input("quad4-candidate-dropdown", "value"),
        Input("quad4-line-toggle", "value"),
        State("query-state", "data"),
    )
    def render_results(
        results: dict[str, Any] | None,
        ellipse_value: int | None,
        ellipse_line_toggle: list[str] | None,
        quad_value: int | None,
        quad_line_toggle: list[str] | None,
        query_state: dict[str, Any],
    ) -> tuple[Any, ...]:
        results = results or {}
        ellipse_rendered = _render_matcher_result(
            state,
            query_state,
            results.get("ellipse5"),
            selected_candidate_id=ellipse_value,
            show_lines=bool(ellipse_line_toggle),
            matcher_key="ellipse5",
        )
        quad_rendered = _render_matcher_result(
            state,
            query_state,
            results.get("quad4"),
            selected_candidate_id=quad_value,
            show_lines=bool(quad_line_toggle),
            matcher_key="quad4",
        )
        return (*ellipse_rendered, *quad_rendered)


def _search_all_matchers(state: WorkbenchState, query_state: dict[str, Any]) -> dict[str, Any]:
    active_xy = _active_local_xy(query_state)
    results: dict[str, Any] = {}
    for key, entry in state.matchers.items():
        if len(active_xy) < entry.tuple_size:
            results[key] = {
                "label": entry.label,
                "status": f"too few active points ({len(active_xy)}/{entry.tuple_size})",
                "result": None,
            }
            continue
        config = RecognitionConfig(
            hash_kind=entry.hash_kind,
            scale_invariant=entry.scale_invariant,
            transform_model=entry.transform_model,
            min_tuple_span_m=entry.min_tuple_span_m,
            max_tuple_span_m=entry.max_tuple_span_m,
            query_tuple_samples=state.config.query_tuple_samples,
            index_neighbors=state.config.index_neighbors,
            ransac_inlier_threshold_m=state.config.ransac_inlier_threshold_m,
            success_inlier_fraction=state.config.success_inlier_fraction,
            seed=state.config.seed,
        )
        try:
            result = recognize_query_xy(
                entry.context,
                query_id=0,
                query_xy=active_xy,
                config=config,
                include_diagnostics=True,
            )
        except (HashingError, ValueError) as exc:
            results[key] = {"label": entry.label, "status": str(exc), "result": None}
            continue
        result["best_hash"] = _best_hash_candidate(result)
        result["candidates"] = _selected_result_candidates(result, state.config.max_candidate_hashes)
        best = result.get("best")
        if best:
            status = (
                f"{result['tested_candidates']} candidates, best inlier fraction "
                f"{best['inlier_fraction']:.3f}, hash distance {best['hash_distance']:.4g}"
            )
        else:
            status = f"{result['tested_candidates']} candidates, no valid match"
        results[key] = {"label": entry.label, "status": status, "result": result}
    return results


def _selected_result_candidates(result: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    candidates = list(result.get("candidates", []))
    if not candidates:
        return []
    candidates.sort(
        key=lambda candidate: (
            -int(candidate.get("inlier_count", 0)),
            float(candidate.get("hash_distance", float("inf"))),
            int(candidate.get("candidate_id", 0)),
        )
    )
    selected = candidates[: max(limit, 0)]
    best = result.get("best")
    best_hash = result.get("best_hash")
    if best is not None and all(int(candidate["candidate_id"]) != int(best["candidate_id"]) for candidate in selected):
        selected = [best, *selected[: max(limit - 1, 0)]]
    if best_hash is not None and all(
        int(candidate["candidate_id"]) != int(best_hash["candidate_id"]) for candidate in selected
    ):
        selected = [best_hash, *selected[: max(limit - 1, 0)]]
    selected.sort(
        key=lambda candidate: (
            -int(candidate.get("inlier_count", 0)),
            float(candidate.get("hash_distance", float("inf"))),
            int(candidate.get("candidate_id", 0)),
        )
    )
    return selected


def _best_hash_candidate(result: dict[str, Any]) -> dict[str, Any] | None:
    candidates = list(result.get("candidates", []))
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda candidate: (
            float(candidate.get("hash_distance", float("inf"))),
            -int(candidate.get("inlier_count", 0)),
            int(candidate.get("candidate_id", 0)),
        ),
    )


def _render_matcher_result(
    state: WorkbenchState,
    query_state: dict[str, Any],
    payload: dict[str, Any] | None,
    *,
    selected_candidate_id: int | None,
    show_lines: bool,
    matcher_key: str,
) -> tuple[list[dict[str, Any]], int | None, Any, str, go.Figure, go.Figure]:
    query_xy = _active_local_xy(query_state)
    query_fig = _result_query_figure(query_xy)
    map_fig = _result_map_figure(state, query_state)
    entry = state.matchers[matcher_key]
    if not payload or payload.get("result") is None:
        return [], None, "", payload.get("status", "press Search") if payload else "press Search", query_fig, map_fig

    result = payload["result"]
    candidates = list(result.get("candidates", []))
    best_inlier_id = int(result["best"]["candidate_id"]) if result.get("best") is not None else None
    best_hash_id = int(result["best_hash"]["candidate_id"]) if result.get("best_hash") is not None else None
    options = [
        _candidate_option(candidate, best_inlier_id=best_inlier_id, best_hash_id=best_hash_id)
        for candidate in candidates
    ]
    if not candidates:
        return options, None, "", payload["status"], query_fig, map_fig
    if selected_candidate_id is None or selected_candidate_id not in {int(c["candidate_id"]) for c in candidates}:
        best = result.get("best")
        selected_candidate_id = int(best["candidate_id"]) if best else int(candidates[0]["candidate_id"])
    selected = None
    for candidate in candidates:
        if int(candidate["candidate_id"]) == int(selected_candidate_id):
            selected = candidate
            break

    for candidate in candidates:
        _add_candidate_to_result_figures(
            query_fig,
            map_fig,
            candidate,
            query_xy,
            entry.hash_kind,
            selected_candidate_id=selected_candidate_id,
        )
    if selected is not None:
        _add_selected_candidate_overlays(query_fig, map_fig, selected, show_lines=show_lines)
    hash_details = _selected_hash_details(selected, entry) if selected is not None else ""
    return options, selected_candidate_id, hash_details, payload["status"], query_fig, map_fig


def _add_candidate_to_result_figures(
    query_fig: go.Figure,
    map_fig: go.Figure,
    candidate: dict[str, Any],
    query_xy: np.ndarray,
    hash_kind: str,
    *,
    selected_candidate_id: int | None,
) -> None:
    geometries = _candidate_hash_geometries(candidate, query_xy, hash_kind)
    if geometries is None:
        return
    map_geometry, query_geometry, _ = geometries
    selected = int(candidate["candidate_id"]) == selected_candidate_id
    success = bool(candidate.get("successful", False))
    color = "rgba(20,140,60,0.95)" if success else "rgba(210,40,40,0.90)"
    if not selected:
        color = "rgba(125,125,125,0.25)"
    width = 4 if selected else 1.4
    opacity = 1.0 if selected else 0.45
    mode = "lines+markers" if hash_kind == "quad4" else "lines"
    query_fig.add_trace(
        go.Scatter(
            x=query_geometry[:, 0],
            y=query_geometry[:, 1],
            mode=mode,
            line={"color": color, "width": width},
            marker={"color": color, "size": 7},
            opacity=opacity,
            name=f"candidate {candidate['candidate_id']}",
            showlegend=False,
        )
    )
    map_fig.add_trace(
        go.Scatter(
            x=map_geometry[:, 0],
            y=map_geometry[:, 1],
            mode=mode,
            line={"color": color, "width": width},
            marker={"color": color, "size": 7},
            opacity=opacity,
            name=f"candidate {candidate['candidate_id']}",
            showlegend=False,
        )
    )


def _add_selected_candidate_overlays(
    query_fig: go.Figure,
    map_fig: go.Figure,
    candidate: dict[str, Any],
    *,
    show_lines: bool,
) -> None:
    transformed = np.asarray(candidate.get("transformed_query_xy", []), dtype=np.float64)
    if len(transformed):
        map_fig.add_trace(
            go.Scatter(
                x=transformed[:, 0],
                y=transformed[:, 1],
                mode="markers",
                marker={"symbol": "circle-open", "size": 8, "color": "royalblue", "line": {"width": 1.5}},
                name="transformed query",
                showlegend=False,
            )
        )
        tuple_query_indices = [
            int(vertex["query_index"])
            for vertex in candidate.get("matched_tuple_vertices", [])
            if 0 <= int(vertex.get("query_index", -1)) < len(transformed)
        ]
        if tuple_query_indices:
            tuple_points = transformed[np.asarray(tuple_query_indices, dtype=np.int64)]
            map_fig.add_trace(
                go.Scatter(
                    x=tuple_points[:, 0],
                    y=tuple_points[:, 1],
                    mode="markers",
                    marker={"symbol": "x", "size": 10, "color": "royalblue", "line": {"width": 2.5}},
                    name="selected query hash vertices",
                    showlegend=False,
                )
            )
        inlier_mask = np.asarray(candidate.get("inlier_mask", []), dtype=bool)
        if len(inlier_mask) == len(transformed) and np.any(inlier_mask):
            inliers = transformed[inlier_mask]
            map_fig.add_trace(
                go.Scatter(
                    x=inliers[:, 0],
                    y=inliers[:, 1],
                    mode="markers",
                    marker={"symbol": "circle-open", "size": 14, "color": "green", "line": {"width": 2.5}},
                    name="consensus inliers",
                    showlegend=False,
                )
            )
    if show_lines:
        vertices = candidate.get("matched_tuple_vertices", [])
        for vertex in vertices:
            label = str(int(vertex["rank"]) + 1)
            qx, qy = vertex["query_xy"]
            mx, my = vertex["map_xy"]
            query_fig.add_trace(
                go.Scatter(
                    x=[qx],
                    y=[qy],
                    mode="markers+text",
                    text=[label],
                    textposition="top center",
                    marker={"symbol": "circle-open", "size": 15, "color": "dodgerblue", "line": {"width": 2}},
                    showlegend=False,
                    name="tuple vertex guide",
                )
            )
            map_fig.add_trace(
                go.Scatter(
                    x=[mx],
                    y=[my],
                    mode="markers+text",
                    text=[label],
                    textposition="top center",
                    marker={"symbol": "circle-open", "size": 15, "color": "dodgerblue", "line": {"width": 2}},
                    showlegend=False,
                    name="tuple vertex guide",
                )
            )


def _map_figure(state: WorkbenchState, query_state: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=state.plot_xy[:, 0] if len(state.plot_xy) else [],
            y=state.plot_xy[:, 1] if len(state.plot_xy) else [],
            mode="markers",
            marker={"size": 4, "color": "rgba(30,30,30,0.45)"},
            name="map points",
        )
    )
    center = np.asarray(query_state.get("center", _default_center(state)), dtype=np.float64)
    radius = float(query_state.get("radius_m", state.config.initial_radius_m))
    fig.add_shape(
        type="circle",
        x0=float(center[0] - radius),
        x1=float(center[0] + radius),
        y0=float(center[1] - radius),
        y1=float(center[1] + radius),
        line={"color": "crimson", "width": 3},
        layer="above",
    )
    fig.add_trace(
        go.Scatter(
            x=[center[0]],
            y=[center[1]],
            mode="markers",
            marker={"symbol": "cross", "size": 15, "color": "crimson", "line": {"width": 3}},
            name="query center",
        )
    )
    width_m = float(state.map_metadata["config"]["width_m"])
    height_m = float(state.map_metadata["config"]["height_m"])
    fig.update_layout(title="Map", template="plotly_white", margin={"l": 35, "r": 10, "t": 45, "b": 35})
    fig.update_xaxes(title="x [m]", range=[0, width_m])
    fig.update_yaxes(title="y [m]", range=[0, height_m], scaleanchor="x", scaleratio=1)
    return fig


def _query_figure(query_state: dict[str, Any]) -> go.Figure:
    local_xy = np.asarray(query_state.get("local_xy", []), dtype=np.float64)
    active = np.asarray(query_state.get("active_mask", []), dtype=bool)
    colors = np.where(active, "black", "red").tolist() if len(local_xy) else []
    customdata = np.arange(len(local_xy), dtype=int).tolist()
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=local_xy[:, 0] if len(local_xy) else [],
            y=local_xy[:, 1] if len(local_xy) else [],
            mode="markers",
            marker={"size": 7, "color": colors},
            customdata=customdata,
            name="query points",
        )
    )
    radius = max(float(query_state.get("radius_m", 5.0)), 1.0)
    fig.update_layout(
        title=f"Query ({int(query_state.get('active_count', 0))} active)",
        template="plotly_white",
        margin={"l": 35, "r": 10, "t": 45, "b": 35},
        uirevision="query",
    )
    fig.update_xaxes(title="x local [m]", range=[-1.15 * radius, 1.15 * radius])
    fig.update_yaxes(title="y local [m]", range=[-1.15 * radius, 1.15 * radius], scaleanchor="x", scaleratio=1)
    return fig


def _result_query_figure(query_xy: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=query_xy[:, 0] if len(query_xy) else [],
            y=query_xy[:, 1] if len(query_xy) else [],
            mode="markers",
            marker={"size": 7, "color": "black"},
            name="active query",
        )
    )
    fig.update_layout(title="Query hashes", template="plotly_white", margin={"l": 35, "r": 10, "t": 45, "b": 35})
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _result_map_figure(state: WorkbenchState, query_state: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=state.plot_xy[:, 0] if len(state.plot_xy) else [],
            y=state.plot_xy[:, 1] if len(state.plot_xy) else [],
            mode="markers",
            marker={"size": 4, "color": "rgba(30,30,30,0.28)"},
            name="map",
        )
    )
    center = np.asarray(query_state.get("center", _default_center(state)), dtype=np.float64)
    radius = float(query_state.get("radius_m", state.config.initial_radius_m))
    fig.add_shape(
        type="circle",
        x0=float(center[0] - radius),
        x1=float(center[0] + radius),
        y0=float(center[1] - radius),
        y1=float(center[1] + radius),
        line={"color": "rgba(220,20,60,0.55)", "width": 2},
        layer="above",
    )
    fig.update_layout(title="Map matches", template="plotly_white", margin={"l": 35, "r": 10, "t": 45, "b": 35})
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _active_local_xy(query_state: dict[str, Any]) -> np.ndarray:
    local_xy = np.asarray(query_state.get("local_xy", []), dtype=np.float64)
    active = np.asarray(query_state.get("active_mask", []), dtype=bool)
    if len(local_xy) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if len(active) != len(local_xy):
        active = np.ones(len(local_xy), dtype=bool)
    return local_xy[active]


def _toggle_hovered_query_point(
    query_state: dict[str, Any],
    hover_data: dict[str, Any] | None,
) -> dict[str, Any]:
    if not hover_data or not hover_data.get("points"):
        return dict(query_state)
    point = hover_data["points"][0]
    idx = point.get("customdata")
    if idx is None:
        return dict(query_state)
    idx = int(idx)
    active = list(query_state.get("active_mask", []))
    if 0 <= idx < len(active):
        active[idx] = not bool(active[idx])
    updated = dict(query_state)
    updated["active_mask"] = active
    return updated


def _candidate_option(
    candidate: dict[str, Any],
    *,
    best_inlier_id: int | None,
    best_hash_id: int | None,
) -> dict[str, Any]:
    status = "ok" if bool(candidate.get("successful", False)) else "fail"
    candidate_id = int(candidate["candidate_id"])
    tags: list[str] = []
    if candidate_id == best_inlier_id:
        tags.append("[best_inlier]")
    if candidate_id == best_hash_id:
        tags.append("[best_hash]")
    prefix = " ".join(tags)
    if prefix:
        prefix += " "
    return {
        "label": (
            f"{prefix}#{candidate_id} {status} | "
            f"inliers {int(candidate.get('inlier_count', 0))} | "
            f"frac {float(candidate.get('inlier_fraction', 0.0)):.3f} | "
            f"d={float(candidate.get('hash_distance', float('nan'))):.4g}"
        ),
        "value": candidate_id,
    }


def _selected_hash_details(candidate: dict[str, Any], entry: MatcherEntry) -> html.Div:
    dimensions = entry.context.index.metadata.get("hash_dimensions", [])
    query_hash = candidate.get("query_raw_hash", [])
    index_hash = candidate.get("index_raw_hash", [])
    query_text = _format_hash_row("query hash", dimensions, query_hash)
    index_text = _format_hash_row("index hash", dimensions, index_hash)
    return html.Div(
        [
            html.Div(query_text),
            html.Div(index_text),
        ],
        className="hash-details-inner",
    )


def _format_hash_row(label: str, dimensions: list[str], values: list[float]) -> str:
    if not values:
        return f"{label}: n/a"
    pairs: list[str] = []
    for idx, value in enumerate(values):
        name = dimensions[idx] if idx < len(dimensions) else f"h{idx}"
        pairs.append(f"{name}={float(value):.6g}")
    return f"{label}: " + ", ".join(pairs)


def _query_seed(seed: int, center: tuple[float, float], radius_m: float, dropout_fraction: float) -> int:
    payload = f"{seed}:{center[0]:.3f}:{center[1]:.3f}:{radius_m:.3f}:{dropout_fraction:.4f}".encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=8).digest(), "little") % (2**32)


def _default_center(state: WorkbenchState) -> tuple[float, float]:
    config = state.map_metadata["config"]
    return float(config["width_m"]) / 2.0, float(config["height_m"]) / 2.0


def _geometry_for_hash_kind(hash_kind: str, points: np.ndarray) -> np.ndarray:
    if hash_kind == "ellipse5":
        return ellipse_curve_from_quintuple(points)
    if hash_kind == "quad4":
        return _quad_polygon_from_ordered_tuple(points)
    raise ValueError(f"unsupported hash kind: {hash_kind}")
