from __future__ import annotations

import numpy as np
import pytest

from ellipse_recog.synthetic.legacy2d.app import (
    WorkbenchConfig,
    create_workbench_app,
    load_workbench_state,
    make_query_state,
    recompute_query_local,
    validate_app_indices,
)
from ellipse_recog.synthetic.legacy2d.config import EllipseMatcherConfig, IndexConfig, MapConfig, RecognitionConfig
from ellipse_recog.synthetic.legacy2d.ellipse_matcher import ELLIPSE_HASH_CANONICALIZATION
from ellipse_recog.synthetic.legacy2d.generation import generate_ground_truth_map
from ellipse_recog.synthetic.legacy2d.indexing import build_index
from ellipse_recog.synthetic.legacy2d.recognition import recognize_query_xy


def _fixture(tmp_path):
    dataset = tmp_path / "dataset"
    ellipse_index = tmp_path / "ellipse"
    quad_index = tmp_path / "quad"
    generate_ground_truth_map(
        dataset,
        MapConfig(width_m=18.0, height_m=18.0, rho=3.0, tile_size_m=6.0, seed=11),
        overwrite=True,
    )
    common = {
        "gamma": 1.0,
        "min_tuple_span_m": 0.8,
        "max_tuple_span_m": 6.0,
        "max_sampling_rounds": 2,
        "seed": 12,
    }
    build_index(
        dataset,
        ellipse_index,
        IndexConfig(hash_kind="ellipse5", ellipse=EllipseMatcherConfig(scale_invariant=False), **common),
        overwrite=True,
    )
    build_index(dataset, quad_index, IndexConfig(hash_kind="quad4", **common), overwrite=True)
    return dataset, ellipse_index, quad_index


def test_app_startup_validation_rejects_old_ellipse_index(tmp_path) -> None:
    dataset, ellipse_index, quad_index = _fixture(tmp_path)
    state = load_workbench_state(
        WorkbenchConfig(dataset=dataset, ellipse_index=ellipse_index, quad_index=quad_index, max_plot_map_points=1000)
    )
    ellipse_metadata = dict(state.matchers["ellipse5"].context.index.metadata)
    quad_metadata = dict(state.matchers["quad4"].context.index.metadata)
    ellipse_metadata.pop("hash_canonicalization", None)

    with pytest.raises(ValueError, match="Rebuild"):
        validate_app_indices(state.map_metadata, ellipse_metadata, quad_metadata)

    ellipse_metadata["hash_canonicalization"] = ELLIPSE_HASH_CANONICALIZATION
    validate_app_indices(state.map_metadata, ellipse_metadata, quad_metadata)


def test_dynamic_query_state_dropout_manual_toggle_and_centering(tmp_path) -> None:
    dataset, ellipse_index, quad_index = _fixture(tmp_path)
    state = load_workbench_state(
        WorkbenchConfig(dataset=dataset, ellipse_index=ellipse_index, quad_index=quad_index, max_plot_map_points=1000)
    )
    query = make_query_state(state, (9.0, 9.0), 5.0, 0.25)
    assert len(query["map_xy"]) > 0
    assert len(query["local_xy"]) == len(query["map_xy"])
    active = np.asarray(query["active_mask"], dtype=bool)
    local = np.asarray(query["local_xy"], dtype=np.float64)
    if np.any(active):
        np.testing.assert_allclose(local[active].mean(axis=0), np.zeros(2), atol=1e-6)

    query["active_mask"][0] = not bool(query["active_mask"][0])
    updated = recompute_query_local(query)
    assert updated["active_mask"][0] == query["active_mask"][0]


def test_in_memory_recognition_returns_inlier_diagnostics(tmp_path) -> None:
    dataset, ellipse_index, quad_index = _fixture(tmp_path)
    state = load_workbench_state(
        WorkbenchConfig(dataset=dataset, ellipse_index=ellipse_index, quad_index=quad_index, max_plot_map_points=1000)
    )
    context = state.matchers["quad4"].context
    query_xy = context.index.tuple_xy[0].copy()
    result = recognize_query_xy(
        context,
        query_id=0,
        query_xy=query_xy,
        config=RecognitionConfig(
            hash_kind="quad4",
            min_tuple_span_m=0.8,
            max_tuple_span_m=6.0,
            query_tuple_samples=1,
            index_neighbors=1,
            seed=1,
        ),
        include_diagnostics=True,
    )
    assert result["best"] is not None
    assert "inlier_mask" in result["best"]
    assert "nearest_map_point_ids" in result["best"]
    assert "matched_tuple_vertices" in result["best"]


def test_dash_layout_contains_workbench_controls(tmp_path) -> None:
    dataset, ellipse_index, quad_index = _fixture(tmp_path)
    app = create_workbench_app(
        WorkbenchConfig(dataset=dataset, ellipse_index=ellipse_index, quad_index=quad_index, max_plot_map_points=1000)
    )
    layout_text = str(app.layout)
    for expected in [
        "map-graph",
        "query-graph",
        "radius-slider",
        "dropout-slider",
        "search-button",
        "ellipse5-candidate-dropdown",
        "quad4-candidate-dropdown",
        "ellipse5-line-toggle",
        "quad4-line-toggle",
    ]:
        assert expected in layout_text
