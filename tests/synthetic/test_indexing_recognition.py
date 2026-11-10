from pathlib import Path

import pytest
import numpy as np

from ellipse_recog.synthetic.legacy2d.config import EllipseMatcherConfig, IndexConfig, MapConfig, RecognitionConfig
from ellipse_recog.synthetic.legacy2d.generation import generate_ground_truth_map
from ellipse_recog.synthetic.legacy2d.indexing import build_index, load_index
from ellipse_recog.synthetic.legacy2d.recognition import _validate_index_compatibility
from ellipse_recog.synthetic.legacy2d.recognition import _validate_source_map
from ellipse_recog.synthetic.legacy2d.recognition import estimate_transform, apply_transform
from ellipse_recog.synthetic.legacy2d.indexing import sample_index_tuples


def test_scale_invariant_index_metadata_and_kd_dimensions(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    index_dir = tmp_path / "index"
    generate_ground_truth_map(
        dataset_dir,
        MapConfig(width_m=10, height_m=10, rho=2.0, tile_size_m=5, seed=11),
    )

    metadata = build_index(
        dataset_dir,
        index_dir,
        IndexConfig(
            hash_kind="ellipse5",
            gamma=1.0,
            min_tuple_span_m=0.5,
            max_tuple_span_m=5.0,
            seed=12,
            ellipse=EllipseMatcherConfig(scale_invariant=True),
        ),
    )
    loaded = load_index(index_dir)

    assert metadata["scale_invariant"] is True
    assert metadata["hash_dimensions"] == [
        "log_axis_ratio",
        "arc_fraction_0",
        "arc_fraction_1",
        "arc_fraction_2",
        "arc_fraction_3",
        "arc_fraction_4",
    ]
    assert loaded.normalized_hashes.shape[1] == 6
    assert "focal_distance_m" in metadata["diagnostic_columns"]


def test_recognition_config_requires_matching_scale_mode() -> None:
    index_metadata = {"hash_kind": "ellipse5", "scale_invariant": True}

    _validate_index_compatibility(
        index_metadata,
        RecognitionConfig(hash_kind="ellipse5", scale_invariant=True, transform_model="sim2"),
    )
    with pytest.raises(ValueError, match="scale_invariant"):
        _validate_index_compatibility(
            index_metadata,
            RecognitionConfig(hash_kind="ellipse5", scale_invariant=False),
        )


def test_sim2_guardrails_for_ellipse_modes() -> None:
    RecognitionConfig(hash_kind="ellipse5", scale_invariant=True, transform_model="sim2").validate()
    RecognitionConfig(hash_kind="quad4", scale_invariant=False, transform_model="sim2").validate()
    with pytest.raises(ValueError, match="Sim2"):
        RecognitionConfig(hash_kind="ellipse5", scale_invariant=False, transform_model="sim2").validate()


def test_impossible_sampling_budget_terminates() -> None:
    coords = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    config = IndexConfig(hash_kind="quad4", gamma=10, min_tuple_span_m=0.5,
                         max_tuple_span_m=2, max_sample_attempts=5)
    assert len(sample_index_tuples(coords, config)) == 1
    assert sample_index_tuples(coords * 100, config) == []


def test_recognition_rejects_mismatched_map_provenance() -> None:
    with pytest.raises(ValueError, match="source_map_id"):
        _validate_source_map({"source_map_id": "map_a"}, {"map_id": "map_b"}, "index")
    _validate_source_map({"source_map_id": "map_a"}, {"map_id": "map_a"}, "query set")


def test_sim2_reflection_corrected_scale_minimizes_residual() -> None:
    source = np.array([[-2., -1.], [-2., 1.], [2., -1.], [2., 1.]])
    target = source * [1., -1.]
    transform = estimate_transform(source, target, model="sim2")
    assert transform["scale"] == pytest.approx(0.6)
    assert np.linalg.det(transform["rotation"]) == pytest.approx(1)
    fitted_error = np.sum((apply_transform(source, transform) - target)**2)
    assert fitted_error < np.sum((source - target)**2)
