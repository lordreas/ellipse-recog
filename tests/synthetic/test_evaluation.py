from pathlib import Path

from ellipse_recog.synthetic.legacy2d.config import EvaluationConfig, MapConfig
from ellipse_recog.synthetic.legacy2d.evaluation import run_descriptor_evaluation
from ellipse_recog.synthetic.legacy2d.generation import generate_ground_truth_map


def test_descriptor_evaluation_writes_precision_runtime_report(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    evaluation_dir = tmp_path / "evaluation"
    generate_ground_truth_map(
        dataset_dir,
        MapConfig(width_m=12, height_m=12, rho=3.0, tile_size_m=4, seed=21),
    )

    summary = run_descriptor_evaluation(
        dataset_dir,
        evaluation_dir,
        EvaluationConfig(
            query_count=2,
            crop_radius_m=3.0,
            dropout_fraction=0.0,
            ellipse_gamma=1.0,
            quad_gamma=1.0,
            min_tuple_span_m=0.5,
            max_tuple_span_m=5.0,
            max_sampling_rounds=2,
            query_tuple_samples=8,
            index_neighbors=2,
            show_progress=False,
            seed=22,
        ),
    )

    assert (evaluation_dir / "results.csv").exists()
    assert (evaluation_dir / "summary.json").exists()
    assert (evaluation_dir / "report.md").exists()
    assert set(summary["descriptors"]) == {"ellipse5", "astrometry_quad4"}
    assert "precision" in summary["descriptors"]["ellipse5"]
    assert "per_query_recognition" in summary["descriptors"]["astrometry_quad4"]["runtime"]

    report = (evaluation_dir / "report.md").read_text(encoding="utf-8")
    assert "Precision Summary" in report
    assert "Runtime Summary" in report
    assert "Astrometry quad" in report
    assert "Ellipse quintuple" in report
