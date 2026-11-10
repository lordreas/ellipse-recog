from pathlib import Path

from typer.testing import CliRunner

from ellipse_recog.synthetic.legacy2d.cli import app


def test_cli_smoke_and_visualization(tmp_path: Path) -> None:
    runner = CliRunner()
    dataset_dir = tmp_path / "dataset"
    query_dir = tmp_path / "queries"
    viewer = tmp_path / "viewer.html"

    result = runner.invoke(
        app,
        [
            "generate-map",
            "--out",
            str(dataset_dir),
            "--width-m",
            "20",
            "--height-m",
            "20",
            "--rho",
            "0.8",
            "--tile-size-m",
            "5",
            "--seed",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        app,
        [
            "generate-queries",
            "--dataset",
            str(dataset_dir),
            "--out",
            str(query_dir),
            "--count",
            "2",
            "--crop-radius-m",
            "4",
            "--seed",
            "4",
        ],
    )
    assert result.exit_code == 0, result.output

    index_dir = tmp_path / "index"
    result = runner.invoke(
        app,
        [
            "build-index",
            "--dataset",
            str(dataset_dir),
            "--out",
            str(index_dir),
            "--hash-kind",
            "quad4",
            "--gamma",
            "1",
            "--min-tuple-span-m",
            "1",
            "--max-tuple-span-m",
            "8",
            "--seed",
            "5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Timings" in result.output
    assert "build-index" in result.output

    prediction = tmp_path / "prediction.json"
    result = runner.invoke(
        app,
        [
            "recognize",
            "--dataset",
            str(dataset_dir),
            "--index",
            str(index_dir),
            "--queries",
            str(query_dir),
            "--out",
            str(prediction),
            "--hash-kind",
            "quad4",
            "--transform-model",
            "sim2",
            "--min-tuple-span-m",
            "1",
            "--max-tuple-span-m",
            "8",
            "--query-tuple-samples",
            "10",
            "--index-neighbors",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "compute_tuple_hash" in result.output
    assert prediction.exists()

    result = runner.invoke(
        app,
        [
            "visualize",
            "--dataset",
            str(dataset_dir),
            "--queries",
            str(query_dir),
            "--out",
            str(viewer),
            "--max-map-points",
            "500",
            "--predictions",
            str(prediction),
        ],
    )
    assert result.exit_code == 0, result.output
    assert viewer.exists()
    html = viewer.read_text(encoding="utf-8")
    assert "Predicted query points" in html
    assert "Query ground truth crop" in html
    assert "Ground truth crop points" in html
    assert "Astrometry polygon" in html
    assert "Hash focus" in html
