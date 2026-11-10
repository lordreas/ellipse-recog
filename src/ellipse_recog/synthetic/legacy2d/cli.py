from __future__ import annotations

from pathlib import Path

import typer

from ellipse_recog.synthetic.legacy2d.app import WorkbenchConfig, run_workbench
from ellipse_recog.synthetic.legacy2d.config import (
    EllipseMatcherConfig,
    EvaluationConfig,
    IndexConfig,
    MapConfig,
    QueryConfig,
    RecognitionConfig,
)
from ellipse_recog.synthetic.legacy2d.evaluation import run_descriptor_evaluation
from ellipse_recog.synthetic.legacy2d.generation import generate_ground_truth_map
from ellipse_recog.synthetic.legacy2d.indexing import build_index
from ellipse_recog.synthetic.legacy2d.queries import generate_query_set
from ellipse_recog.synthetic.legacy2d.recognition import recognize_query
from ellipse_recog.synthetic.legacy2d.timing import TimingProfiler
from ellipse_recog.synthetic.legacy2d.visualization import write_viewer


app = typer.Typer(no_args_is_help=True, help="Synthetic place-recognition dataset tools.")


@app.command("benchmark-qpi")
def benchmark_qpi_command(
    out: Path = typer.Option(Path("data/benchmarks/qpi_color"), "--out"),
    map_sizes: str = typer.Option("1000,10000,100000", help="Comma-separated map point counts, increasing."),
    sample_budgets: str = typer.Option("1,2,4,8,16,32,64", help="Comma-separated local quad sample budgets."),
    seeds: str = typer.Option("10,20,30", help="Comma-separated independent map seeds."),
    queries_per_seed: int = typer.Option(30, help="Held-out in-map queries per seed."),
    negative_queries: int = typer.Option(10, help="Held-out absent-place queries per seed."),
    calibration_queries: int = typer.Option(20, help="In-map calibration queries per seed."),
    calibration_negatives: int = typer.Option(10, help="Absent-place calibration queries per seed."),
    map_plot_samples: int = typer.Option(8, help="Budget used for map-size and PR plots."),
    density: float = typer.Option(1.0, help="Points per square meter; constant across map sizes."),
    crop_radius_m: float = typer.Option(4.0),
    dropout: float = typer.Option(0.1),
    position_noise_std_m: float = typer.Option(0.04),
    color_noise_std: float = typer.Option(0.03, help="Per-channel RGB noise, in [0,1] units (not 0..255)."),
    color_mode: str = typer.Option("rgb", help="rgb, constant, or shuffled (negative control)."),
    hash_radius: float = typer.Option(0.08, help="Exhaustive 4D Euclidean ball radius; no top-k cap."),
    feature_bandwidth: float = typer.Option(0.08, help="RBF bandwidth in normalized feature units."),
    neighbors: int = typer.Option(5, help="Nearest neighbors used in local quad enumeration."),
    min_span_m: float = typer.Option(0.8),
    max_span_m: float = typer.Option(4.0),
    fit_rms_m: float = typer.Option(0.16, help="Shared SE(2) quad fit residual gate."),
    translation_vote_m: float = typer.Option(0.3),
    rotation_vote_deg: float = typer.Option(5.0),
    success_translation_m: float = typer.Option(0.5),
    success_rotation_deg: float = typer.Option(5.0),
    target_precision: float = typer.Option(0.95, help="Empirical precision target on calibration split."),
    geometry_verifier: bool = typer.Option(False, "--geometry-verifier", help="Add geometry-only whole-query verification baseline."),
    verification_radius_m: float = typer.Option(0.16, help="Inlier radius for non-seed verification points."),
    symmetry_mode: str = typer.Option("feasible", help="all, or feasible to skip symmetry probes whose balls cannot hit the index domain."),
    query_sampling: str = typer.Option("feasible", help="random, or feasible to spend lookup samples only on potentially indexable quads."),
    query_neighbors: int | None = typer.Option(3, help="Query-only neighborhood size for geometric selection."),
    selection: str = typer.Option("geometry", help="Quad construction: geometry or joint_distance."),
    selection_radius_m: float | None = typer.Option(None, help="Optional spatial radius of the quad construction neighborhood."),
    selection_feature_scale_m: float = typer.Option(4.0, help="Feature-distance scale in meters for joint_distance selection."),
    query_priority: str = typer.Option("span", help="Query ordering: span or random."),
    index_quads_per_point: float | None = typer.Option(None, help="Optional stored-quad budget per map point for equal-memory ablations."),
    progress: bool = typer.Option(True, "--progress/--no-progress"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Ablate plain QPI against color-weighted voting; write static plots and raw data."""
    from ellipse_recog.synthetic.benchmark import BenchmarkConfig, run_benchmark
    from ellipse_recog.synthetic.qpi import VotingConfig
    from ellipse_recog.synthetic.verification import VerificationConfig

    def integers(value: str) -> tuple[int, ...]:
        try:
            return tuple(int(part.strip()) for part in value.split(","))
        except ValueError as exc:
            raise typer.BadParameter("expected comma-separated integers") from exc

    config = BenchmarkConfig(
        map_sizes=integers(map_sizes), sample_budgets=integers(sample_budgets), seeds=integers(seeds),
        positive_queries=queries_per_seed, negative_queries=negative_queries,
        calibration_positive_queries=calibration_queries, calibration_negative_queries=calibration_negatives,
        map_plot_samples=map_plot_samples, density=density, crop_radius_m=crop_radius_m,
        dropout=dropout, color_noise_std=color_noise_std, color_mode=color_mode,
        success_translation_m=success_translation_m, success_rotation_deg=success_rotation_deg,
        target_precision=target_precision,
        include_geometry_verifier=geometry_verifier,
        verification=VerificationConfig(radius_m=verification_radius_m),
        voting=VotingConfig(neighbors=neighbors, min_span_m=min_span_m, max_span_m=max_span_m,
                            hash_radius=hash_radius, position_noise_std_m=position_noise_std_m,
                            feature_bandwidth=feature_bandwidth, fit_rms_m=fit_rms_m,
                            translation_bin_m=translation_vote_m, rotation_bin_deg=rotation_vote_deg,
                            symmetry_mode=symmetry_mode, query_sampling=query_sampling, query_neighbors=query_neighbors,
                            selection=selection, query_priority=query_priority, index_quads_per_point=index_quads_per_point,
                            selection_radius_m=selection_radius_m, selection_feature_scale_m=selection_feature_scale_m),
    )
    try:
        config.validate()
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    run_benchmark(out, config, overwrite=overwrite, progress=typer.echo if progress else None)
    typer.echo(f"Wrote QPI benchmark plots, report and raw observations to {out}")


@app.command("generate-map")
def generate_map_command(
    out: Path = typer.Option(Path("data/datasets/default"), "--out", help="Output dataset directory."),
    width_m: float = typer.Option(1000.0, "--width-m", help="Map width in meters."),
    height_m: float = typer.Option(1000.0, "--height-m", help="Map height in meters."),
    rho: float = typer.Option(1.0, "--rho", help="Expected points per square meter."),
    point_radius_m: float = typer.Option(0.05, "--point-radius-m", help="Rendered point radius in meters."),
    tile_size_m: float = typer.Option(50.0, "--tile-size-m", help="Spatial tile size in meters."),
    seed: int = typer.Option(0, "--seed", help="Random seed."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory."),
) -> None:
    """Generate a tiled ground-truth point map."""

    with TimingProfiler("generate-map") as profiler:
        metadata = generate_ground_truth_map(
            out,
            MapConfig(
                width_m=width_m,
                height_m=height_m,
                rho=rho,
                point_radius_m=point_radius_m,
                tile_size_m=tile_size_m,
                seed=seed,
            ),
            overwrite=overwrite,
        )
    typer.echo(f"Wrote {metadata['count']} ground-truth points to {out}")
    typer.echo(profiler.format())


@app.command("generate-queries")
def generate_queries_command(
    dataset: Path = typer.Option(Path("data/datasets/default"), "--dataset", help="Ground-truth dataset directory."),
    out: Path = typer.Option(Path("data/queries/default"), "--out", help="Output query-set directory."),
    count: int = typer.Option(100, "--count", help="Number of query crops to generate."),
    crop_radius_m: float = typer.Option(5.0, "--crop-radius-m", help="Circular crop radius in meters."),
    dropout_fraction: float = typer.Option(0.1, "--dropout-fraction", help="Fraction of crop points removed."),
    position_noise_std_m: float = typer.Option(0.0, "--position-noise-std-m", help="Gaussian x/y noise in meters."),
    color_noise_std: float = typer.Option(0.0, "--color-noise-std", help="Gaussian RGB noise standard deviation."),
    allow_partial_crops: bool = typer.Option(
        False,
        "--allow-partial-crops",
        help="Allow crop circles to cross the map boundary.",
    ),
    seed: int = typer.Option(1, "--seed", help="Random seed."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory."),
) -> None:
    """Generate noisy local query crops from a ground-truth map."""

    with TimingProfiler("generate-queries") as profiler:
        metadata = generate_query_set(
            dataset,
            out,
            QueryConfig(
                count=count,
                crop_radius_m=crop_radius_m,
                dropout_fraction=dropout_fraction,
                position_noise_std_m=position_noise_std_m,
                color_noise_std=color_noise_std,
                keep_fully_inside=not allow_partial_crops,
                seed=seed,
            ),
            overwrite=overwrite,
        )
    typer.echo(f"Wrote {metadata['count']} queries with {metadata['points_count']} points to {out}")
    typer.echo(profiler.format())


@app.command("build-index")
def build_index_command(
    dataset: Path = typer.Option(Path("data/datasets/default"), "--dataset", help="Ground-truth dataset directory."),
    out: Path = typer.Option(Path("data/indices/default"), "--out", help="Output index directory."),
    hash_kind: str = typer.Option("ellipse5", "--hash-kind", help="Tuple hash kind: ellipse5 or quad4."),
    gamma: float = typer.Option(1.0, "--gamma", help="Target mean point appearances in sampled tuples."),
    min_tuple_span_m: float = typer.Option(..., "--min-tuple-span-m", help="Minimum tuple span in meters."),
    max_tuple_span_m: float = typer.Option(..., "--max-tuple-span-m", help="Maximum tuple span in meters."),
    scale_invariant: bool = typer.Option(
        False,
        "--scale-invariant/--scale-aware",
        help="For ellipse5, omit/include focal distance in the indexed hash.",
    ),
    seed: int = typer.Option(2, "--seed", help="Random seed."),
    ensure_coverage: bool = typer.Option(
        True,
        "--ensure-coverage/--no-ensure-coverage",
        help="Prioritize sampling so every point appears in at least one tuple when possible.",
    ),
    max_sample_attempts: int = typer.Option(100, "--max-sample-attempts", help="Attempts per anchor point."),
    max_sampling_rounds: int = typer.Option(
        5,
        "--max-sampling-rounds",
        help="Maximum sample/hash rounds used to reach the requested valid appearance budget.",
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output directory."),
) -> None:
    """Build a sampled tuple hash index over the ground-truth map."""

    with TimingProfiler("build-index") as profiler:
        metadata = build_index(
            dataset,
            out,
            IndexConfig(
                hash_kind=hash_kind,
                gamma=gamma,
                min_tuple_span_m=min_tuple_span_m,
                max_tuple_span_m=max_tuple_span_m,
                seed=seed,
                ensure_coverage=ensure_coverage,
                max_sample_attempts=max_sample_attempts,
                max_sampling_rounds=max_sampling_rounds,
                ellipse=EllipseMatcherConfig(scale_invariant=scale_invariant),
            ),
            overwrite=overwrite,
        )
    mode = "scale-invariant" if metadata["scale_invariant"] else "scale-aware"
    typer.echo(f"Wrote {metadata['count']} {metadata['hash_kind']} tuples ({mode}) to {out}")
    typer.echo(profiler.format())


@app.command("recognize")
def recognize_command(
    dataset: Path = typer.Option(Path("data/datasets/default"), "--dataset", help="Ground-truth dataset directory."),
    index: Path = typer.Option(Path("data/indices/default"), "--index", help="Tuple index directory."),
    queries: Path = typer.Option(Path("data/queries/default"), "--queries", help="Query-set directory."),
    out: Path = typer.Option(Path("data/predictions/default.json"), "--out", help="Output prediction JSON path."),
    query_id: int = typer.Option(0, "--query-id", help="Query id to recognize."),
    hash_kind: str = typer.Option("ellipse5", "--hash-kind", help="Tuple hash kind: ellipse5 or quad4."),
    scale_invariant: bool = typer.Option(
        False,
        "--scale-invariant/--scale-aware",
        help="For ellipse5, must match the index hash mode.",
    ),
    transform_model: str = typer.Option("se2", "--transform-model", help="Transform model: se2 or sim2."),
    min_tuple_span_m: float = typer.Option(..., "--min-tuple-span-m", help="Minimum query tuple span in meters."),
    max_tuple_span_m: float = typer.Option(..., "--max-tuple-span-m", help="Maximum query tuple span in meters."),
    query_tuple_samples: int = typer.Option(200, "--query-tuple-samples", help="Number of query tuples to sample."),
    index_neighbors: int = typer.Option(5, "--index-neighbors", help="Nearest index rows to test per query tuple."),
    ransac_inlier_threshold_m: float = typer.Option(
        0.25,
        "--ransac-inlier-threshold-m",
        help="Consensus threshold after transforming query points into the map.",
    ),
    success_inlier_fraction: float = typer.Option(
        0.25,
        "--success-inlier-fraction",
        help="Candidate ellipse is marked successful above this transformed-query inlier fraction.",
    ),
    seed: int = typer.Option(3, "--seed", help="Random seed."),
) -> None:
    """Recognize one query with tuple-hash lookup and geometric consensus."""

    with TimingProfiler("recognize") as profiler:
        result = recognize_query(
            dataset,
            index,
            queries,
            query_id=query_id,
            config=RecognitionConfig(
                hash_kind=hash_kind,
                scale_invariant=scale_invariant,
                transform_model=transform_model,
                min_tuple_span_m=min_tuple_span_m,
                max_tuple_span_m=max_tuple_span_m,
                query_tuple_samples=query_tuple_samples,
                index_neighbors=index_neighbors,
                ransac_inlier_threshold_m=ransac_inlier_threshold_m,
                success_inlier_fraction=success_inlier_fraction,
                seed=seed,
            ),
            out_path=out,
        )
    best = result["best"]
    if best is None:
        typer.echo(f"No valid recognition candidate for query {query_id}")
    else:
        typer.echo(
            f"Query {query_id}: {best['inlier_count']} inliers "
            f"({best['inlier_fraction']:.3f}), hash distance {best['hash_distance']:.4g}"
        )
    typer.echo(profiler.format())


@app.command("evaluate")
def evaluate_command(
    dataset: Path = typer.Option(Path("data/datasets/default"), "--dataset", help="Ground-truth dataset directory."),
    out: Path = typer.Option(Path("data/evaluations/default"), "--out", help="Output evaluation directory."),
    query_count: int = typer.Option(100, "--query-count", help="Number of generated evaluation queries."),
    crop_radius_m: float = typer.Option(5.0, "--crop-radius-m", help="Evaluation query crop radius in meters."),
    dropout_fraction: float = typer.Option(0.1, "--dropout-fraction", help="Fraction of crop points removed."),
    position_noise_std_m: float = typer.Option(0.0, "--position-noise-std-m", help="Gaussian x/y noise in meters."),
    color_noise_std: float = typer.Option(0.0, "--color-noise-std", help="Gaussian RGB noise standard deviation."),
    allow_partial_crops: bool = typer.Option(
        False,
        "--allow-partial-crops",
        help="Allow crop circles to cross the map boundary.",
    ),
    ellipse_gamma: float = typer.Option(5.0, "--ellipse-gamma", help="Index gamma for ellipse5."),
    quad_gamma: float = typer.Option(5.0, "--quad-gamma", help="Index gamma for astrometry quad4."),
    min_tuple_span_m: float = typer.Option(1.0, "--min-tuple-span-m", help="Minimum tuple span in meters."),
    max_tuple_span_m: float = typer.Option(8.0, "--max-tuple-span-m", help="Maximum tuple span in meters."),
    max_sample_attempts: int = typer.Option(100, "--max-sample-attempts", help="Attempts per index anchor point."),
    max_sampling_rounds: int = typer.Option(5, "--max-sampling-rounds", help="Maximum valid index sampling rounds."),
    query_tuple_samples: int = typer.Option(500, "--query-tuple-samples", help="Sampled tuples per query."),
    index_neighbors: int = typer.Option(20, "--index-neighbors", help="Nearest index rows tested per query tuple."),
    ransac_inlier_threshold_m: float = typer.Option(
        0.25,
        "--ransac-inlier-threshold-m",
        help="Nearest-map-point threshold for geometric consensus.",
    ),
    success_inlier_fraction: float = typer.Option(
        0.25,
        "--success-inlier-fraction",
        help="Candidate success threshold used for recognition metadata.",
    ),
    success_translation_error_m: float = typer.Option(
        1.0,
        "--success-translation-error-m",
        help="Maximum translation error counted as a correct evaluation match.",
    ),
    success_rotation_error_deg: float = typer.Option(
        10.0,
        "--success-rotation-error-deg",
        help="Maximum rotation error counted as a correct evaluation match.",
    ),
    ellipse_scale_invariant: bool = typer.Option(
        False,
        "--ellipse-scale-invariant/--ellipse-scale-aware",
        help="Evaluate ellipse5 without/with focal distance in the indexed hash.",
    ),
    ellipse_transform_model: str = typer.Option("se2", "--ellipse-transform-model", help="Ellipse model: se2 or sim2."),
    quad_transform_model: str = typer.Option("se2", "--quad-transform-model", help="Quad model: se2 or sim2."),
    progress: bool = typer.Option(True, "--progress/--no-progress", help="Print evaluation progress bars."),
    seed: int = typer.Option(10, "--seed", help="Base random seed for queries, indices, and tuple sampling."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing evaluation directory."),
) -> None:
    """Run 100-query descriptor comparison and write precision/runtime reports."""

    with TimingProfiler("evaluate") as profiler:
        summary = run_descriptor_evaluation(
            dataset,
            out,
            EvaluationConfig(
                query_count=query_count,
                crop_radius_m=crop_radius_m,
                dropout_fraction=dropout_fraction,
                position_noise_std_m=position_noise_std_m,
                color_noise_std=color_noise_std,
                keep_fully_inside=not allow_partial_crops,
                ellipse_gamma=ellipse_gamma,
                quad_gamma=quad_gamma,
                min_tuple_span_m=min_tuple_span_m,
                max_tuple_span_m=max_tuple_span_m,
                max_sample_attempts=max_sample_attempts,
                max_sampling_rounds=max_sampling_rounds,
                query_tuple_samples=query_tuple_samples,
                index_neighbors=index_neighbors,
                ransac_inlier_threshold_m=ransac_inlier_threshold_m,
                success_inlier_fraction=success_inlier_fraction,
                success_translation_error_m=success_translation_error_m,
                success_rotation_error_deg=success_rotation_error_deg,
                ellipse_scale_invariant=ellipse_scale_invariant,
                ellipse_transform_model=ellipse_transform_model,
                quad_transform_model=quad_transform_model,
                show_progress=progress,
                seed=seed,
            ),
            overwrite=overwrite,
        )
    typer.echo(f"Wrote evaluation report to {summary['artifacts']['report_md']}")
    for descriptor in summary["descriptors"].values():
        counts = descriptor["counts"]
        precision = descriptor["precision"]
        recall = descriptor["recall"]
        precision_text = f"{precision:.3f}" if precision is not None else "n/a"
        recall_text = f"{recall:.3f}" if recall is not None else "n/a"
        typer.echo(
            f"{descriptor['label']}: {counts['correct_predictions']}/{counts['queries']} correct, "
            f"precision={precision_text}, recall={recall_text}"
        )
    typer.echo(profiler.format())


@app.command("app")
def app_command(
    dataset: Path = typer.Option(Path("data/datasets/default"), "--dataset", help="Ground-truth dataset directory."),
    ellipse_index: Path = typer.Option(..., "--ellipse-index", help="Ellipse quintuple index directory."),
    quad_index: Path = typer.Option(..., "--quad-index", help="Astrometry quad index directory."),
    host: str = typer.Option("127.0.0.1", "--host", help="Dash host."),
    port: int = typer.Option(8050, "--port", help="Dash port."),
    debug: bool = typer.Option(False, "--debug", help="Run Dash in debug mode."),
    initial_radius_m: float = typer.Option(5.0, "--initial-radius-m", help="Initial query radius."),
    radius_min_m: float = typer.Option(1.0, "--radius-min-m", help="Minimum query radius slider value."),
    radius_max_m: float = typer.Option(20.0, "--radius-max-m", help="Maximum query radius slider value."),
    dropout_fraction: float = typer.Option(0.1, "--dropout-fraction", help="Initial query dropout fraction."),
    query_tuple_samples: int = typer.Option(500, "--query-tuple-samples", help="Sampled query tuples per search."),
    index_neighbors: int = typer.Option(20, "--index-neighbors", help="Nearest index rows tested per query tuple."),
    max_candidate_hashes: int = typer.Option(
        120,
        "--max-candidate-hashes",
        help="Maximum candidates kept for interactive visualization.",
    ),
    max_plot_map_points: int = typer.Option(
        250_000,
        "--max-plot-map-points",
        help="Maximum map points plotted; recognition still uses the full map.",
    ),
    ransac_inlier_threshold_m: float = typer.Option(
        0.25,
        "--ransac-inlier-threshold-m",
        help="Consensus threshold in meters.",
    ),
    success_inlier_fraction: float = typer.Option(
        0.25,
        "--success-inlier-fraction",
        help="Candidate success threshold used for green/red rendering.",
    ),
    seed: int = typer.Option(123, "--seed", help="Seed for deterministic query dropout and rotation."),
) -> None:
    """Launch the local Dash place-recognition workbench."""

    run_workbench(
        WorkbenchConfig(
            dataset=dataset,
            ellipse_index=ellipse_index,
            quad_index=quad_index,
            host=host,
            port=port,
            debug=debug,
            initial_radius_m=initial_radius_m,
            radius_min_m=radius_min_m,
            radius_max_m=radius_max_m,
            dropout_fraction=dropout_fraction,
            query_tuple_samples=query_tuple_samples,
            index_neighbors=index_neighbors,
            max_candidate_hashes=max_candidate_hashes,
            max_plot_map_points=max_plot_map_points,
            ransac_inlier_threshold_m=ransac_inlier_threshold_m,
            success_inlier_fraction=success_inlier_fraction,
            seed=seed,
        )
    )


@app.command("visualize")
def visualize_command(
    dataset: Path = typer.Option(Path("data/datasets/default"), "--dataset", help="Ground-truth dataset directory."),
    queries: Path = typer.Option(Path("data/queries/default"), "--queries", help="Query-set directory."),
    out: Path = typer.Option(Path("viewer.html"), "--out", help="Output HTML path."),
    query_id: int = typer.Option(0, "--query-id", help="Query id to show in the local crop panel."),
    max_map_points: int = typer.Option(100_000, "--max-map-points", help="Maximum sampled map points to plot."),
    margin_m: float = typer.Option(20.0, "--margin-m", help="Plot margin around the ground-truth map."),
    sample_seed: int = typer.Option(0, "--sample-seed", help="Map downsampling seed."),
    predictions: Path | None = typer.Option(None, "--predictions", help="Prediction JSON with candidate hashes."),
    max_candidate_hashes: int = typer.Option(
        120,
        "--max-candidate-hashes",
        "--max-candidate-ellipses",
        help="Maximum recognition candidate hashes to draw.",
    ),
) -> None:
    """Write an interactive Plotly HTML viewer."""

    with TimingProfiler("visualize") as profiler:
        path = write_viewer(
            dataset,
            queries,
            out,
            query_id=query_id,
            max_map_points=max_map_points,
            margin_m=margin_m,
            sample_seed=sample_seed,
            predictions_path=predictions,
            max_candidate_hashes=max_candidate_hashes,
        )
    typer.echo(f"Wrote viewer to {path}")
    typer.echo(profiler.format())
