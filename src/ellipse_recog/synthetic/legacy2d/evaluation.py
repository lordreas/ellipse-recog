from __future__ import annotations

import csv
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ellipse_recog.synthetic.legacy2d.config import (
    EllipseMatcherConfig,
    EvaluationConfig,
    IndexConfig,
    RecognitionConfig,
)
from ellipse_recog.synthetic.legacy2d.indexing import build_index
from ellipse_recog.synthetic.legacy2d.queries import generate_query_set
from ellipse_recog.synthetic.legacy2d.recognition import load_recognition_context, recognize_query_xy
from ellipse_recog.synthetic.legacy2d.storage import (
    column_numpy,
    metadata_path,
    prepare_output_dir,
    read_query_metadata,
    read_query_points,
    write_json,
)
from ellipse_recog.synthetic.legacy2d.timing import timed


DESCRIPTORS = {
    "ellipse5": {
        "label": "Ellipse quintuple",
        "hash_kind": "ellipse5",
    },
    "astrometry_quad4": {
        "label": "Astrometry quad",
        "hash_kind": "quad4",
    },
}


@dataclass
class _WallTimer:
    samples_s: dict[str, list[float]] = field(default_factory=dict)

    def record(self, name: str, seconds: float) -> None:
        self.samples_s.setdefault(name, []).append(float(seconds))

    def stats(self, name: str) -> dict[str, Any]:
        return _sample_stats(self.samples_s.get(name, []))


@dataclass
class _ProgressBar:
    total: int
    label: str
    enabled: bool = True
    width: int = 28
    current: int = 0
    line_active: bool = False

    def step(self, message: str = "") -> None:
        if not self.enabled:
            return
        self.current += 1
        filled = int(self.width * self.current / max(self.total, 1))
        bar = "#" * filled + "-" * (self.width - filled)
        percent = 100.0 * self.current / max(self.total, 1)
        sys.stderr.write(f"\r{self.label}: [{bar}] {self.current}/{self.total} {percent:5.1f}% {message}")
        sys.stderr.flush()
        self.line_active = True

    def finish(self) -> None:
        if self.enabled and self.line_active:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self.line_active = False


def run_descriptor_evaluation(
    dataset_dir: Path,
    out_dir: Path,
    config: EvaluationConfig | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compare Astrometry quad hashing against ellipse quintuple hashing."""

    with timed("run descriptor evaluation"):
        config = config or EvaluationConfig()
        config.validate()
        with timed("prepare evaluation output"):
            prepare_output_dir(out_dir, overwrite=overwrite)

        timers = _WallTimer()
        query_dir = out_dir / "queries"
        indices_dir = out_dir / "indices"
        predictions_dir = out_dir / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)

        with timed("generate evaluation queries"):
            _progress_message(
                f"Generating {config.query_count} evaluation queries in {query_dir}",
                enabled=config.show_progress,
            )
            started = time.perf_counter()
            query_metadata = generate_query_set(dataset_dir, query_dir, config.query_config(), overwrite=True)
            timers.record("query_generation", time.perf_counter() - started)

        query_xy_by_id = _load_query_xy_by_id(query_dir)
        query_records = {int(record["query_id"]): record for record in query_metadata["queries"]}
        all_rows: list[dict[str, Any]] = []
        descriptor_summaries: dict[str, dict[str, Any]] = {}
        progress = _ProgressBar(
            total=len(DESCRIPTORS) * config.query_count,
            label="recognition",
            enabled=config.show_progress,
        )

        try:
            for descriptor_name, descriptor_spec in DESCRIPTORS.items():
                with timed(f"evaluate {descriptor_name}"):
                    descriptor_config = _descriptor_configs(descriptor_name, config)
                    index_dir = indices_dir / descriptor_name

                    with timed("build descriptor index"):
                        _progress_phase(
                            progress,
                            f"Building {descriptor_spec['label']} index",
                            enabled=config.show_progress,
                        )
                        started = time.perf_counter()
                        index_metadata = build_index(
                            dataset_dir,
                            index_dir,
                            descriptor_config["index"],
                            overwrite=True,
                        )
                        timers.record(f"{descriptor_name}.index_build", time.perf_counter() - started)

                    with timed("load descriptor context"):
                        _progress_phase(
                            progress,
                            f"Loading {descriptor_spec['label']} recognition context",
                            enabled=config.show_progress,
                        )
                        started = time.perf_counter()
                        context = load_recognition_context(
                            dataset_dir,
                            index_dir,
                            query_dir,
                            descriptor_config["recognition"],
                        )
                        timers.record(f"{descriptor_name}.context_load", time.perf_counter() - started)

                    descriptor_rows: list[dict[str, Any]] = []
                    compact_predictions: list[dict[str, Any]] = []
                    recognition_total_start = time.perf_counter()
                    with timed("recognize evaluation queries"):
                        for query_id in range(config.query_count):
                            query_xy = query_xy_by_id.get(query_id, np.zeros((0, 2), dtype=np.float64))
                            recognition_config = _recognition_config_for_query(
                                descriptor_config["recognition"],
                                seed=config.seed + 10_000 + query_id,
                            )
                            started = time.perf_counter()
                            try:
                                result = recognize_query_xy(
                                    context,
                                    query_id=query_id,
                                    query_xy=query_xy,
                                    config=recognition_config,
                                )
                                error = None
                            except ValueError as exc:
                                result = _empty_result(query_id, context, recognition_config)
                                error = str(exc)
                            elapsed = time.perf_counter() - started
                            timers.record(f"{descriptor_name}.query_recognition", elapsed)

                            row = _evaluation_row(
                                descriptor_name=descriptor_name,
                                descriptor_label=descriptor_spec["label"],
                                query_id=query_id,
                                query_record=query_records.get(query_id, {}),
                                result=result,
                                elapsed_s=elapsed,
                                config=config,
                                error=error,
                            )
                            descriptor_rows.append(row)
                            compact_predictions.append(_compact_prediction(result, row))
                            progress.step(f"{descriptor_spec['label']} query {query_id + 1}/{config.query_count}")

                    timers.record(f"{descriptor_name}.recognition_total", time.perf_counter() - recognition_total_start)
                    all_rows.extend(descriptor_rows)
                    descriptor_summaries[descriptor_name] = _descriptor_summary(
                        descriptor_name,
                        descriptor_spec["label"],
                        descriptor_rows,
                        index_metadata,
                        timers,
                        config,
                    )

                    with timed("write compact predictions"):
                        write_json(
                            predictions_dir / f"{descriptor_name}.json",
                            {
                                "kind": "compact_recognition_results",
                                "descriptor": descriptor_name,
                                "results": compact_predictions,
                            },
                        )
        finally:
            progress.finish()

        csv_path = out_dir / "results.csv"
        summary_path = out_dir / "summary.json"
        report_path = out_dir / "report.md"
        with timed("write evaluation csv"):
            _write_rows_csv(csv_path, all_rows)

        summary = {
            "kind": "descriptor_evaluation",
            "dataset": str(dataset_dir),
            "out_dir": str(out_dir),
            "queries": str(query_dir),
            "config": config.to_json(),
            "artifacts": {
                "results_csv": str(csv_path),
                "summary_json": str(summary_path),
                "report_md": str(report_path),
                "queries": str(query_dir),
                "indices": str(indices_dir),
                "predictions": {name: str(predictions_dir / f"{name}.json") for name in DESCRIPTORS},
            },
            "query_set": {
                "count": int(query_metadata["count"]),
                "points_count": int(query_metadata["points_count"]),
                "metadata": str(metadata_path(query_dir)),
            },
            "descriptors": descriptor_summaries,
            "runtime": {
                "query_generation": timers.stats("query_generation"),
            },
        }

        with timed("write evaluation summary"):
            write_json(summary_path, summary)
        with timed("write evaluation report"):
            report_path.write_text(_markdown_report(summary, all_rows), encoding="utf-8")
        return summary


def _progress_message(message: str, *, enabled: bool) -> None:
    if enabled:
        print(message, file=sys.stderr, flush=True)


def _progress_phase(progress: _ProgressBar, message: str, *, enabled: bool) -> None:
    if progress.current:
        progress.finish()
    _progress_message(message, enabled=enabled)


def _descriptor_configs(descriptor_name: str, config: EvaluationConfig) -> dict[str, Any]:
    if descriptor_name == "ellipse5":
        index_config = IndexConfig(
            hash_kind="ellipse5",
            gamma=config.ellipse_gamma,
            min_tuple_span_m=config.min_tuple_span_m,
            max_tuple_span_m=config.max_tuple_span_m,
            seed=config.seed + 100,
            max_sample_attempts=config.max_sample_attempts,
            max_sampling_rounds=config.max_sampling_rounds,
            ellipse=EllipseMatcherConfig(scale_invariant=config.ellipse_scale_invariant),
        )
        recognition_config = RecognitionConfig(
            hash_kind="ellipse5",
            scale_invariant=config.ellipse_scale_invariant,
            transform_model=config.ellipse_transform_model,
            min_tuple_span_m=config.min_tuple_span_m,
            max_tuple_span_m=config.max_tuple_span_m,
            query_tuple_samples=config.query_tuple_samples,
            index_neighbors=config.index_neighbors,
            ransac_inlier_threshold_m=config.ransac_inlier_threshold_m,
            success_inlier_fraction=config.success_inlier_fraction,
            seed=config.seed + 200,
        )
        return {"index": index_config, "recognition": recognition_config}

    if descriptor_name == "astrometry_quad4":
        index_config = IndexConfig(
            hash_kind="quad4",
            gamma=config.quad_gamma,
            min_tuple_span_m=config.min_tuple_span_m,
            max_tuple_span_m=config.max_tuple_span_m,
            seed=config.seed + 300,
            max_sample_attempts=config.max_sample_attempts,
            max_sampling_rounds=config.max_sampling_rounds,
        )
        recognition_config = RecognitionConfig(
            hash_kind="quad4",
            transform_model=config.quad_transform_model,
            min_tuple_span_m=config.min_tuple_span_m,
            max_tuple_span_m=config.max_tuple_span_m,
            query_tuple_samples=config.query_tuple_samples,
            index_neighbors=config.index_neighbors,
            ransac_inlier_threshold_m=config.ransac_inlier_threshold_m,
            success_inlier_fraction=config.success_inlier_fraction,
            seed=config.seed + 400,
        )
        return {"index": index_config, "recognition": recognition_config}

    raise ValueError(f"unknown descriptor {descriptor_name!r}")


def _recognition_config_for_query(config: RecognitionConfig, *, seed: int) -> RecognitionConfig:
    return RecognitionConfig(
        hash_kind=config.hash_kind,
        scale_invariant=config.scale_invariant,
        transform_model=config.transform_model,
        min_tuple_span_m=config.min_tuple_span_m,
        max_tuple_span_m=config.max_tuple_span_m,
        query_tuple_samples=config.query_tuple_samples,
        index_neighbors=config.index_neighbors,
        ransac_inlier_threshold_m=config.ransac_inlier_threshold_m,
        success_inlier_fraction=config.success_inlier_fraction,
        seed=seed,
    )


def _load_query_xy_by_id(query_dir: Path) -> dict[int, np.ndarray]:
    with timed("load evaluation queries"):
        read_query_metadata(query_dir)
        table = read_query_points(query_dir)
        if table.num_rows == 0:
            return {}
        query_ids = column_numpy(table, "query_id").astype(np.int32)
        xy = np.column_stack([column_numpy(table, "x"), column_numpy(table, "y")]).astype(np.float64)
        query_xy_by_id: dict[int, np.ndarray] = {}
        for query_id in np.unique(query_ids):
            query_xy_by_id[int(query_id)] = xy[query_ids == query_id]
        return query_xy_by_id


def _evaluation_row(
    *,
    descriptor_name: str,
    descriptor_label: str,
    query_id: int,
    query_record: dict[str, Any],
    result: dict[str, Any],
    elapsed_s: float,
    config: EvaluationConfig,
    error: str | None,
) -> dict[str, Any]:
    best = result.get("best")
    predicted = best is not None
    translation_error_m = None
    rotation_error_deg = None
    scale = None
    if predicted and query_record:
        translation_error_m, rotation_error_deg = _pose_errors(best["transform"], query_record)
        scale = float(best["transform"].get("scale", 1.0))

    correct = bool(
        predicted
        and translation_error_m is not None
        and rotation_error_deg is not None
        and translation_error_m <= config.success_translation_error_m
        and rotation_error_deg <= config.success_rotation_error_deg
    )
    return {
        "descriptor": descriptor_name,
        "descriptor_label": descriptor_label,
        "query_id": int(query_id),
        "query_points": int(query_record.get("num_points", 0)),
        "predicted": bool(predicted),
        "correct": correct,
        "error": error,
        "translation_error_m": translation_error_m,
        "rotation_error_deg": rotation_error_deg,
        "scale": scale,
        "inlier_count": int(best["inlier_count"]) if predicted else 0,
        "inlier_fraction": float(best["inlier_fraction"]) if predicted else 0.0,
        "hash_distance": float(best["hash_distance"]) if predicted else None,
        "tested_candidates": int(result.get("tested_candidates", 0)),
        "successful_candidates": int(result.get("successful_candidates", 0)),
        "runtime_s": float(elapsed_s),
    }


def _pose_errors(transform: dict[str, Any], query_record: dict[str, Any]) -> tuple[float, float]:
    predicted_translation = np.asarray(transform["translation_m"], dtype=np.float64)
    truth_translation = np.asarray(query_record["centroid_map_m"], dtype=np.float64)
    translation_error_m = float(np.linalg.norm(predicted_translation - truth_translation))

    rotation_rad = float(query_record["rotation_rad"])
    cos_t = math.cos(rotation_rad)
    sin_t = math.sin(rotation_rad)
    query_from_map_rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    truth_map_from_query_rotation = query_from_map_rotation.T

    predicted_linear = np.asarray(transform["rotation"], dtype=np.float64)
    rotation_delta = predicted_linear @ truth_map_from_query_rotation.T
    angle_rad = math.atan2(rotation_delta[1, 0], rotation_delta[0, 0])
    rotation_error_deg = abs(math.degrees(math.atan2(math.sin(angle_rad), math.cos(angle_rad))))
    return translation_error_m, rotation_error_deg


def _compact_prediction(result: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    return {
        "query_id": int(row["query_id"]),
        "predicted": bool(row["predicted"]),
        "correct": bool(row["correct"]),
        "translation_error_m": row["translation_error_m"],
        "rotation_error_deg": row["rotation_error_deg"],
        "tested_candidates": int(row["tested_candidates"]),
        "successful_candidates": int(row["successful_candidates"]),
        "best": result.get("best"),
        "error": row["error"],
    }


def _empty_result(query_id: int, context: Any, config: RecognitionConfig) -> dict[str, Any]:
    return {
        "kind": "recognition_result",
        "query_id": int(query_id),
        "source_dataset": str(context.dataset_dir),
        "source_index": str(context.index_dir),
        "source_queries": str(context.query_dir),
        "config": config.to_json(),
        "tested_candidates": 0,
        "success_min_inliers": config.tuple_size,
        "successful_candidates": 0,
        "candidates": [],
        "best": None,
    }


def _descriptor_summary(
    descriptor_name: str,
    label: str,
    rows: list[dict[str, Any]],
    index_metadata: dict[str, Any],
    timers: _WallTimer,
    config: EvaluationConfig,
) -> dict[str, Any]:
    total = len(rows)
    predictions = sum(1 for row in rows if row["predicted"])
    correct = sum(1 for row in rows if row["correct"])
    incorrect = predictions - correct
    no_prediction = total - predictions
    predicted_rows = [row for row in rows if row["predicted"]]
    correct_rows = [row for row in rows if row["correct"]]
    return {
        "label": label,
        "hash_kind": index_metadata["hash_kind"],
        "scale_invariant": bool(index_metadata.get("scale_invariant", False)),
        "index_count": int(index_metadata["count"]),
        "index_coverage": index_metadata.get("coverage", {}),
        "matching_thresholds": {
            "success_translation_error_m": config.success_translation_error_m,
            "success_rotation_error_deg": config.success_rotation_error_deg,
            "ransac_inlier_threshold_m": config.ransac_inlier_threshold_m,
        },
        "counts": {
            "queries": total,
            "predictions": predictions,
            "correct_predictions": correct,
            "incorrect_predictions": incorrect,
            "no_prediction": no_prediction,
        },
        "precision": _safe_divide(correct, predictions),
        "recall": _safe_divide(correct, total),
        "query_success_rate": _safe_divide(correct, total),
        "false_positive_rate_among_predictions": _safe_divide(incorrect, predictions),
        "errors_all_predictions": _error_stats(predicted_rows),
        "errors_correct_predictions": _error_stats(correct_rows),
        "inliers_all_predictions": {
            "count": _sample_stats([row["inlier_count"] for row in predicted_rows]),
            "fraction": _sample_stats([row["inlier_fraction"] for row in predicted_rows]),
        },
        "candidate_counts": {
            "tested": _sample_stats([row["tested_candidates"] for row in rows]),
            "successful": _sample_stats([row["successful_candidates"] for row in rows]),
        },
        "runtime": {
            "index_build": timers.stats(f"{descriptor_name}.index_build"),
            "context_load": timers.stats(f"{descriptor_name}.context_load"),
            "recognition_total": timers.stats(f"{descriptor_name}.recognition_total"),
            "per_query_recognition": timers.stats(f"{descriptor_name}.query_recognition"),
        },
    }


def _error_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "translation_error_m": _sample_stats(
            [row["translation_error_m"] for row in rows if row["translation_error_m"] is not None]
        ),
        "rotation_error_deg": _sample_stats(
            [row["rotation_error_deg"] for row in rows if row["rotation_error_deg"] is not None]
        ),
    }


def _sample_stats(values: list[Any]) -> dict[str, Any]:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not finite:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "total": 0.0,
        }
    return {
        "count": len(finite),
        "mean": float(statistics.fmean(finite)),
        "median": float(statistics.median(finite)),
        "std": float(statistics.pstdev(finite)) if len(finite) > 1 else 0.0,
        "min": float(min(finite)),
        "max": float(max(finite)),
        "total": float(sum(finite)),
    }


def _safe_divide(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "descriptor",
        "descriptor_label",
        "query_id",
        "query_points",
        "predicted",
        "correct",
        "error",
        "translation_error_m",
        "rotation_error_deg",
        "scale",
        "inlier_count",
        "inlier_fraction",
        "hash_distance",
        "tested_candidates",
        "successful_candidates",
        "runtime_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    config = summary["config"]
    lines = [
        "# Place Recognition Evaluation Report",
        "",
        "## Overview",
        "",
        f"- Dataset: `{summary['dataset']}`",
        f"- Query count: `{summary['query_set']['count']}`",
        f"- Query points: `{summary['query_set']['points_count']}`",
        f"- Crop radius: `{config['crop_radius_m']:.3f} m`",
        f"- Dropout: `{config['dropout_fraction']:.3f}`",
        f"- Position noise std: `{config['position_noise_std_m']:.3f} m`",
        f"- Color noise std: `{config['color_noise_std']:.3f}`",
        f"- Correct match threshold: `{config['success_translation_error_m']:.3f} m`, "
        f"`{config['success_rotation_error_deg']:.3f} deg`",
        "",
        "## Precision Summary",
        "",
        "| Descriptor | Predictions | Correct | Incorrect | No prediction | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for descriptor_name, descriptor in summary["descriptors"].items():
        counts = descriptor["counts"]
        lines.append(
            "| "
            f"{descriptor['label']} | "
            f"{counts['predictions']}/{counts['queries']} | "
            f"{counts['correct_predictions']} | "
            f"{counts['incorrect_predictions']} | "
            f"{counts['no_prediction']} | "
            f"{_fmt_optional(descriptor['precision'], '.3f')} | "
            f"{_fmt_optional(descriptor['recall'], '.3f')} |"
        )

    lines.extend(
        [
            "",
            "Precision is `correct predictions / predictions returned`; recall is "
            "`correct predictions / total queries`. A returned match is counted as correct only when both pose-error "
            "thresholds are satisfied.",
            "",
            "## Pose Error Statistics",
            "",
            "| Descriptor | Translation median | Translation mean | Rotation median | Rotation mean |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for descriptor in summary["descriptors"].values():
        errors = descriptor["errors_all_predictions"]
        translation = errors["translation_error_m"]
        rotation = errors["rotation_error_deg"]
        lines.append(
            "| "
            f"{descriptor['label']} | "
            f"{_fmt_stat(translation, 'median', 'm')} | "
            f"{_fmt_stat(translation, 'mean', 'm')} | "
            f"{_fmt_stat(rotation, 'median', 'deg')} | "
            f"{_fmt_stat(rotation, 'mean', 'deg')} |"
        )

    lines.extend(
        [
            "",
            "## Consensus And Candidate Statistics",
            "",
            "| Descriptor | Inlier fraction median | Inlier fraction mean | Tested candidates median | Tested candidates mean |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for descriptor in summary["descriptors"].values():
        inlier_fraction = descriptor["inliers_all_predictions"]["fraction"]
        tested = descriptor["candidate_counts"]["tested"]
        lines.append(
            "| "
            f"{descriptor['label']} | "
            f"{_fmt_stat(inlier_fraction, 'median')} | "
            f"{_fmt_stat(inlier_fraction, 'mean')} | "
            f"{_fmt_stat(tested, 'median')} | "
            f"{_fmt_stat(tested, 'mean')} |"
        )

    lines.extend(
        [
            "",
            "## Runtime Summary",
            "",
            f"- Query generation: `{_fmt_seconds(summary['runtime']['query_generation']['total'])}`",
            "",
            "| Descriptor | Index build | Context load | Recognition total | Per-query median | Per-query mean |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for descriptor in summary["descriptors"].values():
        runtime = descriptor["runtime"]
        lines.append(
            "| "
            f"{descriptor['label']} | "
            f"{_fmt_seconds(runtime['index_build']['total'])} | "
            f"{_fmt_seconds(runtime['context_load']['total'])} | "
            f"{_fmt_seconds(runtime['recognition_total']['total'])} | "
            f"{_fmt_seconds(runtime['per_query_recognition']['median'])} | "
            f"{_fmt_seconds(runtime['per_query_recognition']['mean'])} |"
        )

    lines.extend(
        [
            "",
            "## Descriptor Configuration",
            "",
            "| Descriptor | Hash kind | Scale invariant | Index rows | Valid mean appearances | Valid uncovered points |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for descriptor in summary["descriptors"].values():
        coverage = descriptor["index_coverage"]
        lines.append(
            "| "
            f"{descriptor['label']} | "
            f"`{descriptor['hash_kind']}` | "
            f"{descriptor['scale_invariant']} | "
            f"{descriptor['index_count']} | "
            f"{_fmt_optional(coverage.get('valid_mean_appearances'), '.3f')} | "
            f"{coverage.get('valid_uncovered_points', '')} |"
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Per-query CSV: `{summary['artifacts']['results_csv']}`",
            f"- Summary JSON: `{summary['artifacts']['summary_json']}`",
            f"- Queries: `{summary['artifacts']['queries']}`",
            f"- Indices: `{summary['artifacts']['indices']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt_optional(value: Any, fmt: str = ".3f") -> str:
    if value is None:
        return "n/a"
    return format(float(value), fmt)


def _fmt_stat(stats: dict[str, Any], key: str, suffix: str = "") -> str:
    value = stats.get(key)
    if value is None:
        return "n/a"
    formatted = f"{float(value):.3f}"
    return f"{formatted} {suffix}" if suffix else formatted


def _fmt_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    seconds = float(value)
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.3f} s"
