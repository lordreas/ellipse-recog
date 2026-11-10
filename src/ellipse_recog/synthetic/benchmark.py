"""Reproducible synthetic QPI appearance ablation, with static plot artifacts."""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.qpi import QuadIndex, VotingConfig, query_votes, wrap_angle
from ellipse_recog.synthetic.legacy2d.storage import prepare_output_dir, write_json
from ellipse_recog.synthetic.verification import GeometryVerifier, VerificationConfig


METHODS = {"plain_qpi": "Plain votes + verification", "color_qpi": "Color votes + verification",
           "verified_qpi": "Verify all QPI hypotheses"}


@dataclass(frozen=True)
class BenchmarkConfig:
    map_sizes: tuple[int, ...] = (1000, 10000, 100000)
    sample_budgets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    seeds: tuple[int, ...] = (10, 20, 30)
    positive_queries: int = 30
    negative_queries: int = 10
    calibration_positive_queries: int = 20
    calibration_negative_queries: int = 10
    density: float = 1.0
    crop_radius_m: float = 4.0
    dropout: float = 0.1
    color_noise_std: float = 0.03
    color_mode: str = "rgb"
    success_translation_m: float = 0.5
    success_rotation_deg: float = 5.0
    target_precision: float = 0.95
    calibration_min_accepts: int = 5
    map_plot_samples: int = 8
    voting: VotingConfig = field(default_factory=VotingConfig)
    include_geometry_verifier: bool = False
    verification: VerificationConfig = field(default_factory=VerificationConfig)

    @property
    def methods(self) -> dict[str, str]:
        return {key: value for key, value in METHODS.items()
                if key != "verified_qpi" or self.include_geometry_verifier}

    def validate(self) -> None:
        self.voting.validate()
        self.verification.validate()
        if not self.map_sizes or tuple(sorted(set(self.map_sizes))) != self.map_sizes or min(self.map_sizes) < 4:
            raise ValueError("map_sizes must be strictly increasing integers >= 4")
        if not self.sample_budgets or tuple(sorted(set(self.sample_budgets))) != self.sample_budgets or min(self.sample_budgets) < 1:
            raise ValueError("sample_budgets must be strictly increasing positive integers")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError("seeds must be distinct nonnegative integers")
        for name in ("positive_queries", "negative_queries", "calibration_positive_queries",
                     "calibration_negative_queries", "calibration_min_accepts"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("density", "crop_radius_m", "success_translation_m", "success_rotation_deg"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.dropout < 1 or not 0 <= self.color_noise_std < float("inf"):
            raise ValueError("dropout must be in [0, 1), color noise finite and nonnegative")
        if not 0 < self.target_precision <= 1:
            raise ValueError("target_precision must be in (0, 1]")
        if self.color_mode not in {"rgb", "constant", "shuffled"}:
            raise ValueError("color_mode must be rgb, constant, or shuffled")
        if self.map_plot_samples not in self.sample_budgets:
            raise ValueError("map_plot_samples must occur in sample_budgets")
        if math.sqrt(self.map_sizes[0] / self.density) <= 2 * (self.crop_radius_m + self.voting.max_span_m):
            raise ValueError("smallest map must fit query crops with a max-span boundary margin")


@dataclass
class Query:
    xy: np.ndarray
    features: np.ndarray
    truth: np.ndarray | None
    source_ids: np.ndarray


def nested_map(config: BenchmarkConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-count uniform square shells: constant expected spatial density."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    parts, old_count, old_side = [], 0, 0.0
    for count in config.map_sizes:
        side = math.sqrt(count / config.density)
        needed, chunks = count - old_count, []
        while needed:
            # Draw only from the new square shell; existing map points stay fixed.
            candidates = rng.uniform(-side / 2, side / 2, size=(max(needed * 2, 32), 2))
            candidates = candidates[np.max(np.abs(candidates), axis=1) >= old_side / 2][:needed]
            chunks.append(candidates)
            needed -= len(candidates)
        parts.append(np.concatenate(chunks))
        old_count, old_side = count, side
    xy = np.concatenate(parts)
    features = rng.random((len(xy), 3))
    if config.color_mode == "constant":
        features[:] = 0.5
    return xy, features


def make_queries(xy: np.ndarray, features: np.ndarray, config: BenchmarkConfig, seed: int,
                 *, calibration: bool) -> list[Query]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1 if calibration else 2]))
    shuffle_rng = np.random.default_rng(np.random.SeedSequence([seed, 11 if calibration else 12]))
    n_positive = config.calibration_positive_queries if calibration else config.positive_queries
    n_negative = config.calibration_negative_queries if calibration else config.negative_queries
    margin = math.sqrt(config.map_sizes[0] / config.density) / 2 - config.crop_radius_m - config.voting.max_span_m
    tree = cKDTree(xy[:config.map_sizes[0]])
    queries = []
    for idx in range(n_positive + n_negative):
        theta = rng.uniform(-np.pi, np.pi)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        if idx < n_positive:
            center = rng.uniform(-margin, margin, size=2)
            source_ids = np.array(sorted(tree.query_ball_point(center, config.crop_radius_m)), dtype=np.int64)
            keep = rng.random(len(source_ids)) >= config.dropout
            source_ids = source_ids[keep]
            local = (xy[source_ids] - center) @ rotation
            appearance = features[source_ids].copy()
            truth = np.array([*center, theta])  # Map = R(theta) query + center.
        else:
            # A fresh independent point process; it is never inserted into the map.
            count = rng.poisson(config.density * np.pi * config.crop_radius_m**2 * (1 - config.dropout))
            angle = rng.uniform(-np.pi, np.pi, count)
            radius = config.crop_radius_m * np.sqrt(rng.random(count))
            local = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
            appearance = rng.random((count, 3))
            if config.color_mode == "constant":
                appearance[:] = 0.5
            source_ids, truth = np.full(count, -1, dtype=np.int64), None
        local += rng.normal(0, config.voting.position_noise_std_m, local.shape)
        appearance = np.clip(appearance + rng.normal(0, config.color_noise_std, appearance.shape), 0, 1)
        if config.color_mode == "shuffled":
            appearance = appearance[shuffle_rng.permutation(len(appearance))]
        queries.append(Query(local, appearance, truth, source_ids))
    return queries


def pose_errors(prediction: dict | None, truth: np.ndarray | None) -> tuple[float | None, float | None]:
    if prediction is None or truth is None:
        return None, None
    pose = np.asarray(prediction["pose"])
    return float(np.linalg.norm(pose[:2] - truth[:2])), float(abs(np.degrees(wrap_angle(pose[2] - truth[2]))))


def prediction_row(prediction: dict | None, truth: np.ndarray | None, config: BenchmarkConfig) -> dict:
    translation, rotation = pose_errors(prediction, truth)
    correct = (translation is not None and translation <= config.success_translation_m
               and rotation <= config.success_rotation_deg)
    return {"positive": truth is not None, "predicted": prediction is not None, "correct": bool(correct),
            "translation_error_m": translation, "rotation_error_deg": rotation,
            "confidence": prediction["confidence"] if prediction else None,
            "score": prediction["score"] if prediction else None,
            "support": prediction["support"] if prediction else 0,
            "pose_x": prediction["pose"][0] if prediction else None,
            "pose_y": prediction["pose"][1] if prediction else None,
            "pose_angle_rad": prediction["pose"][2] if prediction else None}


def precision_recall(rows: list[dict]) -> list[dict]:
    """Localization PR: denominator is ALL in-map queries, including misses.

    Wrong accepted poses and accepted absent queries are false positives. Score
    ties are accepted together. This is not binary AP over only successful poses.
    """
    positives = sum(row["positive"] for row in rows)
    predicted = sorted((r for r in rows if r["predicted"]), key=lambda r: r["confidence"], reverse=True)
    curve = [{"threshold": None, "precision": 1.0, "recall": 0.0, "accepted": 0}]
    accepted, true_positives, cursor = 0, 0, 0
    while cursor < len(predicted):
        threshold = predicted[cursor]["confidence"]
        while cursor < len(predicted) and predicted[cursor]["confidence"] == threshold:
            accepted += 1
            true_positives += int(predicted[cursor]["correct"])
            cursor += 1
        curve.append({"threshold": threshold, "precision": true_positives / accepted,
                      "recall": true_positives / positives if positives else 0.0, "accepted": accepted})
    return curve


def calibrate_threshold(rows: list[dict], config: BenchmarkConfig) -> float | None:
    eligible = [p for p in precision_recall(rows) if p["accepted"] >= config.calibration_min_accepts
                and p["precision"] >= config.target_precision]
    if not eligible:
        return None  # Explicit reject-all, not a non-JSON Infinity threshold.
    return max(eligible, key=lambda p: (p["recall"], p["precision"], p["threshold"]))["threshold"]


def operating_metrics(rows: list[dict], threshold: float | None) -> dict:
    accepted = [r for r in rows if threshold is not None and r["predicted"] and r["confidence"] >= threshold]
    positives = sum(r["positive"] for r in rows)
    negatives = len(rows) - positives
    tp = sum(r["correct"] for r in accepted)
    return {"threshold": threshold, "accepted": len(accepted), "true_positives": tp,
            "precision": tp / len(accepted) if accepted else None,
            "recall": tp / positives if positives else 0.0,
            "negative_false_accept_rate": sum(not r["positive"] for r in accepted) / negatives if negatives else None}


def _save_queries(path: Path, queries: list[Query]) -> None:
    offsets = np.cumsum([0] + [len(q.xy) for q in queries])
    np.savez_compressed(path, offsets=offsets, xy=np.concatenate([q.xy for q in queries]),
                        features=np.concatenate([q.features for q in queries]),
                        source_ids=np.concatenate([q.source_ids for q in queries]),
                        truth=np.array([q.truth if q.truth is not None else [np.nan] * 3 for q in queries]))


def run_benchmark(out: Path, config: BenchmarkConfig, *, overwrite: bool = False,
                  progress: Callable[[str], None] | None = print) -> dict:
    config.validate()
    prepare_output_dir(out, overwrite)
    write_json(out / "config.json", asdict(config))
    raw, index_stats = [], []
    for seed in config.seeds:
        xy, features = nested_map(config, seed)
        seed_dir = out / f"seed_{seed}"
        seed_dir.mkdir()
        np.savez_compressed(seed_dir / "map.npz", xy=xy, features=features)
        query_sets = {"calibration": make_queries(xy, features, config, seed, calibration=True),
                      "test": make_queries(xy, features, config, seed, calibration=False)}
        for split, queries in query_sets.items():
            _save_queries(seed_dir / f"{split}_queries.npz", queries)
        if progress:
            progress(f"Seed {seed}: building nested index at {config.map_sizes[-1]:,} points")
        start = perf_counter()
        largest_index = QuadIndex.build(xy, features, config.voting)
        full_build_s = perf_counter() - start
        last_vertex = largest_index.tuples.max(axis=1)
        for size in config.map_sizes:
            if progress:
                progress(f"Seed {seed}: building {size:,}-point quad index")
            start = perf_counter()
            if size == config.map_sizes[-1]:
                index = largest_index
            else:
                # Every small-map tuple persists in every larger map. In
                # particular, an index budget must not resample true tuples
                # independently at each size and confound saturation with coverage.
                keep = last_vertex < size
                hashes, tuples = largest_index.hashes[keep], largest_index.tuples[keep]
                index = QuadIndex(xy[:size], features[:size], tuples, hashes, cKDTree(hashes))
            index_stats.append({"seed": seed, "map_size": size, "quad_count": len(index.tuples),
                                "build_s": perf_counter() - start,
                                "full_index_build_s": full_build_s,
                                "array_bytes": index.xy.nbytes + index.features.nbytes + index.tuples.nbytes + index.hashes.nbytes})
            start = perf_counter()
            map_tree = cKDTree(index.xy)
            index_stats[-1]["verification_tree_build_s"] = perf_counter() - start
            # Persist the actual index, not only RNG seeds; KD trees can be rebuilt.
            np.savez_compressed(seed_dir / f"index_{size}.npz", tuples=index.tuples, hashes=index.hashes)
            for split, queries in query_sets.items():
                for query_id, query in enumerate(queries):
                    if progress and query_id % 10 == 0:
                        progress(f"Seed {seed}, map {size:,}: {split} query {query_id + 1}/{len(queries)}")
                    stream_seed = int(np.random.SeedSequence([seed, 3 if split == "test" else 4, query_id]).generate_state(1)[0])
                    snapshots = query_votes(index, query.xy, query.features, config.sample_budgets,
                                            config.voting, seed=stream_seed,
                                            verification=config.verification, density=config.density, map_tree=map_tree,
                                            geometry_verifier=(GeometryVerifier(index.xy, query.xy, config.density,
                                                               config.verification, map_tree=map_tree)
                                                               if config.include_geometry_verifier else None))
                    for budget, snapshot in snapshots.items():
                        for method, result in snapshot["methods"].items():
                            prediction = result["best"]
                            stop = result["early_stop"]
                            early = prediction_row(stop["prediction"] if stop else None, query.truth, config)
                            raw.append({"seed": seed, "split": split, "map_size": size, "budget": budget,
                                        "method": method, "query_id": query_id, "query_points": len(query.xy),
                                        **prediction_row(prediction, query.truth, config),
                                        **{k: v for k, v in snapshot.items() if k != "methods"},
                                        "method_verification_s": result["verification_s"],
                                        "method_verification_count": result["verification_count"],
                                        "vote_correct": prediction_row(result["vote_best"], query.truth, config)["correct"],
                                        "early_stop_samples": stop["samples_used"] if stop else None,
                                        "early_stop_correct": early["correct"],
                                        "early_stop_ball_candidates": stop["ball_candidates"] if stop else None})
            _write_csv(out / "results.csv", raw)  # Checkpoint each completed map.
    summary = summarize(raw, index_stats, config)
    write_json(out / "summary.json", summary)
    _write_csv(out / "index_stats.csv", index_stats)
    plot_benchmark(out, raw, summary, config)
    (out / "report.md").write_text(markdown_report(summary, config), encoding="utf-8")
    return summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw: list[dict], indices: list[dict], config: BenchmarkConfig) -> dict:
    groups = []
    for size in config.map_sizes:
        for budget in config.sample_budgets:
            for method in config.methods:
                subset = [r for r in raw if r["map_size"] == size and r["budget"] == budget and r["method"] == method]
                calibration = [r for r in subset if r["split"] == "calibration"]
                test = [r for r in subset if r["split"] == "test"]
                threshold = calibrate_threshold(calibration, config)
                positive = [r for r in test if r["positive"]]
                per_seed = [np.mean([r["correct"] for r in positive if r["seed"] == seed]) for seed in config.seeds]
                curve = precision_recall(test)
                ap = sum((b["recall"] - a["recall"]) * b["precision"] for a, b in zip(curve, curve[1:]))
                early = [r for r in test if r["early_stop_samples"] is not None]
                groups.append({"map_size": size, "budget": budget, "method": method,
                               "positive_queries": len(positive), "negative_queries": len(test) - len(positive),
                               "recall_top1": float(np.mean([r["correct"] for r in positive])),
                               "recall_seed_min": float(min(per_seed)), "recall_seed_max": float(max(per_seed)),
                               "localization_ap": ap, "pr_curve": curve,
                               "calibration": operating_metrics(calibration, threshold),
                               "test_operating_point": operating_metrics(test, threshold),
                               "mean_samples_used": float(np.mean([r["samples_used"] for r in test])),
                               "mean_ball_candidates": float(np.mean([r["ball_candidates"] for r in test])),
                               "mean_pose_votes": float(np.mean([r["pose_votes"] for r in test])),
                               "mean_lookup_ms": 1000 * float(np.mean([r["lookup_s"] for r in test])),
                               "mean_feature_ms": 1000 * float(np.mean([r["feature_s"] for r in test])),
                               "mean_verification_ms": 1000 * float(np.mean([r["verification_s"] for r in test])),
                               "mean_method_verification_ms": 1000 * float(np.mean([r["method_verification_s"] for r in test])),
                               "mean_method_verification_count": float(np.mean([r["method_verification_count"] for r in test])),
                               "vote_recall": float(np.mean([r["vote_correct"] for r in positive])),
                               "mean_prepare_ms": 1000 * float(np.mean([r["prepare_s"] for r in test])),
                               "mean_hash_probes": float(np.mean([r["hash_probes"] for r in test])),
                               "mean_joint_ms": 1000 * float(np.mean([r["search_s"] for r in test])),
                               "early_stop": {"accepted": len(early),
                                              "precision": sum(r["early_stop_correct"] for r in early) / len(early) if early else None,
                                              "recall": sum(r["early_stop_correct"] for r in early) / len(positive),
                                              "median_samples": float(np.median([r["early_stop_samples"] for r in early])) if early else None}})
    return {"config": asdict(config), "indices": indices, "groups": groups,
            "metric_notes": "Pose-threshold localization recall; PR denominator includes every positive query. "
                            "Bands show the range across map seeds, not confidence intervals. "
                            "Calibration thresholds are chosen without test labels. "
                            "All enabled methods receive identical exhaustive radius candidates and sample prefixes. "
                            "ALL decisions use additional-point verification; votes only select hypotheses. "
                            "The verify-all baseline checks every fitted hypothesis. "
                            "Joint runtime includes all enabled methods; feature and verification costs are separately measured."}


def plot_benchmark(out: Path, raw: list[dict], summary: dict, config: BenchmarkConfig) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 140, "savefig.bbox": "tight"})
    colors = {"plain_qpi": "#65758b", "color_qpi": "#007f73", "verified_qpi": "#bd641a"}
    groups = summary["groups"]

    def save(fig, name):
        fig.savefig(out / f"{name}.png")
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)

    for axis, fixed, name, xlabel in (
        ("map_size", config.map_plot_samples, "map_size", "Map points (constant spatial density)"),
        ("budget", config.map_sizes[-1], "sample_budget", "Sampled local quads (shared prefixes)"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
        other = "budget" if axis == "map_size" else "map_size"
        for method, label in config.methods.items():
            rows = [g for g in groups if g["method"] == method and g[other] == fixed]
            xs = [g[axis] for g in rows]
            axes[0].plot(xs, [g["recall_top1"] for g in rows], "o-", label=label, color=colors[method])
            axes[0].fill_between(xs, [g["recall_seed_min"] for g in rows], [g["recall_seed_max"] for g in rows], color=colors[method], alpha=0.13)
            axes[1].plot(xs, [g["test_operating_point"]["recall"] for g in rows], "o-", label=label, color=colors[method])
        for ax in axes:
            ax.set(xlabel=xlabel, ylabel="Localization recall", ylim=(-0.025, 1.025), xscale="log")
            ax.grid(alpha=0.2)
            ax.legend(loc="best", fontsize=9)
        axes[0].set_title("Top-1 pose recall · band = seed range")
        axes[1].set_title(f"Recall at calibration precision ≥ {config.target_precision:.0%}\nTest precision reported separately", fontsize=11)
        suffix = f"{fixed} local quad samples" if axis == "map_size" else f"{fixed:,} map points"
        fig.suptitle(f"{suffix} · success ≤ {config.success_translation_m:g} m and {config.success_rotation_deg:g}°", fontsize=13)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(6.6, 4.7), layout="constrained")
    for method, label in config.methods.items():
        group = next(g for g in groups if g["method"] == method and g["map_size"] == config.map_sizes[-1] and g["budget"] == config.map_plot_samples)
        curve = group["pr_curve"]
        ax.step([p["recall"] for p in curve], [p["precision"] for p in curve], where="pre", label=f"{label} · AP {group['localization_ap']:.3f}", color=colors[method])
        point = group["test_operating_point"]
        if point["precision"] is not None:
            ax.scatter(point["recall"], point["precision"], color=colors[method], marker="s", zorder=3)
    ax.set(xlabel="Correct accepted poses / all in-map queries", ylabel="Correct poses / all accepted predictions",
           xlim=(-0.025, 1.025), ylim=(-0.025, 1.025),
           title=f"Localization PR · {config.map_sizes[-1]:,} points · {config.map_plot_samples} quads\nSquares: independently calibrated operating points")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left")
    save(fig, "precision_recall")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    rows = [g for g in groups if g["method"] == "plain_qpi" and g["budget"] == config.map_plot_samples]
    xs = [g["map_size"] for g in rows]
    axes[0].plot(xs, [g["mean_ball_candidates"] / g["mean_samples_used"] if g["mean_samples_used"] else 0 for g in rows], "o-", color="#7851a9")
    axes[0].set(ylabel="Returned map quads per local sample", title="Geometric hash saturation")
    axes[1].plot(xs, [g["mean_lookup_ms"] for g in rows], "o-", label="Radius lookups", color="#65758b")
    axes[1].plot(xs, [g["mean_feature_ms"] for g in rows], "o-", label="Color-weight overhead", color="#007f73")
    if config.include_geometry_verifier:
        axes[1].plot(xs, [g["mean_verification_ms"] for g in rows], "o-", label="Verification overhead", color="#bd641a")
    axes[1].set(ylabel="Mean milliseconds / query", title="Shared retrieval and extra color cost")
    axes[1].legend(fontsize=9)
    for method, label in config.methods.items():
        selected = [g for g in groups if g["method"] == method and g["budget"] == config.map_plot_samples]
        axes[2].plot(xs, [g["test_operating_point"]["precision"] if g["test_operating_point"]["precision"] is not None else np.nan for g in selected], "o-", color=colors[method], label=label)
    axes[2].set(ylabel="Held-out precision", title="Does calibration transfer?", ylim=(-0.025, 1.025))
    axes[2].axhline(config.target_precision, color="black", linestyle=":", linewidth=1)
    axes[2].legend(fontsize=9)
    for ax in axes:
        # An all-reject calibration has only NaN precision values. Matplotlib
        # then has no finite x/y pairs from which to infer positive log limits.
        ax.set_xlim(min(xs) * 0.9, max(xs) * 1.1)
        ax.set(xscale="log", xlabel="Map points")
        ax.grid(alpha=0.2)
    save(fig, "diagnostics")

    archive = np.load(out / f"seed_{config.seeds[0]}" / "map.npz")
    queries = np.load(out / f"seed_{config.seeds[0]}" / "test_queries.npz")
    end = queries["offsets"][1]
    truth = queries["truth"][0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    xy, rgb = archive["xy"][:config.map_sizes[0]], archive["features"][:config.map_sizes[0]]
    axes[0].scatter(xy[:, 0], xy[:, 1], c=rgb, s=10)
    axes[0].add_patch(plt.Circle(truth[:2], config.crop_radius_m, fill=False, edgecolor="black", linewidth=1.5))
    axes[0].set_title("Noise-free RGB map · query crop")
    axes[1].scatter(queries["xy"][:end, 0], queries["xy"][:end, 1], c=queries["features"][:end], s=30)
    axes[1].set_title("Noisy, rotated query with dropout")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set(xlabel="x (m)", ylabel="y (m)")
    save(fig, "example")


def markdown_report(summary: dict, config: BenchmarkConfig) -> str:
    lines = ["# Colored-dot QPI benchmark", "", summary["metric_notes"], "",
             f"Noise: position σ={config.voting.position_noise_std_m:g} m per axis; RGB σ={config.color_noise_std:g} on [0,1]. "
             f"Dropout={config.dropout:.0%}; ball radius={config.voting.hash_radius:g}; color mode={config.color_mode}.", "",
             f"Success: translation ≤ {config.success_translation_m:g} m AND rotation ≤ {config.success_rotation_deg:g}°. "
             "RGB weights are exp(-mean squared component error / (2 bandwidth²)).", "",
             f"## Map-size ablation at {config.map_plot_samples} sampled quads", "",
             "| Points | Method | Top-1 recall | Calibrated recall | Test precision | Negative false accepts | Ball candidates/query |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for g in summary["groups"]:
        if g["budget"] != config.map_plot_samples:
            continue
        op = g["test_operating_point"]
        precision = f"{op['precision']:.3f}" if op["precision"] is not None else "n/a (reject all)"
        lines.append(f"| {g['map_size']:,} | {METHODS[g['method']]} | {g['recall_top1']:.3f} | {op['recall']:.3f} | {precision} | {op['negative_false_accept_rate']:.3f} | {g['mean_ball_candidates']:.1f} |")
    lines += ["", f"## Local-sample ablation at {config.map_sizes[-1]:,} map points", "",
              "| Samples | Method | Top-1 recall | Localization AP | Early-stop recall | Early-stop precision |",
              "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for g in summary["groups"]:
        if g["map_size"] != config.map_sizes[-1]:
            continue
        early = g["early_stop"]
        precision = f"{early['precision']:.3f}" if early["precision"] is not None else "n/a"
        lines.append(f"| {g['budget']} | {METHODS[g['method']]} | {g['recall_top1']:.3f} | {g['localization_ap']:.3f} | {early['recall']:.3f} | {precision} |")
    lines += ["", "## Interpretation and limits", "",
              "The two voting methods use the same geometric index, exhaustive radius candidates, SE(2) residual gate, "
              "clusters and additional-point stopping rule. Only vote weights differ. After each quad, each voting "
              "method verifies one representative of its winning cluster, caching previously checked hypotheses. "
              "The representative is fitted from four points, which are excluded from verification. "
              "The optional verify-all baseline checks every fitted hypothesis. All methods use a background-aware "
              "geometric likelihood score and refine verified poses. This is an Astrometry-inspired adaptation, not a full reproduction. "
              "Fixed-budget curves continue after the recorded "
              "first stopping point. Pose agreement never triggers acceptance. Dependence between observations and "
              "selection among many hypotheses mean the likelihood score is not a certified error probability.", "",
              "Uniform independent RGB values are a favorable artificial descriptor. This experiment isolates the "
              "mechanism; it does not establish superiority on real place recognition. Constant/shuffled color controls, "
              "repeated colors and real descriptors are needed next. Post-retrieval color weighting cannot avoid the cost "
              "of returning every collision. It can reduce false decisions or the samples needed to decide, but a fixed "
              "ball lookup still grows with map size.", "",
              "Calibration and test queries are separate observations in the same maps and may overlap spatially. "
              "This is within-map calibration, not evidence of generalization to unseen maps. The target calibration "
              "precision is empirical; inspect held-out precision and false accepts. Thresholds are independently "
              "calibrated for each method, map size and sample budget.", "",
              "The index uses all valid quads from each anchor and triples among its nearest neighbors, rather than "
              "the older random gamma sampler. This controls coverage without adding query-specific ground-truth "
              "tuples. Query-source IDs are saved only for audits and never supplied to recognition.", "",
              "Static PNG/PDF plots: `map_size`, `sample_budget`, `precision_recall`, `diagnostics`, `example`. "
              "Raw observations: `results.csv`; index costs: `index_stats.csv`; exact arrays and indices: `seed_*/*.npz`.", ""]
    return "\n".join(lines)
