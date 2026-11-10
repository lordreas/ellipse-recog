"""Final four-method ablations, with separately timed actual early exits."""
import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.benchmark import BenchmarkConfig, make_queries, nested_map, pose_errors, _save_queries
from ellipse_recog.synthetic.qpi import QuadIndex, VotingConfig, query_votes
from ellipse_recog.synthetic.verification import GeometryVerifier, VerificationConfig


METHODS = {
    "astrometry": ("Astrometry.net-style*", "verified_qpi", "geometry"),
    "geometry": ("Geometry only", "plain_qpi", "geometry"),
    "voting": ("Feature voting", "color_qpi", "geometry"),
    "selection": ("Feature selection + voting", "color_qpi", "joint_distance"),
}
SIZES = (1000, 10000, 100000, 1000000)
POSITION_NOISE = (0., .02, .04, .06, .08, .12)
FEATURE_NOISE = (0., .03, .06, .12, .24, .5, 1.)


def config_for(selection, position, policy):
    radius = .08 if policy == "fixed" else max(.02, 2 * position)
    verification = .16 if policy == "fixed" else max(.04, 4 * position)
    config = VotingConfig(position_noise_std_m=position, hash_radius=radius,
                          fit_rms_m=verification, query_priority="span", index_quads_per_point=3)
    if selection == "joint_distance":
        config = replace(config, selection=selection, neighbors=12,
                         selection_radius_m=2, selection_feature_scale_m=4)
    return config, VerificationConfig(radius_m=verification)


def scenarios():
    result = {}
    def add(group, size, position, feature, policy):
        key = (size, position, feature, policy)
        result.setdefault(key, []).append(group)
    for position in (.04, .08):
        for size in SIZES:
            add("map_size", size, position, .03, "adaptive")
    for policy in ("fixed", "adaptive"):
        for position in POSITION_NOISE:
            add("position_noise", 100000, position, .03, policy)
    for position in (.04, .08):
        for feature in FEATURE_NOISE:
            add("feature_noise", 100000, position, feature, "adaptive")
    return result


def dump(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/benchmarks/qpi_final"))
    parser.add_argument("--seeds", default="210,220,230")
    parser.add_argument("--positives", type=int, default=20)
    parser.add_argument("--negatives", type=int, default=5)
    args = parser.parse_args()
    seeds = tuple(map(int, args.seeds.split(",")))
    args.out.mkdir(parents=True, exist_ok=True)
    base = BenchmarkConfig(map_sizes=SIZES, seeds=seeds, sample_budgets=(8,),
                           positive_queries=args.positives, negative_queries=args.negatives,
                           map_plot_samples=8)
    manifest = dict(base=asdict(base), methods=METHODS, position_noise=POSITION_NOISE,
                    feature_noise=FEATURE_NOISE, budget=8,
                    astrometry_note="2D Astrometry-inspired QPI retrieval + verification of every fitted hypothesis; not upstream solve-field.",
                    timing_note="Methods timed separately with actual early exit. Shared geometry-only results reused across feature-noise values. Indicative workstation timings.",
                    policy_note="Additional-point acceptance is fixed. No learned fallback or feature-noise adaptation. Fixed position sweep keeps hash/fit/verification radii .08/.16/.16; adaptive uses max(.02,2sigma)/max(.04,4sigma)/max(.04,4sigma).")
    manifest = json.loads(json.dumps(manifest))
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing experiment configuration differs")
    dump(path, manifest)
    all_rows = []
    for seed in seeds:
        folder = args.out / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        cache_dir = folder / "decisions"
        cache_dir.mkdir(exist_ok=True)
        xy, features = nested_map(base, seed)
        if not (folder / "map.npz").exists():
            np.savez_compressed(folder / "map.npz", xy=xy, features=features)
        indices = {}
        for selection in ("geometry", "joint_distance"):
            config, _ = config_for(selection, .04, "adaptive")
            index_path = folder / f"index_{selection}.npz"
            if index_path.exists():
                with np.load(index_path) as archive:
                    tuples, hashes = archive["tuples"], archive["hashes"]
                index = QuadIndex(xy, features, tuples, hashes, cKDTree(hashes))
            else:
                print(seed, "BUILD", selection, flush=True)
                start = perf_counter()
                index = QuadIndex.build(xy, features, config)
                np.savez_compressed(index_path, tuples=index.tuples, hashes=index.hashes)
                dump(folder / f"build_{selection}.json",
                     dict(seconds=perf_counter()-start, tuples=len(index.tuples)))
            assert len(index.tuples) == 3 * len(xy)
            indices[selection, len(xy)] = index
            last = index.tuples.max(axis=1)
            for size in SIZES[:-1]:
                keep = last < size
                tuples, hashes = index.tuples[keep], index.hashes[keep]
                indices[selection, size] = QuadIndex(xy[:size], features[:size], tuples, hashes, cKDTree(hashes))
        map_trees = {size: cKDTree(xy[:size]) for size in SIZES}
        geometry_digests = {}
        for (size, position, feature, policy), groups in scenarios().items():
            config, verification = config_for("geometry", position, policy)
            case = dict(map_size=size, position_noise=position, feature_noise=feature, policy=policy)
            queries = make_queries(xy, features, replace(base, voting=config, color_noise_std=feature),
                                   seed, calibration=False)
            digest = hashlib.sha256(b"".join(q.xy.tobytes() for q in queries)).hexdigest()
            if position in geometry_digests:
                assert geometry_digests[position] == digest
            geometry_digests[position] = digest
            query_path = folder / f"queries_p{position:g}_f{feature:g}.npz"
            if not query_path.exists():
                _save_queries(query_path, queries)
            keys, cached = {}, {}
            for method in METHODS:
                # No query features enter either of the first two algorithms.
                noise_key = "ignored" if method in ("astrometry", "geometry") else f"{feature:g}"
                keys[method] = cache_dir / f"{method}_n{size}_p{position:g}_f{noise_key}_r{config.hash_radius:g}.json"
                cached[method] = json.loads(keys[method].read_text()) if keys[method].exists() else []
            print(seed, case, "cached", {m:len(r) for m,r in cached.items()}, flush=True)
            for qid, query in enumerate(queries):
                stream = int(np.random.SeedSequence([seed, 3, qid]).generate_state(1)[0])
                order = np.random.default_rng(stream).permutation(list(METHODS))
                for method in order:
                    if len(cached[method]) > qid:
                        continue
                    _, implementation, selection = METHODS[method]
                    voting, _ = config_for(selection, position, policy)
                    index = indices[selection, size]
                    verifier = GeometryVerifier(index.xy, query.xy, base.density, verification,
                                                map_tree=map_trees[size])
                    start = perf_counter()
                    snapshot = query_votes(index, query.xy, query.features, (8,), voting, seed=stream,
                        geometry_verifier=verifier if method == "astrometry" else None,
                        verification=verification, density=base.density, map_tree=map_trees[size],
                        only_method=implementation, early_exit=True)[8]
                    elapsed = perf_counter()-start
                    result = snapshot["methods"][implementation]
                    stop = result["early_stop"]
                    prediction = stop["prediction"] if stop else None
                    dt, dr = pose_errors(prediction, query.truth)
                    cached[method].append(dict(seed=seed, query_id=qid, method=method,
                        positive=query.truth is not None, accepted=stop is not None,
                        correct=dt is not None and dt <= .5 and dr <= 5,
                        translation_error=dt, rotation_error=dr,
                        confidence=prediction["confidence"] if prediction else None,
                        seconds=elapsed, samples=snapshot["samples_used"],
                        ball_candidates=snapshot["ball_candidates"],
                        verification_count=result["verification_count"],
                        stored_quads=len(index.tuples), query_points=len(query.xy)))
                if (qid+1) % 5 == 0:
                    for method in METHODS:
                        dump(keys[method], cached[method])
                    print("  query", qid+1, "/", len(queries), flush=True)
            for method in METHODS:
                dump(keys[method], cached[method])
                for group in groups:
                    all_rows.extend(dict(**row, **case, group=group) for row in cached[method])
            with (args.out / "results.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
                writer.writeheader()
                writer.writerows(all_rows)
    dump(args.out / "complete.json", dict(seeds=seeds, rows=len(all_rows)))


if __name__ == "__main__":
    main()
