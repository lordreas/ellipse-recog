"""Time methods separately with real additional-point early exits.

Run after the study jobs finish to avoid concurrent benchmark load.
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from ellipse_recog.synthetic.benchmark import pose_errors
from ellipse_recog.synthetic.qpi import QuadIndex, VotingConfig, query_votes
from ellipse_recog.synthetic.verification import GeometryVerifier, VerificationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=90)
    parser.add_argument("--positives", type=int, default=10)
    parser.add_argument("--negatives", type=int, default=5)
    parser.add_argument("--budget", type=int, default=8)
    args = parser.parse_args()
    methods = ["plain_qpi", "color_qpi", "verified_qpi"]
    for root in args.runs:
        config = json.loads((root / "config.json").read_text())
        voting, verification = VotingConfig(**config["voting"]), VerificationConfig(**config["verification"])
        folder = root / f"seed_{args.seed}"
        def read(name):
            with np.load(folder / name) as archive:
                return {key: archive[key] for key in archive.files}
        data, saved, queries = read("map.npz"), read(f"index_{max(config['map_sizes'])}.npz"), read("test_queries.npz")
        index = QuadIndex(data["xy"], data["features"], saved["tuples"], saved["hashes"], cKDTree(saved["hashes"]))
        map_tree = cKDTree(data["xy"])
        query_ids = list(range(min(args.positives, config["positive_queries"])))
        query_ids += list(range(config["positive_queries"], config["positive_queries"] + min(args.negatives, config["negative_queries"])))
        rows = []
        rng = np.random.default_rng(1981)
        for query_id in query_ids:
            a, b = queries["offsets"][query_id:query_id + 2]
            xy, features = queries["xy"][a:b], queries["features"][a:b]
            stream = int(np.random.SeedSequence([args.seed, 3, query_id]).generate_state(1)[0])
            truth = queries["truth"][query_id] if query_id < config["positive_queries"] else None
            for method in rng.permutation(methods):
                # The spatial tree is an offline map resource, shared fairly.
                verifier = GeometryVerifier(index.xy, xy, config["density"], verification, map_tree=map_tree)
                start = perf_counter()
                snapshot = query_votes(index, xy, features, (args.budget,), voting, seed=stream,
                                       geometry_verifier=verifier if method == "verified_qpi" else None,
                                       verification=verification, density=config["density"], map_tree=map_tree,
                                       only_method=method, early_exit=True)[args.budget]
                seconds = perf_counter() - start
                result = snapshot["methods"][method]
                stop = result["early_stop"]
                dt, dr = pose_errors(stop["prediction"] if stop else None, truth)
                rows.append({"run": root.name, "seed": args.seed, "query_id": query_id,
                             "positive": truth is not None, "method": method, "budget": args.budget,
                             "accepted": stop is not None, "correct": dt is not None and dt <= config["success_translation_m"] and dr <= config["success_rotation_deg"],
                             "seconds": seconds, "samples": snapshot["samples_used"],
                             "ball_candidates": snapshot["ball_candidates"],
                             "verification_count": result["verification_count"],
                             "verification_s": result["verification_s"], "prepare_s": snapshot["prepare_s"]})
            print(root.name, "query", query_id, flush=True)
        with (root / "online_timings.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = []
        for method in methods:
            for population in ("all", "positive", "negative"):
                selected = [r for r in rows if r["method"] == method and
                            (population == "all" or r["positive"] == (population == "positive"))]
                accepted = [r for r in selected if r["accepted"]]
                summary.append({"method": method, "population": population, "queries": len(selected),
                                "median_ms": float(np.median([r["seconds"] for r in selected])) * 1000,
                                "mean_ms": float(np.mean([r["seconds"] for r in selected])) * 1000,
                                "mean_samples": float(np.mean([r["samples"] for r in selected])),
                                "mean_verified_hypotheses": float(np.mean([r["verification_count"] for r in selected])),
                                "accepted": len(accepted), "correct": sum(r["correct"] for r in accepted)})
        (root / "online_timings.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
