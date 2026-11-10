"""Audit saved benchmark tuples using truth only AFTER sampling (never in matching).

Usage: uv run python scripts/audit_qpi.py data/benchmarks/qpi_color --budget 8
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from ellipse_recog.synthetic.qpi import VotingConfig, canonical_quad_batch, quad_query_variants, sample_query_quads, wrap_angle
from ellipse_recog.synthetic.legacy2d.recognition import estimate_transform, apply_transform


def audit(root: Path, budget: int, out: Path) -> dict:
    config = json.loads((root / "config.json").read_text())
    voting = VotingConfig(**{key: value for key, value in config["voting"].items()
                            if key in VotingConfig.__dataclass_fields__})
    sample_rows, query_rows = [], []
    for seed in config["seeds"]:
        folder = root / f"seed_{seed}"
        # NPZ arrays are decompressed on each __getitem__; materialize once.
        with np.load(folder / "map.npz") as archive:
            map_data = {key: archive[key] for key in archive.files}
        with np.load(folder / f"index_{max(config['map_sizes'])}.npz") as archive:
            index = {key: archive[key] for key in archive.files}
        with np.load(folder / "test_queries.npz") as archive:
            queries = {key: archive[key] for key in archive.files}
        lookup = {tuple(sorted(t)): i for i, t in enumerate(index["tuples"])}
        for query_id in range(config["positive_queries"]):
            start, end = queries["offsets"][query_id:query_id + 2]
            xy, source = queries["xy"][start:end], queries["source_ids"][start:end]
            truth = queries["truth"][query_id]
            seed_stream = int(np.random.SeedSequence([seed, 3, query_id]).generate_state(1)[0])
            quads, _ = sample_query_quads(xy, voting, budget, seed_stream, queries["features"][start:end])
            local = []
            for sample, quad in enumerate(quads, start=1):
                clean = map_data["xy"][source[quad]]
                _, _, valid = canonical_quad_batch(clean[None])
                row = {"seed": seed, "query_id": query_id, "sample": sample,
                       "clean_valid": bool(valid[0]), "indexed": False, "ordering_present": False,
                       "hash_hit": False, "fit_passes": False, "pose_correct": False,
                       "hash_distance": None, "translation_error_m": None, "rotation_error_deg": None,
                       "category": "clean_quad_invalid" if not valid[0] else "valid_but_not_indexed"}
                index_row = lookup.get(tuple(sorted(source[quad])))
                if index_row is not None:
                    row["indexed"] = True
                    hashes, orders = quad_query_variants(xy[quad], voting.position_noise_std_m,
                                                        radius=voting.hash_radius if voting.symmetry_mode == "feasible" else None)
                    matched = np.all(source[quad[orders]] == index["tuples"][index_row], axis=1)
                    row["ordering_present"] = bool(matched.any())
                    row["category"] = "ordering_missing"
                    if matched.any():
                        distance = float(np.linalg.norm(hashes[matched][0] - index["hashes"][index_row]))
                        row["hash_distance"], row["hash_hit"] = distance, distance <= voting.hash_radius
                        row["category"] = "hash_radius_miss"
                        if row["hash_hit"]:
                            ordered_xy = xy[quad[orders[matched][0]]]
                            target = map_data["xy"][index["tuples"][index_row]]
                            pose = estimate_transform(ordered_xy, target)
                            rms = np.sqrt(np.mean(np.sum((apply_transform(ordered_xy, pose) - target)**2, axis=1)))
                            row["fit_passes"] = bool(rms <= voting.fit_rms_m)
                            rotation = np.asarray(pose["rotation"])
                            angle = math.atan2(rotation[1, 0], rotation[0, 0])
                            dt = float(np.linalg.norm(np.array(pose["translation_m"]) - truth[:2]))
                            dr = abs(math.degrees(wrap_angle(angle - truth[2])))
                            row["translation_error_m"], row["rotation_error_deg"] = dt, dr
                            row["pose_correct"] = row["fit_passes"] and dt <= config["success_translation_m"] and dr <= config["success_rotation_deg"]
                            row["category"] = "true_tuple_retrieved" if row["fit_passes"] else "fit_gate_miss"
                local.append(row)
            sample_rows.extend(local)
            query_rows.append({"seed": seed, "query_id": query_id,
                               **{field: sum(row[field] for row in local) for field in
                                  ("indexed", "hash_hit", "fit_passes", "pose_correct")}})
    summary = {"benchmark": str(root), "budget": budget, "positive_queries": len(query_rows),
               "samples": len(sample_rows), "sample_categories": dict(Counter(r["category"] for r in sample_rows)),
               "query_coverage": {field: sum(r[field] > 0 for r in query_rows) for field in
                                  ("indexed", "hash_hit", "fit_passes", "pose_correct")},
               "note": "Exact-source-tuple audit only. Other approximate hypotheses can also localize a query. "
                       "Truth is used exclusively after sampling, not by the recognition algorithm."}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, rows in (("samples.csv", sample_rows), ("queries.csv", query_rows)):
        with (out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("budget must be positive")
    print(json.dumps(audit(args.benchmark, args.budget, args.out or args.benchmark / "audit"), indent=2))
