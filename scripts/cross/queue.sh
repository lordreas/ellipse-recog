#!/usr/bin/env bash
# The remaining GPU jobs of docs/cross_dataset.md one after the other (one GPU job of this agent at a time).
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
PACKS="cc" scripts/cross/run_map.sh joint:loo-cc cross-loo-cc 12 -- --truth-like all5bu
PACKS="venman" scripts/cross/run_map.sh joint:loo-venman cross-loo-venman 12 -- --truth-like all5bu
PACKS="d2" scripts/cross/run_map.sh joint:loo-d2 cross-loo-d2 12 -- --truth-like all5bu
scripts/cross/run_scale.sh e250 v3_quat_nb_q 14
