#!/usr/bin/env bash
# docs/corners_check.md: objects plus three-plane corners on Glen Shields test and the freeway, one run each.
#   scripts/study/run_corners_check.sh extract <config> <split> <first worker> <last worker>
#       corner cache of the map keyframes and queries: independent workers of one thread, nice 10, each through
#       mem_run.sh; resumable (one cache file per frame, claim files); timing rows in data/work/demos/corners_check/
#   scripts/study/run_corners_check.sh prebuild <config> <method> ...     map folder and engine cache (processor)
#   scripts/study/run_corners_check.sh run <run id> <config> <split> <method> ...   one GPU run (shared lock)
set -uo pipefail
cd "$(dirname "$0")/../.."
D=data/work/demos/corners_check
mkdir -p "$D/logs"
case "${1:-}" in
  extract)
    cfg="$2"; split="$3"; first="$4"; last="$5"
    tag="$(basename "$cfg" .toml)-$split"
    L="$D/extract-$tag"
    mkdir -p "$L"
    if [ "$first" = 0 ]; then
      scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/study/corners_extract.py --config "$cfg" \
        --method tri_corners_w1 --split "$split" --log-dir "$L" --reset-claims
    fi
    pids=()
    for k in $(seq "$first" "$last"); do
      nice -n 10 scripts/tools/mem_run.sh 3 env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 uv run python scripts/study/corners_extract.py --config "$cfg" --method tri_corners_w1 \
        --split "$split" --worker "$k" --log-dir "$L" > "$L/w$k.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    tail -n 1 "$L"/w*.log ;;
  prebuild)
    cfg="$2"; shift 2
    nice -n 10 scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 uv run python scripts/study/map_prebuild.py --config "$cfg" --methods "$@" \
      > "$D/logs/prebuild-$(basename "$cfg" .toml)-$1.log" 2>&1
    tail -n 4 "$D/logs/prebuild-$(basename "$cfg" .toml)-$1.log" ;;
  run)
    id="$2"; cfg="$3"; split="$4"; shift 4
    if [ -e "data/work/runs/$id" ]; then echo "data/work/runs/$id exists" >&2; exit 2; fi
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python -m ellipse_recog.eval.run --config "$cfg" \
      --split "$split" --methods "$@" --run-id "$id" > "$D/logs/run_$id.log" 2>&1
    tail -n 3 "$D/logs/run_$id.log" ;;
  *) echo "usage: run_corners_check.sh extract|prebuild|run ..." >&2; exit 2 ;;
esac
