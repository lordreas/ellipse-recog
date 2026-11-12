#!/usr/bin/env bash
# Timing of every demo on the idle machine, one job at a time (lead session, 2026-11-12).
# Usage: scripts/tools/idle_timings.sh   -> data/work/demos/_status/idle_timings.log
# The figure watcher is paused meanwhile. Each job runs under the memory limit.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
LOG=data/work/demos/_status/idle_timings.log
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
pkill -STOP -f scripts/viz/watch.py 2>/dev/null
{
echo "=== idle timings, start $(date '+%F %T'); load: $(uptime | sed 's/.*load/load/'); GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
echo "--- Boreas, shared engine (PyTorch), validation: planar quads and frozen triples"
scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/core/engine_bench.py --only planar tri_frozen 2>&1 | tail -25
echo "--- EuRoC engine rows"
scripts/vio/time_engine.sh 2>&1 | tail -8
scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/vio/run_engine.py --source okvis --variant time_tri_t5_g32 --cfg configs/euroc/radius.toml --max-queries 20 --set extra.timed=true 'vote_dof="gravity"' 'extra.tuple="triple_gravity"' groups=32 > /dev/null 2>&1
env -u PYTHONPATH uv run python -c "import pandas as pd; d=pd.read_csv('data/work/demos/euroc/raw/time_tri_t5_g32.csv'); d=d[d.has_pose]; print('time_tri_t5_g32', 'median ms', round(d.time_ms.median(), 1), 'p90', round(d.time_ms.quantile(0.9), 1), 'n', len(d))" 2>&1 | tail -1
echo "--- VIGOR, per stage"
(cd scripts/vigor && ../tools/mem_run.sh 10 env -u PYTHONPATH uv run python g4_timing.py --n 30 2>&1 | tail -12)
echo "--- Forest, engine with the 4-DoF fit, between sessions (report pair)"
scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/forest/d3_treeloc.py --config configs/forest/d3_gravity.toml --mode inter --query V03 --map V04 --part report --name timing_q03_m04 2>&1 | tail -4
env -u PYTHONPATH uv run python -c "import pandas as pd; d=pd.read_csv('data/work/demos/forest/results/timing_q03_m04.csv'); print('forest engine time_ms median', round(d.time_ms.median(), 1), 'p90', round(d.time_ms.quantile(0.9), 1), 'n', len(d))" 2>&1 | tail -1
echo "--- Floor plan, frozen variant, tuning run"
scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/floorplan/engine_run.py --config configs/floorplan/C5L_final.toml --tune floor_1_2025-05-05_run_1 --floors 1 --debug 0 --variant timing_C5L_final 2>&1 | tail -4
env -u PYTHONPATH uv run python -c "import pandas as pd; d=pd.read_csv('data/work/demos/floorplan/results/timing_C5L_final.csv'); print('floor plan engine time_ms median', round(d.time_ms.median(), 1), 'p90', round(d.time_ms.quantile(0.9), 1), 'n', len(d))" 2>&1 | tail -1
echo "=== end $(date '+%F %T')"
} > "$LOG" 2>&1
pkill -CONT -f scripts/viz/watch.py 2>/dev/null
