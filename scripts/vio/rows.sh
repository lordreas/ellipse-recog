#!/bin/bash
# All V3 / V4 / V5 rows of the EuRoC demo on the OKVIS2-X export (one command per stream; two streams in parallel).
# Each row: run_engine.py (accept-all, or the engine's llr decision) -> decide.py (line chosen on the tune part)
# -> results/<variant>.csv + .summary.json; table: scripts/vio/report.py. Every job runs under mem_run.sh.
# Usage: scripts/vio/rows.sh A   and   scripts/vio/rows.sh B   (or: all, sequentially)
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
C=configs/euroc/radius.toml
G="'vote_dof=\"gravity\"' extra.max_tilt_deg=10"
T8="take=8 query_cap=12000"
COV="'gate=\"covariance\"' gate_quantile=0.5 extra.map_var_max=0.002 extra.reach_max=0.1 extra.lookup_cell=0.1 extra.lookup_chunk=256"
A=(
  "full_t5 --cfg $C"
  "grav_tilt_t5 --cfg $C --set $G"
  "grav_tilt_t8 --cfg $C --set $G $T8"
  "grav_fit_t5 --cfg $C --set $G 'extra.fit=\"gravity\"'"
  "lik_fit_t8_T1 --cfg $C --set 'vote_dof=\"gravity\"' 'extra.fit=\"gravity\"' $T8 'vote_weight=\"likelihood\"' --sets T=1.0"
  "lik_tilt_t8_T2_llr --cfg $C --set $G $T8 'vote_weight=\"likelihood\"' 'decision=\"likelihood\"' extra.p_found=0.5 extra.density_radius=0.5 log_odds_threshold=18.6 extra.log_odds_slope=0.25 --sets T=2.0"
  "grav_tilt_t8_causal --cfg $C --version causal --set $G $T8"
  "scale_grav_tilt_t5 --cfg $C --scale 0.7 1.4 --set $G 'scale=\"normalised\"' vote_scale=true extra.scale_gate=3.0 --sets scale_sigma=0.2"
)
B=(
  "cov_grav_tilt_t5 --cfg $C --set $G $COV"
  "covISO_grav_tilt_t5 --cfg $C --set $G $COV --sets 'cov_mode=\"isotropic\"' cov_sigma=0.02"
  "covRange_grav_tilt_t5 --cfg $C --set $G 'gate=\"covariance\"' gate_quantile=0.95 extra.map_var_max=0.004 extra.reach_max=0.25 extra.lookup_cell=0.1 extra.lookup_chunk=64 --sets 'cov_mode=\"range\"' cov_k=0.56 cov_a=0.005 cov_b=0.01"
  "grav_tilt_t5_r015 --cfg $C --set $G hash_radius=0.15 extra.lookup_chunk=128"
  "grav_tilt_t5_r010 --cfg $C --set $G hash_radius=0.10"
  "grav_tilt_t8_r015 --cfg $C --gpu-gb 2.2 --set $G $T8 hash_radius=0.15 extra.lookup_chunk=32 extra.fit_chunk=65536"
)
case "$1" in
  A) scripts/vio/queue.sh "${A[@]}" ;;
  B) scripts/vio/queue.sh "${B[@]}" ;;
  *) scripts/vio/queue.sh "${A[@]}" "${B[@]}" ;;
esac
# feature-only baseline (V5) and the table
scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/vio/visual_baseline.py --variant visual --source okvis
scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/vio/decide.py visual --by-room > /dev/null
env -u PYTHONPATH uv run python scripts/vio/report.py
