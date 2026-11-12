#!/usr/bin/env bash
# D2 with the engine's 4-DoF fit: second levelling from thin vertical clusters (scan only), vote_dof 'gravity',
# extra.fit 'gravity'; permissive decision (every top group answered) so that decision rules can be calibrated
# on M1 and applied unchanged to plot D2 (scripts/forest/d2_decision.py). One process at a time, memory-limited.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
L=data/work/demos/forest/logs
D2="scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py"
for p in m1 d2; do [ -f data/work/demos/forest/d2/${p}_level2.done ] || { $D2 level2 --plot $p > $L/d2_level2_$p.log 2>&1 && touch data/work/demos/forest/d2/${p}_level2.done; }; done
G='"vote_dof": "gravity", "accept_count": 0.0, "accept_slope": 0.0'
E='"extra": {"fit": "gravity", "lookup_chunk": 128}'
LIK='"vote_weight": "likelihood", "decision": "likelihood", "sigma": 0.25, "log_odds_threshold": 0.0'
X="--map-session 2023-03_exp20-d2"
$D2 eval --plot m1 --variant trunks --level2 --part tune --chance --engine-json "{$G, $E}" --name d2g_m1_trunks > $L/d2g_m1_trunks.log 2>&1
$D2 eval --plot m1 --variant trunks --level2 --part tune --engine-json "{$G, $LIK, $E}" --name d2g_m1_trunks_lik > $L/d2g_m1_trunks_lik.log 2>&1
$D2 eval --plot d2 --variant trunks --level2 --part report $X --chance --debug 30 --engine-json "{$G, $E}" --name d2g_d2x_trunks > $L/d2g_d2x_trunks.log 2>&1
$D2 eval --plot d2 --variant trunks --level2 --part report $X --engine-json "{$G, $LIK, $E}" --name d2g_d2x_trunks_lik > $L/d2g_d2x_trunks_lik.log 2>&1
$D2 eval --plot d2 --variant trunks --level2 --part report --debug 30 --engine-json "{$G, $E}" --name d2g_d2_trunks > $L/d2g_d2_trunks.log 2>&1
$D2 eval --plot d2 --variant trunks --level2 --part report --engine-json "{$G, $LIK, $E}" --name d2g_d2_trunks_lik > $L/d2g_d2_trunks_lik.log 2>&1
