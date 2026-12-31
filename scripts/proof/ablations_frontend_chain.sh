#!/usr/bin/env bash
# Group C of docs/proof/ablations_final.md: extraction of every front-end setting (shared GPU lock, 12 GB), map builds
# (processor), map-only step and queries per setting (shared GPU lock), table. Log: data/work/ablations_final/logs/c_chain.log
set -u
WT="$(cd "$(dirname "$0")/../.." && pwd)"
M=/home/leonard/git/ellipse-recog
OUT=$WT/data/work/ablations_final
SETTINGS=$(env -u PYTHONPATH PYTHONPATH="$WT/src" "$M/.venv/bin/python" -c "import sys; sys.path.insert(0,'$WT/scripts/proof'); import ablations_frontend as C; print(' '.join(C.SETTINGS)); print(' '.join(k for k,v in C.SETTINGS.items() if v[0]=='fe'), file=sys.stderr)" 2>"$OUT/logs/c_fe.txt")
FE=$(cat "$OUT/logs/c_fe.txt")
py() { env -u PYTHONPATH PYTHONPATH="$WT/src" nice -n 10 "$M/.venv/bin/python" "$WT/scripts/proof/ablations_frontend.py" "$@"; }
gpu() { "$M/scripts/tools/gpu_lock.sh" shared "$M/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH PYTHONPATH="$WT/src" \
          nice -n 10 "$M/.venv/bin/python" "$WT/scripts/proof/ablations_frontend.py" "$@" < /dev/null; }
cd "$WT"
{
  echo "START $(date '+%F %T')"
  for s in $FE; do gpu extract --setting "$s"; echo "extract $s exit $? $(date '+%F %T')"; done
  for s in $SETTINGS; do
    "$M/scripts/tools/mem_run.sh" 12 env -u PYTHONPATH PYTHONPATH="$WT/src" nice -n 10 "$M/.venv/bin/python" \
      "$WT/scripts/proof/ablations_frontend.py" build --setting "$s" < /dev/null; echo "build $s exit $? $(date '+%F %T')"
    gpu run --setting "$s"; echo "run $s exit $? $(date '+%F %T')"
  done
  py table > "$OUT/logs/c_table.txt" 2>&1
  echo "table exit $?"
  echo "END c_chain $(date '+%F %T')"
} >> "$OUT/logs/c_chain.log" 2>&1
