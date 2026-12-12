#!/usr/bin/env bash
# R = 900 (101 M landmarks) on the whole map for one world (SYNTH_WORLD): map files built again from the seeds, then per
# quota (256, 512, 128; one table at a time): table, answer runs (21 levels and the controls), timing run, table removed;
# at the end the map files are removed (the plane world keeps its design table for the reduced runs). Tables of the worlds
# with heights on the external disk (TDIR, linked). Every load runs through big.sh (exclusive lock, host limit 22-23 GB,
# started only with at least 28 GB available). A failing step ends the script (one attempt).
#   SYNTH_WORLD=h1 scripts/synth_saturation/r900.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
export OMP_NUM_THREADS=1
export SYNTH_WORLD=${SYNTH_WORLD:-plane}
MEM=/home/leonard/git/ellipse-recog/scripts/tools/mem_run.sh
GPU="/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared"
PY="env -u PYTHONPATH uv run python"
S=scripts/synth_saturation
R=900
SIGMAS=$(python3 -c "print(','.join(f'{0.05 * i:.2f}' for i in range(21)))")
OUTW=/home/leonard/git/ellipse-recog/data/work/demos/synth_saturation
[ "$SYNTH_WORLD" = plane ] || OUTW=$OUTW/$SYNTH_WORLD
PRE=""
[ "$SYNTH_WORLD" = plane ] || PRE="${SYNTH_WORLD}_"
MAPD=$OUTW/maps/synth_${PRE}s900
ENG=$OUTW/demos/boreas/engine
TDIR=/media/leonard/T9/ellipse-recog/work/synth_saturation/tables
TFORM=x8                          # one table form for the timing of all quotas of this map
TD=$TDIR
if [ "$SYNTH_WORLD" = plane ]; then TFORM=f32; TD=""; fi           # plane tables are small: internal disk

py()  { $MEM 10 $PY "$@"; }
gpu() { $GPU $MEM 10 $PY "$@"; }
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
disk_ok() {
  local f
  f=$(free_gb "$1")
  if [ $((f - $2)) -lt "$3" ]; then
    echo "STOP $(date '+%F %T'): $1 has $f GB free, the step needs up to $2 GB, the floor is $3 GB"
    exit 4
  fi
  echo "disk $1: $f GB free, step needs up to $2 GB"
}
table_need() {                    # GB that a table needs at least while it is built (design entries x 44 bytes)
  python3 -c "
import json
b = json.load(open('$MAPD/build.json'))
e = b['table_entries']               # lower bound for both quotas; gbuild qtable checks the exact need after pass 3
print(int(e * 44 / 1e9) + 1)"
}
drop_table() {                    # the table of quota $1 (and its link)
  local f
  f=$ENG/synth_${PRE}s900-map-cfce6e24.layout-subq$1e-r0.8.npz
  [ -n "$TD" ] && rm -f "$TD/$(basename "$f")"
  rm -f "$f"
}

echo "=== R 900 ($SYNTH_WORLD) $(date '+%F %T')"
if [ ! -f "$MAPD/map/landmarks.npz" ]; then          # map files again from the seeds (deterministic)
  [ -f "$MAPD/build.json" ] && mv "$MAPD/build.json" "$MAPD/build_first.json"
  rm -f "$MAPD/select.npz"
  disk_ok / 6 40
  [ -n "$TD" ] && disk_ok /media/leonard/T9 "$(python3 -c "
import json; b = json.load(open('$MAPD/build_first.json')); print(int(b['table_entries'] * 44 / 1e9) + 1)")" 20
  SYNTH_TABLE_DIR=$TD gpu $S/gbuild.py build --R $R --stage select
  SYNTH_TABLE_DIR=$TD gpu $S/gbuild.py build --R $R
  python3 -c "
import json
a, b = json.load(open('$MAPD/build_first.json')), json.load(open('$MAPD/build.json'))
k = ('landmarks', 'map_triples', 'selected', 'select_cap', 'table_entries', 'subcells', 'subcells_at_quota', 'table_cells')
d = [x for x in k if a[x] != b[x]]
print('rebuild equal to the first build:', not d, d)
assert not d"
fi
for q in 256 512 128; do
  if [ $q -ne 256 ]; then
    if [ -n "$TD" ]; then disk_ok /media/leonard/T9 "$(table_need $q)" 20; else disk_ok / 1 40; fi
    SYNTH_QUOTA=$q SYNTH_TABLE_DIR=$TD gpu $S/gbuild.py qtable --R $R
  fi
  read -r lock form host gmem < <(SYNTH_QUOTA=$q py $S/run.py plan --R $R)
  echo "quota $q: lock $lock, form $form, host $host GB, GPU $gmem GB"
  if [ "$lock" = none ]; then
    echo "quota $q at R 900: the table does not fit the GPU in either form: not run"
    drop_table $q
    continue
  fi
  RD=$OUTW/runs/main/s900
  [ $q -ne 256 ] && RD=$OUTW/q$q/runs/main/s900
  for _ in 1 2 3; do
    if [ -f "$RD/control.jsonl" ] && [ "$(ls "$RD" | grep -c '^s[0-9]*\.jsonl$')" -eq 21 ]; then break; fi
    SYNTH_QUOTA=$q $S/big.sh "$host" "$gmem" $PY $S/run.py map --R $R --sigmas "$SIGMAS" --control --tag main \
      --form "$form" --stop-min 9
  done
  [ -f "$OUTW/timing/R900_q$q.json" ] || $S/big.sh "$host" "$gmem" $PY $S/timing.py run --R $R --quotas $q --form $TFORM
  if [ "$SYNTH_WORLD" != plane ] || [ $q -ne 256 ]; then drop_table $q; fi
done
rm -f "$MAPD/map/landmarks.npz" "$ENG/synth_${PRE}s900-map-cfce6e24.npz"
echo "=== R 900 ($SYNTH_WORLD) done, map files removed $(date '+%F %T')"
