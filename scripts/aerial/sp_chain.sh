#!/usr/bin/env bash
# Runs of the agent "speed" (docs/sat_scaling.md section 9; TUNE PART ONLY). One step per call:
#   bash scripts/aerial/sp_chain.sh time            # before / after timing, 100 pieces in 4 jobs of 25 (sp_time.py)
#   bash scripts/aerial/sp_chain.sh ident           # merged lists of the after-mode groups against the stored lists
#   bash scripts/aerial/sp_chain.sh run <B> <0|3>   # full run of the method, B bins per piece, single images (0) or
#                                                   # strips of 7 (3), with the three exact speed options (pc_run.py)
#   bash scripts/aerial/sp_chain.sh post <B> <0|3>  # lists of 1,000 (tail order), second check of the best 300, the
#                                                   # re-scored lists, the decision without images (thresholds A, B)
# Every GPU job holds the exclusive lock (times are reported) and a memory limit of 10 GB.
set -euo pipefail
cd "$(dirname "$0")/../.."
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/speed/logs
R=$WORK_ROOT/demos/aerial/results
mkdir -p "$L"
PY="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
PYC="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 10 uv run python"
# pieces ordered by their distance from the corner of pieces 44, 45, 54, 55 (the order of sc_chain.sh)
ORDER=(44,45,54,55,34,35,43,46,53,56,64,65,33,36,63,66,24,25,42,47,52,57,74,75,23
       26,32,37,62,67,73,76,22,27,72,77,14,15,41,48,51,58,84,85,13,16,31,38,61,68
       83,86,12,17,21,28,71,78,82,87,11,18,81,88,4,5,40,49,50,59,94,95,3,6,30
       39,60,69,93,96,2,7,20,29,70,79,92,97,1,8,10,19,80,89,91,98,0,9,90,99)
stamp() { echo "$(date '+%F %T') $* load $(cut -d' ' -f1-3 /proc/loadavg)"; }
case "$1" in
  time)                                           # TAG=sp-time2 (default); the first pass sp-time was at bcda5c8
    TAG=${TAG:-sp-time2}
    for k in 0 1 2 3; do
      stamp "time job $k waits for the lock" >> "$L/$TAG.log"
      $LOCK exclusive bash -c "echo \"\$(date '+%F %T') time job $k starts, load \$(cut -d' ' -f1-3 /proc/loadavg)\"; \
        $PY scripts/aerial/sp_time.py --tag $TAG --pieces ${ORDER[$k]} --timing-only" >> "$L/$TAG.log" 2>&1
    done ;;
  timebins)                                       # after mode at 128, 256, 512 bins, one after the other per query
    TAG=${TAG:-sp-time-bins}
    for k in 0 1 2 3; do
      stamp "timebins job $k waits for the lock" >> "$L/$TAG.log"
      $LOCK exclusive bash -c "echo \"\$(date '+%F %T') timebins job $k starts, load \$(cut -d' ' -f1-3 /proc/loadavg)\"; \
        $PY scripts/aerial/sp_time.py --tag $TAG --pieces ${ORDER[$k]} --bins 128 256 512" >> "$L/$TAG.log" 2>&1
    done ;;
  ident)
    TAG=${TAG:-sp-time2}
    $PYC scripts/aerial/pc_order.py --tags $TAG --B 512 --strip 0 --write $TAG:ordnfa:$TAG > "$L/ident-$TAG.log" 2>&1
    $PYC scripts/aerial/sp_tables.py ident --tag $TAG | tee -a "$L/ident-$TAG.log" ;;
  run)
    B=$2; ST=$3
    if [ "$ST" = 0 ]; then CFG=configs/aerial/standard/single.toml; else CFG=configs/aerial/standard/strips.toml; fi
    TAG=sp_b${B}_s${ST}
    stamp "run $TAG waits for the lock" >> "$L/$TAG.log"
    $LOCK exclusive bash -c "echo \"\$(date '+%F %T') run $TAG starts, load \$(cut -d' ' -f1-3 /proc/loadavg)\"; \
      $PY scripts/aerial/pc_run.py --tag $TAG --half 24800 --size 5000 --overlap 200 --B $B --order stable \
      --strips $ST --config $CFG --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 \
      --count-variant d_harris05_d12k_ow4_z19 --piece-dirs --gpu-gb 10 --no-terms --shared-query; \
      echo \"\$(date '+%F %T') run $TAG ends, load \$(cut -d' ' -f1-3 /proc/loadavg)\"" >> "$L/$TAG.log" 2>&1 ;;
  post)
    B=$2; ST=$3
    TAG=sp_b${B}_s${ST}
    if [ "$ST" = 0 ]; then S=s0; else S=s3; fi
    LST=pc-hyp1000-$TAG-g$B-s$ST
    {
      stamp "post $TAG"
      $PYC scripts/aerial/pc_order.py --tags "$TAG" --B "$B" --strip "$ST" --write "$TAG:ordnfa:$TAG"
      for c in "" "-nim"; do
        $PYC scripts/aerial/g2_check.py --list "$LST$c-ordnfa" --strip "$ST" --N 300 --name "$TAG-$S$c-rts" \
          --workers 5 2>&1 | grep -v '^query '
      done
      $PYC scripts/aerial/g2_eval.py --name "$TAG-$S-rts" --scores lsd --N 300 --rules tail --write-list lsd
      $PYC scripts/aerial/sp_tables.py decide --tag "$TAG" --B "$B" --strip "$ST"
      stamp "post $TAG done"
    } >> "$L/post_$TAG.log" 2>&1 ;;
  p2)                                             # all runs of the bins study, then their evaluation (CPU after
    for x in "128 0" "256 0" "512 0" "128 3" "256 3" "512 3"; do   # the GPU runs, so that no own job loads the
      set -- $x                                                     # processor)
      bash scripts/aerial/sp_chain.sh run "$1" "$2"
    done
    for x in "128 0" "256 0" "512 0" "128 3" "256 3" "512 3"; do
      set -- $x
      $PYC scripts/aerial/sp_tables.py prefix --tag "sp_b$1_s$2" --B "$1" --strip "$2" | tee -a "$L/sp-prefix.log"
    done
    for x in "128 0" "256 0" "128 3" "256 3"; do
      set -- $x
      bash scripts/aerial/sp_chain.sh post "$1" "$2"
    done
    for x in "512 0" "512 3"; do                  # the 512-bin runs: their lists against the stored lists
      set -- $x
      $PYC scripts/aerial/pc_order.py --tags "sp_b$1_s$2" --B 512 --strip "$2" --write "sp_b$1_s$2:ordnfa:sp_b$1_s$2" \
        > "$L/post_sp_b$1_s$2.log" 2>&1
      $PYC scripts/aerial/sp_tables.py listcmp --tag "sp_b$1_s$2" --B 512 --strip "$2" | tee -a "$L/sp-prefix.log"
    done ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
