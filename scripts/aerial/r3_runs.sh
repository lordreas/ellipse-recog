#!/usr/bin/env bash
# Held-out runs of variant 3 (docs/scale_plan.md 10.21; brief report3, docs/sat_report3.md). REPORT PART (203 queries),
# 2,460 km2 (100 pieces of 5 km, 200 m overlap), 512 bins per piece, ONE RUN PER DECLARED VARIANT: nothing on these
# runs is chosen (no threshold, no list length, no order, no setting). Every step repeats the command of its tune run:
#   list A (pairs, 2 directions in the key): tk_run.py --form k2-rel01-key       (tune: tk_batch.sh 2460, tk_strips_b.sh)
#   list B (triples, 12 query neighbours):   pc_run.py, single images configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml
#                                            (tune: ky_runs.sh m3_2460), strips configs/aerial/tk/c64_q8k_t12_f10n10_kbL.toml
#                                            (tune: tk_strips_c.sh)
#   evaluation tk_eval.sh (CSVs at 8 and 512 bins, lists of 1,000 in count and tail order, control by omission -nim),
#   rank merge A + B (tk_merge_lists.py --mode rank, A first), image check tk_ic2.sh (frozen protocol, NMAX 300,
#   N = 100 / 300, RoMa stage) of A, B and the merged list, each with its control.
# The only additions to the tune commands: --part report, and --pieces for NPROC processes on disjoint pieces (then one
# pass over all pieces for the pieces of a stopped process, as the tune scripts do).
#   bash scripts/aerial/r3_runs.sh check      # sameness on 3 TUNE queries and 3 pieces against the stored tune runs
#   bash scripts/aerial/r3_runs.sh runA 0     # list A, single images (report part); runA 3: strips of 7
#   bash scripts/aerial/r3_runs.sh runB 0     # list B, single images (report part); runB 3: strips of 7
#   bash scripts/aerial/r3_runs.sh lists 0    # evaluation, rank merge, image checks (after runA and runB); lists 3
#   bash scripts/aerial/r3_runs.sh listB 0    # the same for list B alone; listA 0: list A, the merge, its checks
# The NaN fix of the pair key (docs/sat_report3.md section 3), TUNE part only:
#   bash scripts/aerial/r3_runs.sh fixcheck   # pieces without NaN: same arrays as the stored tune runs
#   bash scripts/aerial/r3_runs.sh fixtune 0  # list A again on the 33 pieces with NaN directions, join, lists, checks
#   bash scripts/aerial/r3_runs.sh fix625     # the same for piece 15 of the 625 km2 pair run
# Environment: NPROC (processes per list, default 2), GPU_GB (allocator cap per engine process, default 3.5 as on tune).
# Logs: data/work/demos/aerial/r3_logs/; a repeated command (GPU out of memory) is listed in r3_logs/repeats.log.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BOREAS_ROOT=${BOREAS_ROOT:-/home/leonard/git/ellipse-recog/data/boreas}
export WORK_ROOT=${WORK_ROOT:-/home/leonard/git/ellipse-recog/data/work}
LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
L=$WORK_ROOT/demos/aerial/r3_logs
mkdir -p "$L"
P=pc-hyp1000-
NPROC=${NPROC:-2}
GPU_GB=${GPU_GB:-3.5}
PY="env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 nice -n 10 uv run python"
DOPT="--map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19 --count-variant d_harris05_d12k_ow4_z19"
CFG_B0=configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml
CFG_B3=configs/aerial/tk/c64_q8k_t12_f10n10_kbL.toml
A_ARGS="--form k2-rel01-key --half 24800 --overlap 200"
B_ARGS="--half 24800 --size 5000 --overlap 200 --B 512 --order stable --piece-dirs $DOPT"

job() {   # <script> <tag> <args...>: one engine process; after a GPU out-of-memory stop the SAME command again (<= 10)
  local script=$1 tag=$2; shift 2
  local tl="$L/$tag.try$BASHPID.log"
  for try in $(seq 1 10); do
    echo "$(date '+%F %T') start $script --tag $tag $* (try $try)" >> "$L/$tag.log"
    if $LOCK shared scripts/tools/mem_run.sh 10 $PY scripts/aerial/$script --tag "$tag" --gpu-gb "$GPU_GB" "$@" \
        > "$tl" 2>&1; then
      cat "$tl" >> "$L/$tag.log"; rm -f "$tl"; echo "$(date '+%F %T') done $tag" >> "$L/$tag.log"; return 0
    fi
    cat "$tl" >> "$L/$tag.log"
    echo "$(date '+%F %T') FAILED $tag try $try: $script $*" >> "$L/repeats.log"
    grep -qi "out of memory\|OutOfMemory\|ALLOC_FAILED" "$tl" || { rm -f "$tl"; return 1; }
    sleep 60
  done
  rm -f "$tl"
  return 1
}

par() {   # <script> <tag> <args...>: NPROC processes on disjoint pieces (i, i + NPROC, ...), then one pass over all
  local script=$1 tag=$2; shift 2
  local pids=()
  for i in $(seq 0 $((NPROC - 1))); do
    job "$script" "$tag" "$@" --pieces "$(seq -s, "$i" "$NPROC" 99)" &
    pids+=($!)
    sleep 20
  done
  wait "${pids[@]}"
  job "$script" "$tag" "$@"                         # pieces of a stopped process; the query table once more
}

ic() {    # <id> <list> <control list> <run json> <control run json>: the frozen image check (tk_ic2.sh)
  bash scripts/aerial/tk_ic2.sh "$@" > "$L/ic_$1.log" 2>&1 || echo "$(date '+%F %T') FAILED image check $1" >> "$L/repeats.log"
  echo "$(date '+%F %T') image check done $1" >> "$L/batch.log"
}

lists() { # <strip 0|3> <tag A> <run A> <tag B> <run B> <merged run>: evaluation of both runs, rank merge, image checks
  local st=$1 TA=$2 RA=$3 TB=$4 RB=$5 RM=$6
  STRIP=$st bash scripts/aerial/tk_eval.sh "$TA" "$RA" > "$L/eval_$TA.log" 2>&1 &
  STRIP=$st bash scripts/aerial/tk_eval.sh "$TB" "$RB" > "$L/eval_$TB.log" 2>&1 &
  wait
  echo "$(date '+%F %T') evaluated $RA $RB" >> "$L/batch.log"
  for s in "" "-nim"; do
    $M scripts/aerial/tk_merge_lists.py ${P}$RA-g512-s$st$s-ordnfa.npz ${P}$RB-g512-s$st$s-ordnfa.npz \
      ${P}$RM-g512-s$st$s-ordnfa.npz --mode rank >> "$L/merge_s$st.log" 2>&1
  done
  echo "$(date '+%F %T') merged $RM" >> "$L/batch.log"
  ic "$RA-g512-s$st-ordnfa" ${P}$RA-g512-s$st-ordnfa.npz ${P}$RA-g512-s$st-nim-ordnfa.npz $RA-g512-s$st.json \
    $RA-g512-s$st-nim.json &
  sleep 30
  ic "$RB-g512-s$st-ordnfa" ${P}$RB-g512-s$st-ordnfa.npz ${P}$RB-g512-s$st-nim-ordnfa.npz $RB-g512-s$st.json \
    $RB-g512-s$st-nim.json &
  wait
  # the merged list: the queries (truth, geometry file) of run A, as on tune
  ic "$RM-g512-s$st-ordnfa" ${P}$RM-g512-s$st-ordnfa.npz ${P}$RM-g512-s$st-nim-ordnfa.npz $RA-g512-s$st.json \
    $RA-g512-s$st-nim.json
}

main() {  # the whole step is parsed before it runs: an edit of this file cannot reach a running driver
case "${1:-}" in
  check)    # 3 tune queries (--limit 3: frames 616, 641, 666), pieces 44, 45 (flight) and 0, against the stored tune runs
    C="--part tune --limit 3 --pieces 44,45,0"
    job tk_run.py r3chk_k2_s0 $A_ARGS $C
    job pc_run.py r3chk_t12_s0 $B_ARGS --strips 0 --config $CFG_B0 $C
    job tk_run.py r3chk_k2_s3 $A_ARGS --strips 3 $C
    job pc_run.py r3chk_t12_s3 $B_ARGS --strips 3 --config $CFG_B3 $C
    for x in "r3chk_k2_s0 tk_h24800_p5o200_k2-rel01-key-all 0" "r3chk_t12_s0 ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512 0" \
             "r3chk_k2_s3 tk_h24800_p5o200_k2-rel01-key-s3 3" "r3chk_t12_s3 tk_h24800_p5o200_s3q8k_t12_kbL_b512 3"; do
      set -- $x
      $M scripts/aerial/r3_check.py "$1" "$2" --strip "$3"
    done 2>&1 | tee "$L/check.log" ;;
  fixcheck)  # the NaN fix of the pair key (2026-11-25): TUNE, all 204 queries, pieces without NaN directions (44, 45,
             # 10, 66), single images and strips, against the stored tune runs (same arrays expected)
    C="--part tune --pieces 44,45,10,66"
    job tk_run.py r3chk_fix_k2_s0 $A_ARGS $C &
    sleep 20
    job tk_run.py r3chk_fix_k2_s3 $A_ARGS --strips 3 $C &
    wait
    { $M scripts/aerial/r3_check.py r3chk_fix_k2_s0 tk_h24800_p5o200_k2-rel01-key-all --strip 0
      $M scripts/aerial/r3_check.py r3chk_fix_k2_s3 tk_h24800_p5o200_k2-rel01-key-s3 --strip 3; } 2>&1 \
      | tee "$L/fixcheck.log" ;;
  fixtune)   # <0|3>: TUNE rerun of list A on the 33 pieces with NaN map directions (all 204 queries), joined with the
             # stored 67 other pieces; evaluation, rank merge with the stored list B, image checks (as on tune)
    S=${2:?strip 0 or 3}
    NANP=0,1,2,3,4,5,6,7,8,9,11,12,13,14,15,16,17,22,23,25,27,60,62,67,71,78,79,80,81,88,89,90,99
    if [ "$S" = 0 ]; then
      OLD=tk_h24800_p5o200_k2-rel01-key-all; NEW=tk_h24800_p5o200_k2-rel01-key-all-fix
      RA=tk-tune-B24.8km-P5o200-k2-rel01-key-all-fix; LB=tk-ky2460-t12q4k-g512-s0
      RM=tk-tune-B24.8km-P5o200-mergedrrk2t12-fix; IA=tk2460-k2fix-g512-s0-ordnfa; IM=tk2460-mrrk2t12fix-g512-s0-ordnfa
    else
      OLD=tk_h24800_p5o200_k2-rel01-key-s3; NEW=tk_h24800_p5o200_k2-rel01-key-s3-fix
      RA=tk-tune-B24.8km-P5o200-k2-rel01-key-s7-fix; LB=tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL-g512-s3
      RM=tk-tune-B24.8km-P5o200-s7-mergedrrk2t12-fix; IA=tk2460s-k2fix-g512-s3-ordnfa; IM=tk2460s-mrrk2t12fix-g512-s3-ordnfa
    fi
    N1=$(echo $NANP | cut -d, -f1-17); N2=$(echo $NANP | cut -d, -f18-)
    job tk_run.py ${NEW}33 --part tune $A_ARGS --strips $S --pieces $N1 &
    sleep 20
    job tk_run.py ${NEW}33 --part tune $A_ARGS --strips $S --pieces $N2 &
    wait
    job tk_run.py ${NEW}33 --part tune $A_ARGS --strips $S --pieces $NANP     # pieces of a stopped process
    $M scripts/aerial/r3_join.py $OLD ${NEW}33 $NEW --strip $S >> "$L/fixtune_s$S.log" 2>&1 || exit 1
    STRIP=$S bash scripts/aerial/tk_eval.sh $NEW $RA > "$L/eval_$NEW.log" 2>&1
    for s in "" "-nim"; do
      $M scripts/aerial/tk_merge_lists.py ${P}$RA-g512-s$S$s-ordnfa.npz ${P}$LB$s-ordnfa.npz ${P}$RM-g512-s$S$s-ordnfa.npz \
        --mode rank >> "$L/fixtune_s$S.log" 2>&1
    done
    echo "$(date '+%F %T') fixtune s$S: joined, evaluated, merged" >> "$L/batch.log"
    ic $IA ${P}$RA-g512-s$S-ordnfa.npz ${P}$RA-g512-s$S-nim-ordnfa.npz $RA-g512-s$S.json $RA-g512-s$S-nim.json &
    sleep 30
    ic $IM ${P}$RM-g512-s$S-ordnfa.npz ${P}$RM-g512-s$S-nim-ordnfa.npz $RA-g512-s$S.json $RA-g512-s$S-nim.json &
    wait ;;
  fix625)    # TUNE, 625 km2, single images: piece 15 (NaN map directions) of the pair run again, joined, evaluated,
             # rank merge with the stored list B (tk-ky625-t12q4k), image checks of list A and of the merged list
    O=tk_h12500_p5_k2-rel01-key; N=tk_h12500_p5_k2-rel01-key-fix; RA=tk-tune-B12.5km-P5-k2-rel01-key-fix
    RM=tk-tune-B12.5km-P5-mergedrrk2t12-fix
    job tk_run.py ${N}15 --part tune --form k2-rel01-key --half 12500 --pieces 15
    $M scripts/aerial/r3_join.py $O ${N}15 $N --strip 0 >> "$L/fix625.log" 2>&1 || exit 1
    bash scripts/aerial/tk_eval.sh $N $RA > "$L/eval_$N.log" 2>&1
    for s in "" "-nim"; do
      $M scripts/aerial/tk_merge_lists.py ${P}$RA-g512-s0$s-ordnfa.npz ${P}tk-ky625-t12q4k-g512-s0$s-ordnfa.npz \
        ${P}$RM-g512-s0$s-ordnfa.npz --mode rank >> "$L/fix625.log" 2>&1
    done
    ic tk625-k2fix-g512-s0-ordnfa ${P}$RA-g512-s0-ordnfa.npz ${P}$RA-g512-s0-nim-ordnfa.npz $RA-g512-s0.json $RA-g512-s0-nim.json
    ic tk625-mrrk2t12fix-g512-s0-ordnfa ${P}$RM-g512-s0-ordnfa.npz ${P}$RM-g512-s0-nim-ordnfa.npz $RA-g512-s0.json \
      $RA-g512-s0-nim.json ;;
  runA|runB|lists)   # <0|3>: the engine run of list A or B, or the evaluation, merge and image checks of both
    S=${2:?strip 0 or 3}
    R=r3-report-B24.8km-P5o200
    if [ "$S" = 0 ]; then
      TA=r3_h24800_p5o200_k2-s0; TB=r3_h24800_p5o200_t12q4k-s0; SFX=s0; CB=$CFG_B0
    else
      TA=r3_h24800_p5o200_k2-s7; TB=r3_h24800_p5o200_t12q8k-s7; SFX=s7; CB=$CFG_B3
    fi
    case "$1" in
      runA) par tk_run.py $TA --part report $A_ARGS --strips $S
            echo "$(date '+%F %T') engine run done $TA" >> "$L/batch.log" ;;
      runB) par pc_run.py $TB --part report $B_ARGS --strips $S --config $CB
            echo "$(date '+%F %T') engine run done $TB" >> "$L/batch.log" ;;
      lists) lists $S $TA $R-k2-$SFX $TB $R-t12-$SFX $R-mrr-$SFX ;;
    esac ;;
  listB|listA)   # <0|3>: the same steps as 'lists', one list at a time (list A waited for the NaN fix): evaluation
                 # and image check of B; evaluation of A, rank merge A + B, image checks of A and of the merged list
    S=${2:?strip 0 or 3}
    R=r3-report-B24.8km-P5o200
    if [ "$S" = 0 ]; then TA=r3_h24800_p5o200_k2-s0; TB=r3_h24800_p5o200_t12q4k-s0; SFX=s0
    else TA=r3_h24800_p5o200_k2-s7; TB=r3_h24800_p5o200_t12q8k-s7; SFX=s7; fi
    RA=$R-k2-$SFX; RB=$R-t12-$SFX; RM=$R-mrr-$SFX
    if [ "$1" = listB ]; then
      STRIP=$S bash scripts/aerial/tk_eval.sh "$TB" "$RB" > "$L/eval_$TB.log" 2>&1
      echo "$(date '+%F %T') evaluated $RB" >> "$L/batch.log"
      ic "$RB-g512-s$S-ordnfa" ${P}$RB-g512-s$S-ordnfa.npz ${P}$RB-g512-s$S-nim-ordnfa.npz $RB-g512-s$S.json \
        $RB-g512-s$S-nim.json
    else
      STRIP=$S bash scripts/aerial/tk_eval.sh "$TA" "$RA" > "$L/eval_$TA.log" 2>&1
      echo "$(date '+%F %T') evaluated $RA" >> "$L/batch.log"
      for s in "" "-nim"; do
        $M scripts/aerial/tk_merge_lists.py ${P}$RA-g512-s$S$s-ordnfa.npz ${P}$RB-g512-s$S$s-ordnfa.npz \
          ${P}$RM-g512-s$S$s-ordnfa.npz --mode rank >> "$L/merge_s$S.log" 2>&1
      done
      echo "$(date '+%F %T') merged $RM" >> "$L/batch.log"
      ic "$RA-g512-s$S-ordnfa" ${P}$RA-g512-s$S-ordnfa.npz ${P}$RA-g512-s$S-nim-ordnfa.npz $RA-g512-s$S.json \
        $RA-g512-s$S-nim.json &
      sleep 30
      ic "$RM-g512-s$S-ordnfa" ${P}$RM-g512-s$S-ordnfa.npz ${P}$RM-g512-s$S-nim-ordnfa.npz $RA-g512-s$S.json \
        $RA-g512-s$S-nim.json &
      wait
    fi ;;
  *) echo "step: check | fixcheck | fixtune <0|3> | fix625 | runA|runB|lists|listA|listB <0|3>"; exit 2 ;;
esac
}
main "$@"; exit $?
