#!/usr/bin/env bash
# The one run of the HeLiPR held-out test (docs/proof/heldout_protocol.md, version 1, section 8; loader, fixes and the
# sample dry run: docs/proof/heldout_loader.md sections 9-10; red-team review: docs/proof/heldout_redteam.md).
# Start it once, by hand (the first start refuses and prints the SHA-256 to set):
#   HELDOUT_ROTATION_RULE=on|off HELDOUT_DIFF_OK=<sha256> scripts/proof/heldout_chain.sh
# HELDOUT_ROTATION_RULE (required; the author decides): off = protocol version 1 unchanged (stored truth rotation);
#   on = the truth-rotation rule of the red-team review section 5 (T2-T6), run by `heldout_orient.py decide` inside
#   this chain after the record step; a stop of the rule runs the stored truth (T6).
# Dry run on the sample (no Town file; nothing scored): HELDOUT_SMOKE=1 HELIPR_ROOT=<scratch root whose Town01 / Town02
#   are made from sample_Roundabout01> (docs/proof/heldout_loader.md section 10).
#
# Order (protocol 8): record -> unpack -> loader checks + loader gate -> truth-rotation rule (on) -> mode tree ->
# truth session check (merge refuses gaps and errors) -> out-of-map counts -> map and map-only steps -> expected-row
# plan -> ours (single scan, accumulated; own, control, other-place control) -> baselines -> row gate -> tables.
# Every step skips work whose output exists, so a restart after a crash continues (protocol 8: crashes and memory
# limits may be repaired; log each repeat in the protocol, section 10). A failed step before the methods stops the
# chain at once; a failed method step is listed and the chain stops before the tables. The tables run only when
# every planned row file of every method is complete and free of error rows (heldout_eval.py gate). Logs show
# progress only (protocol 8: nobody reads labels, errors or counts of Town queries before the tables).
#
# Refuses to start when:
#   - HELDOUT_ROTATION_RULE is not on or off;
#   - a Town archive (LiDAR/Ouster.tar.gz or .tar.xz) or a Town truth file (LiDAR_GT/Ouster_gt.txt) is missing;
#   - a download (gdown) still runs (not checked in the dry run);
#   - a Town frames.npz exists before the record step (red-team finding 26);
#   - the frozen paths (scripts/proof/heldout_frozen_paths.txt) have uncommitted or untracked changes;
#   - a file of docs/proof/heldout_frozen.sha256 (thresholds, bounds, weights, control-map files; not in git) changed;
#   - HELDOUT_DIFF_OK is not the SHA-256 of `git diff <protocol commit> HEAD -- <frozen paths>` (a human reads the
#     diff: the chain prints the stat and every removed line);
#   - the free disk space is below DISK_MIN_GB (repository disk) or T9_MIN_GB (T9);
#   - an output root holds another truth mode than the one of this start.
#
# Output roots ("trees"; red-team finding 2: two truth modes never share an output). Every method reads its paths
# from MAIN_CHECKOUT, so each tree is a MAIN_CHECKOUT folder on the repository disk ($TREES/<tree>): links to the
# environments, models and every stored MulRan cache (the control map DCC01, the DCC02 queries), and its own folders
# for everything of HeLiPR. Trees: pre (record, loader checks, rule), rot_stored, rot_rule. Large outputs on the T9:
#   $T9W/<tree>/work      <- helipr_xs (maps, engine cache, descriptors, odometry of the queries, rows, logs, session
#                            check, truth-mode record, expected rows)
#   $T9W/<tree>/segmap    <- SegMap merged segment files and target maps of HeLiPR
#   $T9W/<tree>/same, mc  <- SAME_ROOT, MC_CACHE (the MulRan DCC01 entries copied in once)
#   $T9W/shared/...       <- pose-free caches shared by the trees: helipr_kf (STD / BTC key-frame clouds and their
#                            odometry; red-team finding 21), landmark files (he), ImLPR descriptors, truth scan cache,
#                            frames.npz (stored truth), orientation odometry, the run record and the rule's files.
set -uo pipefail
R=/home/leonard/git/ellipse-recog
cd "$R" || exit 1
PROTO=35916a04
SEQS=(Town01 Town02)
refuse() { echo "REFUSED: $*" >&2; exit 2; }

# ---- 0. settings -------------------------------------------------------------------------------------------------------
RULE="${HELDOUT_ROTATION_RULE:-}"
[ "$RULE" = on ] || [ "$RULE" = off ] || refuse "set HELDOUT_ROTATION_RULE=on (truth-rotation rule, red-team section 5) or off (protocol version 1); the author decides"
SMOKE="${HELDOUT_SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  H="${HELIPR_ROOT:-}"
  [ -n "$H" ] && [ -d "$H" ] || refuse "dry run: HELIPR_ROOT must name the scratch root made from the sample"
  case "$(readlink -f "$H")" in /mnt/ugnas/*) refuse "dry run: HELIPR_ROOT must not be a NAS folder";; esac
  if find "$H" -maxdepth 5 -type l -print0 2>/dev/null | xargs -0 -r readlink -m | grep -qE '/helipr/Town0[0-9]'; then
    refuse "dry run: a path under $H resolves into a Town folder"
  fi
  NAME=heldout_sample_smoke
  T9W="${HELDOUT_T9:-/media/leonard/T9/ellipse-recog/helipr_sample_smoke}"
else
  H="${HELIPR_ROOT:-/mnt/ugnas/Datasets/helipr}"
  NAME=heldout
  T9W="${HELDOUT_T9:-/media/leonard/T9/ellipse-recog/helipr_xs}"
fi
export HELIPR_ROOT="$H"
TREES="$R/data/work/$NAME"                     # MAIN_CHECKOUT trees (links and small files)
SHARED="$T9W/shared"
REC="$SHARED/run_record.txt"
export HELDOUT_RECORD="$REC"                   # the orientation and loader scripts read a sequence only with it
export HELDOUT_ORIENT_DIR="$SHARED/orient"     # decide writes <seq>_mode.json here; the loader option reads it
export HELIPR_TRUTH_CACHE="$SHARED/truth_cache"
PY="$R/.venv/bin/python"
NPARTS="${TRUTH_PARTS:-8}"                     # truth session check: parallel processes (about 10 s per query each)
DISK_MIN_GB="${DISK_MIN_GB:-10}"               # repository disk: trees hold links, plans, statistics, piece files
T9_MIN_GB="${T9_MIN_GB:-80}"                   # T9: estimate in heldout_loader.md section 10 (one truth mode)
mapfile -t FROZEN < <(sed -e 's/#.*//' -e 's/[[:space:]]*$//' scripts/proof/heldout_frozen_paths.txt | grep -v '^$')
EB=(env -u PYTHONPATH OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3)
FAILS=()

# ---- 0a. preconditions ---------------------------------------------------------------------------------------------
for s in "${SEQS[@]}"; do
  [ -f "$H/$s/LiDAR/Ouster.tar.gz" ] || [ -f "$H/$s/LiDAR/Ouster.tar.xz" ] || refuse "no archive $H/$s/LiDAR/Ouster.tar.*"
  [ -f "$H/$s/LiDAR_GT/Ouster_gt.txt" ] || refuse "no truth file $H/$s/LiDAR_GT/Ouster_gt.txt"
done
if [ "$SMOKE" != 1 ] && ps -eo args | grep -q '[g]down'; then refuse "a download (gdown) still runs"; fi
if ! grep -q '^record_done' "$REC" 2>/dev/null; then       # red-team finding 26: no truth cache before the record
  for s in "${SEQS[@]}"; do
    for f in "$SHARED/helipr_frames/$s/frames.npz" "$R/data/work/demos/lidar_benchmarks/helipr/$s/frames.npz"; do
      [ -e "$f" ] && refuse "$f exists before the record step"
    done
  done
fi
git diff --quiet HEAD -- "${FROZEN[@]}" || refuse "uncommitted changes in the frozen paths"
[ -z "$(git ls-files --others --exclude-standard -- "${FROZEN[@]}")" ] || refuse "untracked files in the frozen paths"
sha256sum --quiet -c docs/proof/heldout_frozen.sha256 || refuse "a file of docs/proof/heldout_frozen.sha256 changed"
DIFF_SHA=$(git diff "$PROTO" HEAD -- "${FROZEN[@]}" | sha256sum | cut -d' ' -f1)
echo "== frozen paths: git diff $PROTO HEAD --stat"
git diff --stat "$PROTO" HEAD -- "${FROZEN[@]}"
echo "== removed or changed lines (each must be an extended lookup line of a data-set entry):"
git diff -U0 "$PROTO" HEAD -- "${FROZEN[@]}" | grep -E '^-[^-]' || echo "(none)"
echo "== SHA-256 of the diff: $DIFF_SHA"
[ "${HELDOUT_DIFF_OK:-}" = "$DIFF_SHA" ] || refuse "read the diff (git diff $PROTO HEAD -- <frozen paths>), then set HELDOUT_DIFF_OK=$DIFF_SHA"
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
[ "$(free_gb "$R/data")" -ge "$DISK_MIN_GB" ] || refuse "less than $DISK_MIN_GB GB free on $R/data"
[ "$(free_gb /media/leonard/T9)" -ge "$T9_MIN_GB" ] || refuse "less than $T9_MIN_GB GB free on the T9"
PYE="$R/data/work/demos/spires_baselines/env/me_gpu/bin/python"
PYI="$R/data/work/envs/imlpr/venv/bin/python"
PYS="$R/data/work/envs/segmap/venv/bin/python"
[ -x "$PYE" ] && [ -x "$PYI" ] && [ -x "$PYS" ] || refuse "baseline environments missing"

# ---- 0b. trees ---------------------------------------------------------------------------------------------------------
lnk() {     # $1 link on the repository disk -> $2 (made once; a link to another target is replaced: links only)
  local p="$1" t="$2"
  if [ -L "$p" ]; then [ "$(readlink "$p")" = "$t" ] || { rm "$p" && ln -s "$t" "$p"; } || refuse "cannot relink $p"
  elif [ -e "$p" ]; then refuse "$p exists as a real file or folder; it must be a link to $t"
  else mkdir -p "$(dirname "$p")" && ln -s "$t" "$p" || refuse "cannot link $p -> $t"; fi
}
mirror() {  # $1 real folder, $2 tree folder, $3 regex of names NOT linked (made by the tree itself)
  mkdir -p "$2" || refuse "cannot make $2"
  local e n
  for e in "$1"/* "$1"/.[!.]*; do
    [ -e "$e" ] || [ -L "$e" ] || continue
    n=$(basename "$e")
    [[ "$n" =~ $3 ]] && continue
    [ -e "$2/$n" ] || [ -L "$2/$n" ] || ln -s "$e" "$2/$n"
  done
}
make_tree() {   # $1 tree name; sets M and the cache roots of the tree, exports them
  local t="$1" W="$R/data/work" c d f
  M="$TREES/$t"
  local MW="$M/data/work" TW="$T9W/$t"
  mkdir -p "$TW" "$SHARED" || refuse "cannot make $TW"
  mirror "$R" "$M" '^(data|\.git)$'                          # scripts, src, configs, external, ...
  mirror "$R/data" "$M/data" '^work$'
  mirror "$W" "$MW" '^(demos|landmarks|heldout.*)$'
  for c in "$W"/landmarks/*/; do
    c=$(basename "$c")
    mirror "$W/landmarks/$c" "$MW/landmarks/$c" '^he$'
    mkdir -p "$SHARED/landmarks/$c/he"; lnk "$MW/landmarks/$c/he" "$SHARED/landmarks/$c/he"
  done
  mirror "$W/demos" "$MW/demos" '^(lidar_benchmarks|segmap|unilgl|imlpr|mapclosures)$'
  local LB="$MW/demos/lidar_benchmarks"
  mirror "$W/demos/lidar_benchmarks" "$LB" '^(helipr.*|map_null|logs)$'
  mkdir -p "$TW/work" "$SHARED/helipr_kf" "$SHARED/helipr_frames" "$SHARED/helipr_orient"
  lnk "$LB/helipr_xs" "$TW/work"
  lnk "$LB/helipr_kf" "$SHARED/helipr_kf"
  lnk "$LB/helipr" "$SHARED/helipr_frames"
  lnk "$LB/helipr_orient" "$SHARED/helipr_orient"
  mirror "$W/demos/lidar_benchmarks/map_null" "$LB/map_null" '^src_'
  for d in "$W"/demos/lidar_benchmarks/map_null/src_*/; do
    d=$(basename "$d"); mirror "$W/demos/lidar_benchmarks/map_null/$d" "$LB/map_null/$d" '^helipr$'
  done
  mirror "$W/demos/segmap" "$MW/demos/segmap" '^(seg|target|logs)$'
  for d in seg target; do
    mkdir -p "$MW/demos/segmap/$d"
    for f in "$W/demos/segmap/$d"/*; do
      [ -e "$f" ] || continue
      if [ -d "$f" ]; then mirror "$f" "$MW/demos/segmap/$d/$(basename "$f")" '^helipr_'
      else [[ "$(basename "$f")" =~ ^helipr_ ]] || lnk "$MW/demos/segmap/$d/$(basename "$f")" "$f"; fi
    done
  done
  mirror "$W/demos/unilgl" "$MW/demos/unilgl" '^(desc|logs)$'
  for d in "$W"/demos/unilgl/desc/*/; do
    d=$(basename "$d"); mirror "$W/demos/unilgl/desc/$d" "$MW/demos/unilgl/desc/$d" '^helipr_'
  done
  mirror "$W/demos/imlpr" "$MW/demos/imlpr" '^(desc|plan|logs)$'
  mirror "$W/demos/imlpr/desc" "$MW/demos/imlpr/desc" '^helipr$'
  mkdir -p "$SHARED/imlpr_desc"; lnk "$MW/demos/imlpr/desc/helipr" "$SHARED/imlpr_desc"
  mirror "$W/demos/imlpr/plan" "$MW/demos/imlpr/plan" '^helipr_'
  mirror "$W/demos/mapclosures" "$MW/demos/mapclosures" '^logs$'
  # SegMap: the merged segment files and target maps of HeLiPR on the T9 (piece folders *.parts stay in the tree:
  # the merge removes them with rmdir, which a link does not allow); the step of each form from run_segmap.step_of
  local form st f2
  for form in native same j10; do
    st=$(env -u PYTHONPATH MAIN_CHECKOUT="$M" "$PYS" -c "import sys, argparse; sys.path.insert(0, 'scripts/segmap'); import run_segmap as S; \
print(S.step_of(argparse.Namespace(step='', form='$form'), 'helipr'))" 2>/dev/null | tail -1)
    [[ "$st" =~ ^[0-9]+$ ]] || refuse "SegMap step of form $form not found"
    for f2 in seg/${form}_s$st/helipr_Town01_map seg/${form}_s$st/helipr_Town02_qxs seg/${form}_s$st/helipr_DCC02_qxs \
              target/${form}_s$st/helipr_Town01; do
      mkdir -p "$TW/segmap/$(dirname "$f2")"; lnk "$MW/demos/segmap/$f2.npz" "$TW/segmap/$f2.npz"
    done
  done
  # same-data descriptors and MapClosures features: own roots on the T9 with the stored MulRan DCC01 entries (the
  # control map; exFAT holds no links, so they are copied once; not needed by the tree pre)
  SAME_ROOT="$TW/same"; MC_CACHE="$TW/mc"
  for m in bevplace egonn sc; do
    [ "$t" = pre ] && break
    s0=/media/leonard/T9/ellipse-recog/baselines_same/desc/$m/mulran_DCC01
    [ -d "$SAME_ROOT/desc/$m/mulran_DCC01" ] || { mkdir -p "$SAME_ROOT/desc/$m" && cp -r "$s0" "$SAME_ROOT/desc/$m/"; } \
      || refuse "cannot copy $s0"
  done
  for form in native same; do
    [ "$t" = pre ] && break
    s0=/media/leonard/T9/ellipse-recog/mapclosures/feat/$form/mulran_DCC01_map.npz
    [ -f "$MC_CACHE/feat/$form/mulran_DCC01_map.npz" ] || { mkdir -p "$MC_CACHE/feat/$form" && cp "$s0" "$MC_CACHE/feat/$form/"; } \
      || refuse "cannot copy $s0"
  done
  export MAIN_CHECKOUT="$M" WORK_ROOT="$MW" SAME_ROOT MC_CACHE
  OUTD="$LB/helipr_xs"; LOGD="$OUTD/logs"; LOG="$LOGD/chain.log"
  mkdir -p "$LOGD" || refuse "cannot make $LOGD"
}
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
cpu() { "$R"/scripts/tools/mem_run.sh "${GB:-10}" "${EB[@]}" "$@"; }
gpu() { "$R"/scripts/tools/gpu_lock.sh shared "$R"/scripts/tools/mem_run.sh "${GB:-10}" "${EB[@]}" "$@"; }
step() {        # run, log exit code and wall time (logs/steps.tsv); a failure is listed in FAILS
  local name="$1"; shift
  local t0; t0=$(date +%s)
  "$@" >> "$LOGD/$name.log" 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  log "$name exit $rc (${dt} s)"; printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$name" "$rc" "$dt" >> "$LOGD/steps.tsv"
  [ "$rc" -eq 0 ] || FAILS+=("$name")
  return "$rc"
}
must() { step "$@" || { log "STOP: step $1 failed before any method answer; repair (protocol 8), then start again"; exit 3; }; }
subchain() {    # a baseline chain (it exits 0 with failed jobs): its new log lines must hold the end line and no failure
  local name="$1" dir="$2" phase="$3"; shift 3
  local tag; tag="$(printf '%s' "$*" | tr -c 'A-Za-z0-9=,._' '_' | cut -c1-60)"
  local cl="$M/data/work/demos/$dir/logs/chain_${phase}${tag:+_$tag}.log"
  local n0=0; [ -f "$cl" ] && n0=$(wc -l < "$cl")
  local b0=0; [ -f "$cl.out" ] && b0=$(stat -c %s "$cl.out")
  step "$name" "scripts/$dir/chain.sh" "$phase" "$@"
  local new; new=$(tail -n +"$((n0 + 1))" "$cl" 2>/dev/null)
  # their job lines log "exit 0" for every job ($(date) resets $? before it is read), so a crash shows only as a
  # traceback in the job output
  local tb=0; [ -f "$cl.out" ] && tb=$(tail -c +"$((b0 + 1))" "$cl.out" | grep -c '^Traceback' || true)
  if ! grep -q 'end phase' <<< "$new" || grep -qE 'exit [1-9]|plan failed' <<< "$new" || [ "$tb" -gt 0 ]; then
    log "$name: failed jobs in $cl ($tb tracebacks in $cl.out)"; FAILS+=("$name (jobs)")
  fi
}

# ---- 1. record: commits, SHA-256 of truth files and archives (protocol 8), in the shared folder --------------------
make_tree pre
export HELIPR_ORIENT=off
mkdir -p "$SHARED"
if ! grep -q '^record_done' "$REC" 2>/dev/null; then
  log "start; protocol commit $PROTO, run commit $(git rev-parse HEAD), rotation rule $RULE, dry run $SMOKE"
  {
    echo "start $(date '+%F %T')"
    echo "protocol_commit $(git rev-parse "$PROTO")"
    echo "run_commit $(git rev-parse HEAD)"
    echo "frozen_diff_sha256 $DIFF_SHA"
    echo "rotation_rule $RULE"
    echo "dry_run $SMOKE helipr_root $H"
    git log --format='commit %H %ad %s' --date=short "$PROTO"..HEAD
    for s in "${SEQS[@]}"; do
      for f in "$H/$s"/LiDAR/Ouster.tar.* "$H/$s/LiDAR_GT/Ouster_gt.txt" "$H/$s"/LiDAR_GT/global_Ouster_gt.txt; do
        [ -f "$f" ] && echo "sha256 $(sha256sum "$f")"
      done
    done
    sed -e 's/^/frozen_sha256 /' docs/proof/heldout_frozen.sha256
    echo "record_done $(date '+%F %T')"
  } >> "$REC"
else
  log "restart; run commit $(git rev-parse HEAD), rotation rule $RULE (record exists)"
  echo "restart $(date '+%F %T') run_commit $(git rev-parse HEAD) rotation_rule $RULE" >> "$REC"
fi

# ---- 2. unpack beside the archive (relative member names only) ------------------------------------------------------
for s in "${SEQS[@]}"; do
  d="$H/$s/LiDAR/unpacked"
  [ -f "$d/.unpacked_ok" ] && continue
  a=$(ls "$H/$s"/LiDAR/Ouster.tar.gz "$H/$s"/LiDAR/Ouster.tar.xz 2>/dev/null | head -1)
  tar -tf "$a" > "$LOGD/tar_list_$s.txt" || refuse "cannot list $a"
  grep -qE '^/|(^|/)\.\.(/|$)' "$LOGD/tar_list_$s.txt" && refuse "$a holds absolute paths or '..'"
  grep -vqE '^Ouster/([0-9]+\.bin)?$' "$LOGD/tar_list_$s.txt" && refuse "$a holds members other than Ouster/<stamp>.bin"
  mkdir -p "$d" && tar -xaf "$a" -C "$d" --no-same-owner --no-same-permissions || refuse "unpack of $a failed"
  touch "$d/.unpacked_ok"; log "unpacked $s: $(ls "$d/Ouster" | wc -l) files"
done

# ---- 3. loader checks and their pass rule (sensor data and stored truth only) ----------------------------------------
for s in "${SEQS[@]}"; do
  [ -f "$OUTD/loader_check/$s.json" ] || must "loader_$s" cpu "$PY" scripts/proof/heldout_loader.py check --seq "$s"
  must "loader_gate_$s" cpu "$PY" scripts/proof/heldout_loader.py gate --seq "$s"
done
if [ -f "$H/Town01/LiDAR_GT/global_Ouster_gt.txt" ] && [ -f "$H/Town02/LiDAR_GT/global_Ouster_gt.txt" ]; then
  [ -f "$OUTD/loader_check/global_local.json" ] || must loader_global cpu "$PY" scripts/proof/heldout_loader.py globalcheck --seqs Town01,Town02
else
  log "protocol 5.2 not run: no global_Ouster_gt.txt (not part of the download)"
fi
PRE_OUT="$OUTD"

# ---- 3b. truth-rotation rule (on): estimate, rate test, decide per sequence (scans and stored truth only) ------------
MODE=off
if [ "$RULE" = on ]; then
  allmode=1
  for s in "${SEQS[@]}"; do
    [ -f "$HELDOUT_ORIENT_DIR/$s.json" ] || must "orient_estimate_$s" cpu "$PY" scripts/proof/heldout_orient.py estimate --seq "$s" --threads 4
    [ -f "$HELDOUT_ORIENT_DIR/${s}_ratetest.json" ] || must "orient_ratetest_$s" cpu "$PY" scripts/proof/heldout_orient.py ratetest --seq "$s" --threads 4
    [ -f "$HELDOUT_ORIENT_DIR/${s}_mode.json" ] || must "orient_decide_$s" cpu "$PY" scripts/proof/heldout_orient.py decide --seq "$s" --threads 4
    o=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['outcome'])" "$HELDOUT_ORIENT_DIR/${s}_mode.json")
    log "rotation rule $s: $o"
    { echo "rule_outcome $s $o"; echo "sha256 $(sha256sum "$HELDOUT_ORIENT_DIR/${s}_mode.json")"; } >> "$REC"
    case "$o" in flip|correct) ;; *) allmode=0;; esac
  done
  if [ "$allmode" = 1 ]; then MODE=rule; else log "rotation rule: stop -> stored truth rotation (T6)"; fi
fi
export HELIPR_ORIENT="$MODE"
TREE=rot_stored; [ "$MODE" = rule ] && TREE=rot_rule

# ---- 3c. the tree of the truth mode; its record (red-team finding 2) ---------------------------------------------------
make_tree "$TREE"
TM=$("$PY" - "$RULE" "$MODE" "$TREE" "$HELDOUT_ORIENT_DIR" "${SEQS[@]}" <<'EOF'
import hashlib, json, sys
from pathlib import Path
rule, mode, tree, odir, *seqs = sys.argv[1:]
files = {s: Path(odir) / f'{s}_mode.json' for s in seqs}
print(json.dumps(dict(rotation_rule=rule, loader_option=mode, tree=tree,
                      outcomes={s: json.loads(f.read_text())['outcome'] for s, f in files.items() if f.exists()},
                      mode_files_sha256={s: hashlib.sha256(f.read_bytes()).hexdigest()
                                         for s, f in files.items() if mode == 'rule'}), sort_keys=True))
EOF
)
if [ -f "$OUTD/truth_mode.json" ]; then
  [ "$(cat "$OUTD/truth_mode.json")" = "$TM" ] || refuse "$OUTD/truth_mode.json holds another truth mode: $(cat "$OUTD/truth_mode.json")"
else
  echo "$TM" > "$OUTD/truth_mode.json"
fi
log "truth mode: $TM"
mkdir -p "$OUTD/loader_check"
cp -n "$PRE_OUT"/loader_check/*.json "$OUTD/loader_check/" 2>/dev/null
cp "$REC" "$OUTD/run_record.txt"

# ---- 4. truth session check (protocol 5.3; before any method; start: the poses of the mode) --------------------------
if [ ! -f "$OUTD/truth_fix/truth/Town02.parquet" ]; then
  [ -f "$OUTD/truth_fix/plan_Town02.json" ] || must truth_plan cpu "$PY" scripts/proof/heldout_truth.py plan
  t0=$(date +%s)
  seq 0 $((NPARTS - 1)) | xargs -P "$NPARTS" -I{} bash -c \
    'scripts/tools/mem_run.sh 6 env -u PYTHONPATH OMP_NUM_THREADS=2 '"$PY"' scripts/proof/heldout_truth.py run --part {} --nparts '"$NPARTS"' >> '"$LOGD"'/truth_run_{}.log 2>&1; rc=$?; echo "$(date "+%F %T") truth part {} exit $rc" >> '"$LOG"
  printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" truth_run - "$(( $(date +%s) - t0 ))" >> "$LOGD/steps.tsv"
  must truth_merge cpu "$PY" scripts/proof/heldout_truth.py merge
fi

# ---- 5. out-of-map queries, counted from the truth before any method (protocol 3) ----------------------------------
[ -f "$OUTD/out_of_map.json" ] || must out_of_map cpu "$PY" - <<'EOF'
import json, sys
sys.path.insert(0, 'scripts/lidar_benchmarks')
import numpy as np
from scipy.spatial import cKDTree
import data as Dm
D = Dm.dataset('helipr')
kf = Dm.keyframes(D.poses('Town01'), np.arange(D.n('Town01')), 2.0)
q = D.sampled('Town02')
d = cKDTree(D.poses('Town01')[kf, :3, 3]).query(D.poses('Town02')[q, :3, 3])[0]
out = dict(map_keyframes=int(len(kf)), queries=int(len(q)), control_queries=int(len(q[::10])),
           beyond_50m=int((d > 50).sum()), beyond_120m=int((d > 120).sum()), positives_5m=int((d <= 5).sum()))
(Dm.OUT / 'helipr_xs' / 'out_of_map.json').write_text(json.dumps(out, indent=1))
print('written')
EOF

# ---- 6. map of Town01 and map-only steps -----------------------------------------------------------------------------
MAP="$OUTD/maps/ours_u/ours_u_Town01/map"
[ -f "$MAP/.built" ] || must map_build gpu "$PY" - <<'EOF'
import sys
sys.path.insert(0, 'scripts/lidar_benchmarks')
import numpy as np
import data as Dm, lc as L, map_null as MN
D = Dm.dataset('helipr')
kf = Dm.keyframes(D.poses('Town01'), np.arange(D.n('Town01')), 2.0)
wd = MN.FIXED_MAPS[('helipr', 'ours_u_Town01')]
print('build', len(kf), 'keyframes', L.unified('ours_uf', 'helipr').build(D, 'Town01', kf, wd), 's', flush=True)
EOF
for mo in final final_accr; do
  must "accstep_helipr_$mo" gpu "$PY" scripts/lidar_benchmarks/map_null.py accstep --mode $mo --data helipr --key ours_u_Town01
done
for mo in f3 f3_accr; do
  must "fixed_helipr_$mo" gpu "$PY" scripts/final_f/ff.py fixed --data helipr --key ours_u_Town01 --mode $mo
done
# control map (MulRan DCC01): its map-only files are the stored ones (linked; SHA-256 in heldout_frozen.sha256)
for mo in final final_accr f3 f3_accr; do
  [ -f "$M/data/work/demos/lidar_benchmarks/map_null/src_$mo/mulran/ours_u_DCC01.npz" ] || \
    refuse "map-only file of the control map missing: src_$mo/mulran/ours_u_DCC01.npz"
done

# ---- 6b. the list of every expected row file, before any method answers (red-team finding 1, line R1) ---------------
must rows_plan cpu "$PY" scripts/proof/heldout_eval.py plan

# ---- 7. ours: single scan and accumulated (repair-A odometry); own, control, other-place control -------------------
cd scripts/lidar_benchmarks
X=(xs.py run --data helipr --odo A)
for m in ours_uf ours_ufa; do
  for c in 0 1 2 3 4 5 6 7; do
    step "ours_${m}_own_$c" gpu "$PY" "${X[@]}" --method $m --map Town01 --qseqs Town02 --chunk $c/8
  done
  step "ours_${m}_control" gpu "$PY" "${X[@]}" --method $m --qseqs Town02 --control
  step "ours_${m}_other" gpu "$PY" "${X[@]}" --method $m --map Town01 --qseqs DCC02 --tag _ctlTown01 --qstride 10
done

# ---- 8. baselines: xs.py (Scan Context, STD, BTC on the processor; BEVPlace++, EgoNN on the GPU) --------------------
for m in sc std btc; do
  step "base_${m}_own" cpu "$PY" "${X[@]}" --method $m --map Town01 --qseqs Town02
  step "base_${m}_control" cpu "$PY" "${X[@]}" --method $m --qseqs Town02 --control
  step "base_${m}_other" cpu "$PY" "${X[@]}" --method $m --map Town01 --qseqs DCC02 --tag _ctlTown01 --qstride 10
done
for m in bevplace egonn; do
  p="$PY"; [ $m = egonn ] && p="$PYE"
  step "base_${m}_own" gpu env EGONN_DEVICE=cuda EGONN_GROUND=-0.9 "$p" "${X[@]}" --method $m --map Town01 --qseqs Town02
  step "base_${m}_control" gpu env EGONN_DEVICE=cuda EGONN_GROUND=-0.9 "$p" "${X[@]}" --method $m --qseqs Town02 --control
  step "base_${m}_other" gpu env EGONN_DEVICE=cuda EGONN_GROUND=-0.9 "$p" "${X[@]}" --method $m --map Town01 --qseqs DCC02 \
    --tag _ctlTown01 --qstride 10
done
cd "$R"
# same data as ours_ufa (Scan Context, BEVPlace++, EgoNN on the joined scans; repair-A odometry)
for lane in main egonn; do
  p="$PY"; [ $lane = egonn ] && p="$PYE"
  if ! cpu "$PY" scripts/baselines_same/same.py plan --phase heldout --env $lane > "$LOGD/same_plan_$lane.txt" 2>> "$LOGD/same_plan.log"; then
    log "same_plan_$lane failed"; FAILS+=("same_plan_$lane")
  fi
  k=0
  while read -r job; do
    k=$((k + 1))
    step "same_${lane}_$k" scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 \
      MKL_NUM_THREADS=2 EGONN_DEVICE=cuda EGONN_THREADS=2 "$p" scripts/baselines_same/same.py $job --odo A < /dev/null
  done < "$LOGD/same_plan_$lane.txt"
done
# ImLPR: frame lists, descriptors (pieces under the GPU lock; exit 3 = pieces left), rows
step imlpr_plan cpu "$PY" scripts/imlpr/rows.py helipr_plan
t0=$(date +%s)
for try in $(seq 1 60); do
  gpu "$PYI" scripts/imlpr/describe.py run --data helipr --seqs Town01,Town02 >> "$LOGD/imlpr_desc.log" 2>&1
  rc=$?; [ $rc -eq 3 ] || break
done
log "imlpr_desc exit $rc ($(( $(date +%s) - t0 )) s)"
printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" imlpr_desc "$rc" "$(( $(date +%s) - t0 ))" >> "$LOGD/steps.tsv"
[ "$rc" -eq 0 ] || FAILS+=(imlpr_desc)
step imlpr_rows gpu "$PY" scripts/imlpr/rows.py helipr
# UniLGL (intensity factor 1/8, protocol 6.2), SegMap, MapClosures: their own chains, phase heldout
subchain unilgl_single unilgl heldout --iscale helipr=0.125
subchain unilgl_j10 unilgl heldout --iscale helipr=0.125 --form j10 --odo A
subchain segmap_native segmap heldout --form native --odo A   # query side needs odometry on HeLiPR (lc.select_odo)
subchain segmap_same segmap heldout --form same --odo A
subchain segmap_j10 segmap heldout --form j10 --odo A
subchain mc_native mapclosures heldout --form native --odo A
subchain mc_same mapclosures heldout --form same --odo A

# ---- 9. row gate, then tables (only after every row is written and complete; protocol 8, red-team R1) -------------
echo "rows_written $(date '+%F %T') tree $TREE" >> "$REC"
if [ ${#FAILS[@]} -gt 0 ]; then
  log "STOP before the tables: failed steps: ${FAILS[*]} (repair under protocol 8, log it in section 10, start again)"
  exit 4
fi
if ! step row_gate cpu "$PY" scripts/proof/heldout_eval.py gate; then
  log "STOP before the tables: the row gate refused ($LOGD/row_gate.log); a row given up is named in protocol 10 first"
  exit 4
fi
if [ "$SMOKE" = 1 ]; then
  log "dry run: gate passed; no tables (nothing is scored on the sample)"
else
  step tables cpu "$PY" scripts/proof/heldout_eval.py all
fi
log "end"
