#!/usr/bin/env bash
# The one run of the HeLiPR held-out test (docs/proof/heldout_protocol.md, version 1, section 8; loader:
# docs/proof/heldout_loader.md). WRITTEN, NOT RUN (2026-12-26). Start it once, by hand:
#   HELDOUT_DIFF_OK=<sha256 printed by the first, refused start> scripts/proof/heldout_chain.sh
# Order (protocol 8): record -> unpack -> loader checks -> truth checks (session check first) -> out-of-map counts ->
# map and map-only steps -> ours (single scan, accumulated; own, control, other-place control) -> baselines -> tables.
# Every step skips work whose output exists, so a restart after a crash continues (protocol 8: crashes and memory
# limits may be repaired; log each repeat in the protocol, section 10). Logs show progress only (protocol 8: nobody
# reads labels, errors or counts of Town queries before the tables).
#
# Refuses to start when:
#   - a Town archive (LiDAR/Ouster.tar.gz or .tar.xz) or a Town truth file (LiDAR_GT/Ouster_gt.txt) is missing;
#   - a download (gdown) still runs;
#   - the frozen paths have uncommitted changes;
#   - HELDOUT_DIFF_OK is not the SHA-256 of `git diff <protocol commit> HEAD -- <frozen paths>`. Whether that diff holds
#     only added data-set entries is not checkable by machine: the chain prints the diff stat and every removed line,
#     a human reads the diff and sets HELDOUT_DIFF_OK to the printed value;
#   - the free disk space is below DISK_MIN_GB on the repository disk or T9_MIN_GB on the T9;
#   - a path to be linked to the T9 (below) exists on the repository disk as a real folder or file, or links elsewhere.
#
# Disk layout (estimate from the stored MulRan Sejong outputs of the same steps and the sample smoke run; about 25 GB
# in all; docs/proof/heldout_loader.md section 8). Large outputs go to the T9 ($T9W) through links made before the
# first step; the repository disk keeps only small files (map-only statistics, frame tables, plans, SegMap piece
# files while a stage runs: below 1.5 GB). Scans stay on the NAS (unpacked beside the archive).
#   data/work/demos/lidar_benchmarks/helipr_xs        -> $T9W/work           maps, engine cache, descriptors, key-frame
#                                                                            clouds, odometry, rows, logs, truth checks
#   data/work/demos/imlpr/desc/helipr                 -> $T9W/imlpr_desc     ImLPR descriptors of Town01, Town02
#   data/work/landmarks/<cache>/he                    -> $T9W/landmarks/...  landmark files of the HeLiPR scans
#   data/work/demos/segmap/{seg,target}/<form>/helipr_* -> $T9W/segmap/...   SegMap segments and target maps (merged)
#   truth session check scan cache: HELIPR_TRUTH_CACHE = $T9W/truth_cache
#   Same-data descriptors and MapClosures features: their default caches on the T9 (SAME_ROOT, MC_CACHE), unchanged.
set -uo pipefail
R=/home/leonard/git/ellipse-recog
cd "$R" || exit 1
PROTO=35916a04
H="${HELIPR_ROOT:-/mnt/ugnas/Datasets/helipr}"
SEQS=(Town01 Town02)
T9W="${HELDOUT_T9:-/media/leonard/T9/ellipse-recog/helipr_xs}"
OUTD="$R/data/work/demos/lidar_benchmarks/helipr_xs"           # a link to $T9W/work (section 0b)
LOGD="$OUTD/logs"
LOG="$LOGD/chain.log"
REC="$OUTD/run_record.txt"
PY="$R/.venv/bin/python"
PYE="$R/data/work/demos/spires_baselines/env/me_gpu/bin/python"
PYI="$R/data/work/envs/imlpr/venv/bin/python"
NPARTS="${TRUTH_PARTS:-8}"                     # truth session check: parallel processes (about 10 s per query each)
DISK_MIN_GB="${DISK_MIN_GB:-3}"                # repository disk: small files only (estimate below 1.5 GB)
T9_MIN_GB="${T9_MIN_GB:-40}"                   # T9: estimate about 25 GB (128 kB clusters of the exFAT included)
FROZEN=(src/ellipse_recog configs/lidar_benchmarks/unified.toml scripts/lidar_benchmarks/lc.py
        scripts/lidar_benchmarks/map_null.py scripts/lidar_benchmarks/xs.py scripts/lidar_benchmarks/xs_eval.py
        scripts/final_f scripts/imlpr scripts/unilgl scripts/segmap scripts/mapclosures scripts/baselines_same
        scripts/baselines_extra configs/lidar_benchmarks/imlpr_frozen.json configs/lidar_benchmarks/unilgl_frozen.json)
E=(env -u PYTHONPATH WORK_ROOT="$R/data/work" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3)
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
refuse() { echo "REFUSED: $*" >&2; exit 2; }
cpu() { scripts/tools/mem_run.sh "${GB:-10}" "${E[@]}" "$@"; }
gpu() { scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh "${GB:-10}" "${E[@]}" "$@"; }
step() { local name="$1"; shift; "$@" >> "$LOGD/$name.log" 2>&1; local rc=$?; log "$name exit $rc"; return $rc; }

# ---- 0. preconditions ------------------------------------------------------------------------------------------------
for s in "${SEQS[@]}"; do
  ls "$H/$s"/LiDAR/Ouster.tar.gz "$H/$s"/LiDAR/Ouster.tar.xz 2>/dev/null | grep -q . || refuse "no archive $H/$s/LiDAR/Ouster.tar.*"
  [ -f "$H/$s/LiDAR_GT/Ouster_gt.txt" ] || refuse "no truth file $H/$s/LiDAR_GT/Ouster_gt.txt"
done
if ps -eo args | grep -q '[g]down'; then refuse "a download (gdown) still runs"; fi
git diff --quiet HEAD -- "${FROZEN[@]}" || refuse "uncommitted changes in the frozen paths"
[ -z "$(git ls-files --others --exclude-standard -- "${FROZEN[@]}")" ] || refuse "untracked files in the frozen paths"
DIFF_SHA=$(git diff "$PROTO" HEAD -- "${FROZEN[@]}" | sha256sum | cut -d' ' -f1)
echo "== frozen paths: git diff $PROTO HEAD --stat"
git diff --stat "$PROTO" HEAD -- "${FROZEN[@]}"
echo "== removed or changed lines (each must be an extended lookup line of a data-set entry):"
git diff -U0 "$PROTO" HEAD -- "${FROZEN[@]}" | grep -E '^-[^-]' || echo "(none)"
echo "== SHA-256 of the diff: $DIFF_SHA"
[ "${HELDOUT_DIFF_OK:-}" = "$DIFF_SHA" ] || refuse "read the diff (git diff $PROTO HEAD -- <frozen paths>), then set HELDOUT_DIFF_OK=$DIFF_SHA"
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
[ "$(free_gb "$R/data")" -ge "$DISK_MIN_GB" ] || refuse "less than $DISK_MIN_GB GB free on $R/data"
[ "$(free_gb /media/leonard/T9)" -ge "$T9_MIN_GB" ] || refuse "less than $T9_MIN_GB GB free on the T9 (large outputs)"
[ -x "$PYE" ] && [ -x "$PYI" ] || refuse "baseline environments missing"
PYS="$R/data/work/envs/segmap/venv/bin/python"
[ -x "$PYS" ] || refuse "SegMap environment missing"

# ---- 0b. large outputs on the T9: links on the repository disk (made once; a restart finds them) -------------------
link_dir() {    # $1 path on the repository disk -> folder $2 on the T9 (created)
  local p="$1" t="$2"
  if [ -L "$p" ]; then [ "$(readlink "$p")" = "$t" ] || refuse "$p links to $(readlink "$p"), not $t"
  elif [ -e "$p" ]; then refuse "$p exists on the repository disk; move it to $t by hand first"
  else mkdir -p "$t" "$(dirname "$p")" && ln -s "$t" "$p" || refuse "cannot link $p -> $t"; fi
}
link_file() {   # $1 file path on the repository disk -> file $2 on the T9 (written through the link by its step)
  local p="$1" t="$2"
  if [ -L "$p" ]; then [ "$(readlink "$p")" = "$t" ] || refuse "$p links to $(readlink "$p"), not $t"
  elif [ -e "$p" ]; then refuse "$p exists on the repository disk; move it to $t by hand first"
  else mkdir -p "$(dirname "$t")" "$(dirname "$p")" && ln -s "$t" "$p" || refuse "cannot link $p -> $t"; fi
}
link_dir "$OUTD" "$T9W/work"
link_dir "$R/data/work/demos/imlpr/desc/helipr" "$T9W/imlpr_desc"
for c in frontend_cuda-3e94561e63 objects-ec9a8b6d43; do      # the landmark caches of the sample smoke run
  [ -d "$R/data/work/landmarks/$c" ] && link_dir "$R/data/work/landmarks/$c/he" "$T9W/landmarks/$c/he"
done
# SegMap: the merged segment files and target maps of HeLiPR (piece folders *.parts stay on the repository disk: the
# merge removes them with rmdir, which a link does not allow); the step of each form from run_segmap.step_of
SEG="$R/data/work/demos/segmap"
for form in native same j10; do
  st=$(env -u PYTHONPATH "$PYS" -c "import sys, argparse; sys.path.insert(0, 'scripts/segmap'); import run_segmap as S; \
print(S.step_of(argparse.Namespace(step='', form='$form'), 'helipr'))" 2>/dev/null | tail -1)
  [[ "$st" =~ ^[0-9]+$ ]] || refuse "SegMap step of form $form not found"
  for f in helipr_Town01_map helipr_Town02_qxs helipr_DCC02_qxs; do
    link_file "$SEG/seg/${form}_s$st/$f.npz" "$T9W/segmap/seg/${form}_s$st/$f.npz"
  done
  link_file "$SEG/target/${form}_s$st/helipr_Town01.npz" "$T9W/segmap/target/${form}_s$st/helipr_Town01.npz"
done
export HELIPR_TRUTH_CACHE="$T9W/truth_cache"
mkdir -p "$LOGD" || refuse "cannot make $LOGD"

# ---- 1. record: commits and SHA-256 of truth files and archives (protocol 8) ----------------------------------------
log "start; protocol commit $PROTO, run commit $(git rev-parse HEAD)"
{
  echo "start $(date '+%F %T')"
  echo "protocol_commit $(git rev-parse "$PROTO")"
  echo "run_commit $(git rev-parse HEAD)"
  echo "frozen_diff_sha256 $DIFF_SHA"
  git log --format='commit %H %ad %s' --date=short "$PROTO"..HEAD
  for s in "${SEQS[@]}"; do
    for f in "$H/$s"/LiDAR/Ouster.tar.* "$H/$s/LiDAR_GT/Ouster_gt.txt" "$H/$s"/LiDAR_GT/global_Ouster_gt.txt; do
      [ -f "$f" ] && echo "sha256 $(sha256sum "$f")"
    done
  done
} >> "$REC"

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

# ---- 3. loader checks (sensor data and truth only) ------------------------------------------------------------------
for s in "${SEQS[@]}"; do
  [ -f "$OUTD/loader_check/$s.json" ] || step "loader_$s" cpu "$PY" scripts/proof/heldout_loader.py check --seq "$s" --chain
done
if [ -f "$H/Town01/LiDAR_GT/global_Ouster_gt.txt" ] && [ -f "$H/Town02/LiDAR_GT/global_Ouster_gt.txt" ]; then
  [ -f "$OUTD/loader_check/global_local.json" ] || step loader_global cpu "$PY" scripts/proof/heldout_loader.py globalcheck --seqs Town01,Town02
else
  log "protocol 5.2 not run: no global_Ouster_gt.txt (not part of the download)"
fi

# ---- 4. truth session check (protocol 5.3; before any method) ------------------------------------------------------
if [ ! -f "$OUTD/truth_fix/truth/Town02.parquet" ]; then
  [ -f "$OUTD/truth_fix/plan_Town02.json" ] || step truth_plan cpu "$PY" scripts/proof/heldout_truth.py plan
  seq 0 $((NPARTS - 1)) | xargs -P "$NPARTS" -I{} bash -c \
    'scripts/tools/mem_run.sh 6 env -u PYTHONPATH OMP_NUM_THREADS=2 HELIPR_TRUTH_CACHE='"$HELIPR_TRUTH_CACHE"' '"$PY"' scripts/proof/heldout_truth.py run --part {} --nparts '"$NPARTS"' >> '"$LOGD"'/truth_run_{}.log 2>&1; echo "$(date "+%F %T") truth part {} exit $?" >> '"$LOG"
  step truth_merge cpu "$PY" scripts/proof/heldout_truth.py merge
fi

# ---- 5. out-of-map queries, counted from the truth before any method (protocol 3) ----------------------------------
[ -f "$OUTD/out_of_map.json" ] || step out_of_map cpu "$PY" - <<'EOF'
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
print(json.dumps(out))
EOF

# ---- 6. map of Town01 and map-only steps -----------------------------------------------------------------------------
MAP="$OUTD/maps/ours_u/ours_u_Town01/map"
[ -f "$MAP/.built" ] || step map_build gpu "$PY" - <<'EOF'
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
  step "accstep_helipr_$mo" gpu "$PY" scripts/lidar_benchmarks/map_null.py accstep --mode $mo --data helipr --key ours_u_Town01
done
for mo in f3 f3_accr; do
  step "fixed_helipr_$mo" gpu "$PY" scripts/final_f/ff.py fixed --data helipr --key ours_u_Town01 --mode $mo
done
# control map (MulRan DCC01): its map-only files exist from the car tables; computed only where one is missing
for mo in final final_accr; do
  step "accstep_dcc01_$mo" gpu "$PY" scripts/lidar_benchmarks/map_null.py accstep --mode $mo --data mulran --key ours_u_DCC01
done
for mo in f3 f3_accr; do
  [ -f "$R/data/work/demos/lidar_benchmarks/map_null/src_$mo/mulran/ours_u_DCC01.npz" ] || \
    step "fixed_dcc01_$mo" gpu "$PY" scripts/final_f/ff.py fixed --data mulran --key ours_u_DCC01 --mode $mo
done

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
  cpu "$PY" scripts/baselines_same/same.py plan --phase heldout --env $lane > "$LOGD/same_plan_$lane.txt"
  while read -r job; do
    step "same_$lane" scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH OMP_NUM_THREADS=2 \
      MKL_NUM_THREADS=2 EGONN_DEVICE=cuda EGONN_THREADS=2 "$p" scripts/baselines_same/same.py $job --odo A < /dev/null
  done < "$LOGD/same_plan_$lane.txt"
done
# ImLPR: frame lists, descriptors (pieces under the GPU lock; exit 3 = pieces left), rows
step imlpr_plan cpu "$PY" scripts/imlpr/rows.py helipr_plan
for try in $(seq 1 60); do
  gpu "$PYI" scripts/imlpr/describe.py run --data helipr --seqs Town01,Town02 >> "$LOGD/imlpr_desc.log" 2>&1
  rc=$?; [ $rc -eq 3 ] || break
done
log "imlpr_desc exit $rc"
step imlpr_rows gpu "$PY" scripts/imlpr/rows.py helipr
# UniLGL (intensity factor 1/8, protocol 6.2), SegMap, MapClosures: their own chains, phase heldout
step unilgl_single scripts/unilgl/chain.sh heldout --iscale helipr=0.125
step unilgl_j10 scripts/unilgl/chain.sh heldout --iscale helipr=0.125 --form j10 --odo A
step segmap_native scripts/segmap/chain.sh heldout --form native
step segmap_same scripts/segmap/chain.sh heldout --form same --odo A
step segmap_j10 scripts/segmap/chain.sh heldout --form j10 --odo A
step mc_native scripts/mapclosures/chain.sh heldout --form native
step mc_same scripts/mapclosures/chain.sh heldout --form same --odo A

# ---- 9. tables (only after every row is written; protocol 8) -------------------------------------------------------
echo "rows_written $(date '+%F %T')" >> "$REC"
if [ -f scripts/proof/heldout_eval.py ]; then
  step tables cpu "$PY" scripts/proof/heldout_eval.py all
else
  log "rows written; tables NOT made: scripts/proof/heldout_eval.py does not exist yet (docs/proof/heldout_loader.md)"
fi
log "end"
