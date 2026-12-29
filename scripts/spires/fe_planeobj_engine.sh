#!/usr/bin/env bash
# usage: engine.sh <name> '<params json>'   -> query landmarks, map render-detect (det_add: tags 0,1,2), candidates a and b, chains
set -uo pipefail
N="$1"; PAR="$2"
WT=/home/leonard/git/ellipse-recog/.claude/worktrees/agent-aeed042c5fe27af50
M=/home/leonard/git/ellipse-recog; export WORK_ROOT=$M/data/work SPIRES_ROOT=$M/data/datasets/oxford_spires
O=/media/leonard/T9/ellipse-recog/spires_frontend/r2_planeobj
R=/media/leonard/T9/ellipse-recog/spires_frontend/run
cd $WT
echo "== $(date +%T) query $N"
[ -n "${SKIPQ:-}" ] || env -u PYTHONPATH $M/.venv/bin/python scripts/spires/fe_planeobj.py query --name "$N" --params "$PAR" --workers ${QW:-4}
echo "== $(date +%T) map $N"
PLANEOBJ_PARAMS="$PAR" $M/scripts/tools/gpu_lock.sh shared $M/scripts/tools/mem_run.sh 14 env -u PYTHONPATH $M/.venv/bin/python scripts/spires/fe_mapb.py render-detect --variant g3r --det fe_planeobj:det_pr --out $O/g3_$N --workers 4
echo "$PAR" > $O/g3_$N/params.json
G=/media/leonard/T9/ellipse-recog/spires_frontend/run/_in/grav_scene2
for v in a b; do
  mkdir -p $R/po_${v}_$N
  if [ $v = a ]; then
    Q="[\"$O/q/$N\", \"$G/topview\"]"; T="[\"$O/g3_$N/tag0_{site}.npz\", \"topview@r03\"]"; MO="[2, 3]"
  else
    Q="[\"$G/objects\", \"$G/topview\", \"$O/q/$N\"]"; T="[\"objects\", \"topview@r03\", \"$O/g3_$N/tag0_{site}.npz\"]"; MO="[2, 3, 2]"
  fi
  cat > $R/po_${v}_$N/cand.json <<J
{"q": $Q, "tls": $T, "merge": 0.3, "min_obs": $MO, "tlsvar": "v3sub", "level": "$R/_in/ups_scene2_all.npz"}
J
done
for v in ${VARIANTS:-a b}; do
  bash scripts/spires/fe_chain.sh tune po_${v}_$N
done
echo "== $(date +%T) engine.sh done $N"
