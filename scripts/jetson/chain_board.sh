#!/usr/bin/env bash
# Workstation driver of the full-chain bench on the Jetson (docs/jetson_chain.md). Every board-side action stays inside
# ~/ellipse-recog-bench (rule J2); ssh with BatchMode and a 10 s connect timeout (rule J1). Extra ssh options (e.g. a
# HostName given by the lead) in JETSON_SSH_OPTS.
#   chain_board.sh state                 read-only state of the board (power mode, clocks, load, memory, disk, users)
#   chain_board.sh code                  src, configs, scripts/jetson -> ~/ellipse-recog-bench/repo_chain
#   chain_board.sh data <stage>          files of copy_<stage>.txt (chain_plan.py copy) -> ~/ellipse-recog-bench/work_chain
#   chain_board.sh plans                 plan_*.tsv -> the board
#   chain_board.sh start <stage>         chain_jetson.sh on plan_<stage>.tsv, detached (setsid nohup); prints its pid;
#                                        end of the board window in CHAIN_DEADLINE ("YYYY-MM-DD HH:MM", default 2026-12-11 07:00)
#   chain_board.sh wait <pid>            returns when that process has ended (tail --pid on the board)
#   chain_board.sh fetch                 results (jetson/, warm/, marks, tegrastats) -> WORK_ROOT/demos/jetson/chain
#   chain_board.sh clean <stage>         deletes the files of copy_<stage>.txt on the board (large maps, rule J5)
set -uo pipefail
MAIN=${MAIN:-/home/leonard/git/ellipse-recog}
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
W=$MAIN/data/work
CH=$W/demos/jetson/chain
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 ${JETSON_SSH_OPTS:-}"
RB='~/ellipse-recog-bench'
LOGS=$CH/logs
mkdir -p "$LOGS"
cmd=${1:?command}; shift
case $cmd in
    state)
        f=$LOGS/state_$(date +%Y%m%d_%H%M%S).txt
        $SSH jetson 'set -x; hostname; uname -r; cat /etc/nv_tegra_release; nvpmodel -q 2>&1 | head -3;
            cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor;
            for d in /sys/class/devfreq/*gpu*; do echo $d $(cat $d/cur_freq $d/min_freq $d/max_freq $d/governor 2>/dev/null); done;
            uptime; free -g; df -h ~; du -sh ~/ellipse-recog-bench/* 2>/dev/null; who;
            ps -eo user,pid,pcpu,pmem,etime,comm --sort=-pcpu | head -15;
            timeout 10 tegrastats --interval 1000;
            ls ~/ellipse-recog-bench; ls ~/ellipse-recog-bench/bevplace2 ~/ellipse-recog-bench/bevplace2/runs/*/ 2>&1 | head;
            . ~/ellipse-recog-bench/venv/bin/activate && python -c "import sys, numpy, torch, cupy, scipy, cv2;
print(sys.version.split()[0], numpy.__version__, torch.__version__, torch.version.cuda, cupy.__version__, scipy.__version__, cv2.__version__)"' > "$f" 2>&1
        echo "state -> $f"; cat "$f" ;;
    code)
        cd "$HERE"
        $SSH jetson "mkdir -p $RB/repo_chain $RB/work_chain/demos/jetson/chain"
        rsync -a --delete --exclude __pycache__ --exclude '*.so' -e "$SSH" src configs "jetson:$RB/repo_chain/"
        rsync -a --exclude __pycache__ -e "$SSH" scripts/jetson "jetson:$RB/repo_chain/scripts/"
        $SSH jetson "du -sh $RB/repo_chain" ;;
    data)
        st=${1:?stage}
        rsync -a -L --files-from="$CH/copy_$st.txt" -e "$SSH" "$W/" "jetson:$RB/work_chain/" &&
        rsync -a -e "$SSH" "$CH/copy_$st.txt" "jetson:$RB/work_chain/demos/jetson/chain/" &&
        $SSH jetson "du -sh $RB/work_chain; df -h ~ | tail -1" ;;
    plans)
        rsync -a -e "$SSH" "$CH"/plan_*.tsv "jetson:$RB/work_chain/demos/jetson/chain/" ;;
    bev)  # BEVPlace++ upstream (REIN.py, licence, released weights) where the earlier bench left none
        cd "$MAIN/external/bevplace2"
        rsync -a -R --ignore-existing -e "$SSH" REIN.py LICENSE runs/Aug08_10-17-29/model_best.pth.tar \
            "jetson:$RB/bevplace2/"
        $SSH jetson "ls -la $RB/bevplace2 $RB/bevplace2/runs/Aug08_10-17-29; sha256sum $RB/bevplace2/runs/Aug08_10-17-29/model_best.pth.tar" ;;
    start)
        st=${1:?stage}
        $SSH jetson "cd $RB && (CHAIN_DEADLINE='${CHAIN_DEADLINE:-2026-12-11 07:00}' setsid nohup bash repo_chain/scripts/jetson/chain_jetson.sh \
            work_chain/demos/jetson/chain/plan_$st.tsv > chain_$st.log 2>&1 < /dev/null & echo \$!)" ;;
    wait)
        pid=${1:?pid}
        $SSH -o ServerAliveInterval=60 jetson "tail --pid=$pid -f /dev/null"; echo "wait ended: $?" ;;
    fetch)
        mkdir -p "$CH/jetson" "$CH/warm"
        rsync -a -e "$SSH" "jetson:$RB/work_chain/demos/jetson/chain/jetson/" "$CH/jetson/"
        rsync -a -e "$SSH" "jetson:$RB/work_chain/demos/jetson/chain/warm/" "$CH/warm/" 2>/dev/null
        rsync -a -e "$SSH" "jetson:$RB/chain_*.log" "$LOGS/" 2>/dev/null
        ls "$CH/jetson" | wc -l ;;
    clean)
        st=${1:?stage}
        $SSH jetson "cd $RB/work_chain && xargs -a demos/jetson/chain/copy_$st.txt rm -f -- && du -sh $RB/work_chain && df -h ~ | tail -1" ;;
    *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
