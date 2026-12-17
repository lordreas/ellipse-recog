#!/bin/bash
# Rows G4 / G5 of docs/lamaria_gnssokvis.md in one chain: waits until the chain of repetitions 2-3 has ended (done file),
# trial runs G4a-c on the development runs, choice and freeze commit (vote_select.py -> vote_choice.json), G4 and G5 on
# all six runs (one repetition), then external/okvis2-x back to the branch wip/lf/lc-inject. Done file:
# data/work/demos/lamaria_gnssokvis/vote_chain.done. Log: data/work/demos/lamaria_gnssokvis/chain.log.
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAIN=/home/leonard/git/ellipse-recog
GNS=$MAIN/data/work/demos/lamaria_gnssokvis
while [ ! -f "$GNS/phase_jobs_p2_r23.done" ]; do sleep 60; done
echo "$(date) vote chain: trials" >> "$GNS/chain.log"
"$REPO/scripts/lamaria/gnss_chain.sh" "$GNS/jobs_p3_trial.txt"
"$REPO/scripts/lamaria/py.sh" "$REPO/scripts/lamaria/vote_select.py" > "$GNS/vote_select.log" 2>&1 || { echo "$(date) vote_select failed" >> "$GNS/chain.log"; touch "$GNS/vote_chain.done"; exit 1; }
git -C "$REPO" add scripts/lamaria/vote_choice.json
git -C "$REPO" commit -q -m "LaMAria G4/G5 settings frozen from the trial runs on the development runs (vote_choice.json)" >> "$GNS/chain.log" 2>&1
echo "$(date) vote chain: freeze commit $(git -C "$REPO" log --oneline -1)" >> "$GNS/chain.log"
"$REPO/scripts/lamaria/gnss_chain.sh" "$GNS/jobs_p4_g45.txt"
git -C "$MAIN/external/okvis2-x" checkout -q wip/lf/lc-inject >> "$GNS/chain.log" 2>&1
echo "$(date) vote chain end; okvis2-x on $(git -C "$MAIN/external/okvis2-x" branch --show-current)" >> "$GNS/chain.log"
touch "$GNS/vote_chain.done"
