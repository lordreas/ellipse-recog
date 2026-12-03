#!/usr/bin/env bash
# Watch the stage-2 logs: one line per job log with an error, one line when the driver log shows its end marker.
#   scripts/lidar_benchmarks/watch.sh <log prefix, e.g. kitti_> <driver log> <end marker>
logs=/home/leonard/git/ellipse-recog/data/work/demos/lidar_benchmarks/logs
prefix="$1"; driver="$2"; marker="$3"
seen=""
while true; do
  for f in "$logs/$prefix"*.log; do
    [ -e "$f" ] || continue
    if grep -qE "Traceback|Killed|MemoryError|exit 137" "$f"; then
      case " $seen " in
        *" $f "*) ;;
        *) echo "error in $(basename "$f"): $(grep -E 'Error|Killed' "$f" | tail -n 1 | cut -c1-200)"; seen="$seen $f" ;;
      esac
    fi
  done
  if grep -q "$marker" "$logs/$driver"; then echo "end: $(tail -n 1 "$logs/$driver")"; exit 0; fi
  sleep 30
done
