#!/bin/bash
# Run the export on all EuRoC sequences, one at a time, then the ATE table.
# Usage: scripts/okvis/run_all.sh [SEQ ...]
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SEQS=${@:-MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult}
for s in $SEQS; do
  "$REPO/scripts/okvis/run_export.sh" "$s" || echo "$s FAILED"
done
cd "$REPO" && env -u PYTHONPATH uv run python scripts/okvis/ate.py $SEQS --table data/work/demos/euroc/okvis/ate_table.csv
