"""Are two OKVIS2-X runs of a sequence the same? (check of the log option: with the option off, and with the log on,
the app must give the trajectory of the run before the change)

  same_traj.py <sequence> <mode a> <mode b>

Compares causal_trajectory.csv (rows, state ids, times, keyframe flags, positions, orientations) and the snapshot
index; prints the largest differences.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main():
    seq, a, b = sys.argv[1:4]
    A = pd.read_csv(C.WORK / seq / a / 'raw' / 'causal_trajectory.csv')
    B = pd.read_csv(C.WORK / seq / b / 'raw' / 'causal_trajectory.csv')
    out = dict(sequence=seq, a=a, b=b, rows=[len(A), len(B)])
    n = min(len(A), len(B))
    A, B = A.iloc[:n], B.iloc[:n]
    out.update(same_state_ids=bool((A['state_id'].to_numpy() == B['state_id'].to_numpy()).all()),
               same_times=bool((A['t_ns'].to_numpy() == B['t_ns'].to_numpy()).all()),
               same_keyframe_flags=bool((A['is_keyframe'].to_numpy() == B['is_keyframe'].to_numpy()).all()),
               max_position_difference_m=float(np.abs(A[['px', 'py', 'pz']].to_numpy() - B[['px', 'py', 'pz']].to_numpy()).max()),
               max_quaternion_difference=float(np.abs(A[['qx', 'qy', 'qz', 'qw']].to_numpy() - B[['qx', 'qy', 'qz', 'qw']].to_numpy()).max()),
               identical_file=(C.WORK / seq / a / 'raw' / 'causal_trajectory.csv').read_bytes()
               == (C.WORK / seq / b / 'raw' / 'causal_trajectory.csv').read_bytes())
    sa = pd.read_csv(C.WORK / seq / a / 'raw' / 'causal_snapshots_index.csv')
    sb = pd.read_csv(C.WORK / seq / b / 'raw' / 'causal_snapshots_index.csv')
    out['snapshot_index_identical'] = sa.equals(sb)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
