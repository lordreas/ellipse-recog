"""Check of the offline drift budget (evaluate.drift_budget) against the real loop-closure run (evaluation only).

  budget_check.py <sequence>

Lists, for the log run, the frames with a candidate (old keyframe at least 60 s older) that passes the native gates,
with and without the drift budget, and the closure events of the lc run (lc_check.json) with a keyframe at least 60 s
older; times in seconds from the start of each run (both runs start with the same image).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402


def main():
    seq = sys.argv[1]
    lg, _ = E.okvis_log(seq)
    lg = lg[(lg['kind'] == 0) & (lg['stage'] == 5)].sort_values('t_ns', kind='stable').reset_index(drop=True)
    lg['budget'] = E.drift_budget(seq, lg)
    t0 = pd.read_csv(C.WORK / seq / 'log' / 'raw' / 'causal_trajectory.csv')['t_ns'].min()
    nat = lg[lg['pass_fixed'] == 1]
    print(f'log run: {len(lg)} candidates verified at the log gates, {len(nat)} pass the native gates, '
          f'{int(nat["budget"].sum())} of these also the drift budget; at the log gates {int(lg["budget"].sum())} pass the budget')
    for _, r in nat.iterrows():
        print(f"  frame {(r['t_ns'] - t0) * 1e-9:8.2f} s  old keyframe {(r['old_t_ns'] - t0) * 1e-9:8.2f} s  inliers "
              f"{int(r['ransac_inliers'])}  budget {'pass' if r['budget'] else 'FAIL'}")
    f = C.WORK / seq / 'lc' / 'lc_check.json'
    if f.exists():
        ev = json.loads(f.read_text())['event_list']
        print('lc run, events with a keyframe at least 60 s older (any distance):')
        for e in ev:
            if e['nearest_kf_60s_older_m'] is not None:
                print(f"  event {e['t_s']:8.2f} s  frames {e['frames']}  jump {e['jump_m']} m  nearest 60 s older keyframe "
                      f"{e['nearest_kf_60s_older_m']:.2f} m")


if __name__ == '__main__':
    main()
