"""The real OKVIS2-X loop-closure run (mode lc: closures applied, drift budget) against the VIO run (evaluation only).

  lc_check.py <sequence> [--lc lc] [--vio vio]

- closures: frames with recognised_place = 1 in the causal trajectory, grouped into events (frames less than 2 s
  apart); per event the truth distance to the nearest keyframe of the run at least 60 s older (a closure with no such
  keyframe within 2 m is not a loop of the protocol; beyond 15 m it is at a wrong place);
- the jump of the causal pose at the event (change of the causal position between the frames before and at it);
- position error after a rigid fit (ATE, RMSE) of the final trajectory (final_trajectory.csv: after loop closure) and
  of the causal trajectory, lc run against vio run; distance between the two visits at the revisit pairs of
  traj_check.py (final trajectory).
Output: data/work/demos/lamaria/okvis/<sequence>/<lc>/lc_check.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from traj_check import fit, revisit_pairs  # noqa: E402


def final_traj(seq: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    # rows have one field more than the header (a trailing comma): no index column; time in ns as t_ns
    f = pd.read_csv(C.WORK / seq / mode / 'raw' / 'final_trajectory.csv', skipinitialspace=True, index_col=False)
    return f['timestamp'].to_numpy(np.int64), f[['p_WS_W_x', 'p_WS_W_y', 'p_WS_W_z']].to_numpy(float)


def ate(t_ns, p, tg, T_GS):
    Tg, ok = C.interp_poses(tg, T_GS, t_ns)
    pg = Tg[ok, :3, 3]
    R, t0, _ = fit(p[ok], pg)
    e = np.linalg.norm(p[ok] @ R.T + t0 - pg, axis=1)
    return float(np.sqrt((e ** 2).mean())), pg, p[ok], t_ns[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--lc', default='lc')
    ap.add_argument('--vio', default='vio')
    a = ap.parse_args()
    out = dict(sequence=a.seq, lc=a.lc, vio=a.vio)
    c = pd.read_csv(C.WORK / a.seq / a.lc / 'raw' / 'causal_trajectory.csv')
    tg, T_GS, _ = C.truth_imu(a.seq, C.okvis_trajectory(a.seq, a.vio))
    rec = c[c['recognised_place'] == 1]
    t = c['t_ns'].to_numpy(np.int64)
    p = c[['px', 'py', 'pz']].to_numpy(float)
    ev = []
    if len(rec):
        tr = rec['t_ns'].to_numpy(np.int64)
        starts = np.r_[0, np.flatnonzero(np.diff(tr) > 2e9) + 1]
        kf = c[c['is_keyframe'] == 1]
        tk = kf['t_ns'].to_numpy(np.int64)
        Tk, okk = C.interp_poses(tg, T_GS, tk)
        for s, e in zip(starts, np.r_[starts[1:], len(tr)]):
            t0 = int(tr[s])
            Tq, okq = C.interp_poses(tg, T_GS, np.array([t0]))
            i = int(np.searchsorted(t, t0))
            jump = float(np.linalg.norm(p[i] - p[i - 1])) if i > 0 else float('nan')
            old = okk & (tk <= t0 - 60e9)
            d60 = float(np.linalg.norm(Tk[old, :3, 3] - Tq[0, :3, 3], axis=1).min()) if old.any() and okq[0] else None
            anyold = okk & (tk <= t0 - 5e9)
            d5 = float(np.linalg.norm(Tk[anyold, :3, 3] - Tq[0, :3, 3], axis=1).min()) if anyold.any() and okq[0] else None
            ev.append(dict(t_s=round((t0 - t[0]) * 1e-9, 2), frames=int(e - s), jump_m=round(jump, 3),
                           nearest_kf_60s_older_m=d60, nearest_kf_5s_older_m=d5))
    out.update(recognised_frames=int(len(rec)), events=len(ev),
               events_with_kf_60s_older_within_2m=int(sum(x['nearest_kf_60s_older_m'] is not None and
                                                          x['nearest_kf_60s_older_m'] <= 2.0 for x in ev)),
               events_without_kf_60s_older_within_15m=int(sum(x['nearest_kf_60s_older_m'] is None or
                                                              x['nearest_kf_60s_older_m'] > 15.0 for x in ev)),
               event_list=ev)
    for mode in (a.lc, a.vio):
        tf, pf = final_traj(a.seq, mode)
        e_final, pg, pv, tv = ate(tf, pf, tg, T_GS)
        cc = pd.read_csv(C.WORK / a.seq / mode / 'raw' / 'causal_trajectory.csv').drop_duplicates('t_ns')
        e_causal, *_ = ate(cc['t_ns'].to_numpy(np.int64), cc[['px', 'py', 'pz']].to_numpy(float), tg, T_GS)
        pairs, _ = revisit_pairs(tv * 1e-9, pg)
        d = np.linalg.norm(pv[pairs[:, 0]] - pv[pairs[:, 1]], axis=1) if len(pairs) else np.zeros(0)
        out[mode] = dict(ate_final_rmse_m=round(e_final, 3), ate_causal_rmse_m=round(e_causal, 3), revisit_pairs=int(len(pairs)),
                         revisit_distance_final_median_m=round(float(np.median(d)), 3) if len(d) else None,
                         revisit_distance_final_max_m=round(float(d.max()), 3) if len(d) else None)
    (C.WORK / a.seq / a.lc / 'lc_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'event_list'}, indent=1))


if __name__ == '__main__':
    main()
