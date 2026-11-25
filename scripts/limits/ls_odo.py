"""Wheel odometry of the query drives (agent "lseq", docs/lidar_seq.md M2): the motion source without the truth.

1. Calibration on the freeway MAP drive (`boreas-2025-07-18-16-24`; its truth is map-building data, not a query):
   pulses per metre of the wheel counter (median of |truth step| / |odometry step| over 200 m steps) and the sign of
   the yaw (the odometry heading change against the truth). Nothing is fitted on a query drive.
2. Lidar poses of every query of a split from the odometry alone (`limits/odometry.py`), at the frame time (the paired
   camera stamp: the scan is de-skewed to it and the truth is given at it), in a local frame per drive. File
   `data/work/demos/limits/ls/ls-odo-<split>.csv` (uid, sequence, x, y, yaw, gyro file).
3. ORACLE diagnosis (evaluation only): the error of the odometry motion against the truth motion of query pairs at
   fixed distances (position error in m and as a share of the distance; heading error).

    env -u PYTHONPATH uv run python scripts/limits/ls_odo.py fw
    env -u PYTHONPATH uv run python scripts/limits/ls_odo.py fw --scale-err 0.02 --gyro-bias-dps 0.1   # stress test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ls_lib as L  # noqa: E402
from ellipse_recog.boreas.paths import boreas_root  # noqa: E402
from ellipse_recog.boreas.sequence import PoseTable  # noqa: E402
from ellipse_recog.limits import odometry as O  # noqa: E402
from ellipse_recog.limits import scanpair as SP  # noqa: E402

CALIB_DRIVE = 'boreas-2025-07-18-16-24'
STEP_M = 200.0
DIAG_GAPS = [20, 50, 100, 200, 300]


def calibrate() -> dict:
    root = boreas_root()
    sd = root / CALIB_DRIVE
    dr = O.read_drive(sd)
    lever, yoff = O.mounting(sd / 'calib')
    t, x, y, psi = O.dead_reckon(dr['t_dmi'], dr['pulses'], 1.0, dr['t_gyro'], dr['yaw_rate'])   # in pulses
    lp = PoseTable.load(sd / 'applanix' / 'lidar_poses.csv')
    ts = lp.stamps / 1e6
    ok = (ts > t[0]) & (ts < t[-1])
    ts, T = ts[ok], lp.T[ok]
    tru = np.c_[T[:, 0, 3], T[:, 1, 3], np.arctan2(T[:, 1, 0], T[:, 0, 0])]
    s_true = np.r_[0, np.cumsum(np.hypot(*np.diff(tru[:, :2], axis=0).T))]
    i0 = np.arange(0, len(ts), 25)
    i1 = np.searchsorted(s_true, s_true[i0] + STEP_M)
    v = i1 < len(ts)
    i0, i1 = i0[v], i1[v]
    odo = O.sensor_poses(ts, t, x, y, psi, (0.0, 0.0), 0.0)        # wheel path in pulses (no lever: scale fit)
    d_true = np.hypot(*(tru[i1, :2] - tru[i0, :2]).T)
    d_odo = np.hypot(*(odo[i1, :2] - odo[i0, :2]).T)
    ppm = float(np.median(d_odo / d_true))
    dh_true = SP.wrap(tru[i1, 2] - tru[i0, 2])
    dh_odo = SP.wrap(odo[i1, 2] - odo[i0, 2])
    big = np.abs(dh_true) > np.radians(2)
    sign = float(np.sign(np.median(dh_odo[big] / dh_true[big])))
    out = dict(drive=CALIB_DRIVE, pulses_per_m=ppm, yaw_sign=sign, gyro=dr['gyro'], lever_fl=lever,
               yaw_offset_deg=float(np.degrees(yoff)), steps=int(len(i0)),
               scale_q01_q99=[float(v) for v in np.percentile(d_odo / d_true / ppm, [1, 99])])
    # check on the map drive with the calibration: motion errors at 200 m
    t, x, y, psi = O.dead_reckon(dr['t_dmi'], dr['pulses'], ppm, dr['t_gyro'], sign * dr['yaw_rate'])
    odo = O.sensor_poses(ts, t, x, y, psi, lever, yoff)
    e = []
    for a, b in zip(i0, i1):
        pt, dt = SP.motion(tru[a], tru[b])
        po, do = SP.motion(odo[a], odo[b])
        e.append((np.hypot(*(do - dt)), np.degrees(abs(SP.wrap(po - pt))), np.hypot(*dt)))
    e = np.array(e)
    out['map_drive_200m'] = dict(pos_med=float(np.median(e[:, 0])), pos_p99=float(np.percentile(e[:, 0], 99)),
                                 share_med=float(np.median(e[:, 0] / e[:, 2])),
                                 share_p99=float(np.percentile(e[:, 0] / e[:, 2], 99)),
                                 head_med=float(np.median(e[:, 1])), head_p99=float(np.percentile(e[:, 1], 99)))
    return out


def query_poses(split: str, cal: dict, scale_err: float = 0.0, bias_dps: float = 0.0) -> pd.DataFrame:
    """Odometry poses of the queries; ``scale_err`` and ``bias_dps`` degrade the odometry (stress test of a worse
    vehicle: pulses per metre off by that share, a constant gyro bias in deg/s)."""
    root = boreas_root()
    q = pd.read_csv(L.work_root() / 'runs' / L.RUNS[split] / 'queries.csv')
    rows = []
    wheel_dir = root / CALIB_DRIVE / 'calib'
    for seq, g in q.groupby('sequence'):
        sd = root / seq
        dr = O.read_drive(sd)
        lever, yoff = O.mounting(sd / 'calib', wheel_dir)
        t, x, y, psi = O.dead_reckon(dr['t_dmi'], dr['pulses'], cal['pulses_per_m'] * (1.0 + scale_err), dr['t_gyro'],
                                     cal['yaw_sign'] * dr['yaw_rate'] + np.radians(bias_dps))
        P = O.sensor_poses(g['camera_stamp'].to_numpy() / 1e6, t, x, y, psi, lever, yoff)
        rows.append(pd.DataFrame(dict(uid=g['uid'].to_numpy(), sequence=seq, x=P[:, 0], y=P[:, 1], yaw=P[:, 2],
                                      gyro=dr['gyro'], lever_f=lever[0], lever_l=lever[1],
                                      yaw_offset_deg=np.degrees(yoff))))
    return pd.concat(rows, ignore_index=True)


def diagnose(split: str, odo: pd.DataFrame):
    """ORACLE: odometry motion against the truth motion for query pairs of one drive at fixed distances."""
    d = L.load(split)
    q = d['q']
    o = odo.set_index('uid').loc[q['uid']]
    P = o[['x', 'y', 'yaw']].to_numpy()
    tp = np.c_[d['gt_T'][:, :2, 3], L.yaw_of(d['gt_T'])]
    print(f'\n### {L.SPLIT_NAME[split]}: ORACLE error of the odometry motion (partner chosen on the odometry, causal)\n')
    print('| Gap D m | pairs | gap m median | position error m: median / 90% / 99% / largest | share of the distance: '
          'median / 99% | heading error deg: median / 99% / largest |')
    print('|---|---|---|---|---|---|')
    res = {}
    gyro = o['gyro'].to_numpy()
    for D in DIAG_GAPS:
        e, src = [], []
        for _, g in q.groupby('sequence'):
            idx = g.index.to_numpy()
            p = SP.partners(g['lidar_stamp'].to_numpy(), P[idx, :2], float(D), 100.0, 'past')
            for i, j in zip(idx[p >= 0], idx[p[p >= 0]]):
                pt, dt = SP.motion(tp[j], tp[i])
                po, do = SP.motion(P[j], P[i])
                e.append((np.hypot(*(do - dt)), np.degrees(abs(SP.wrap(po - pt))), np.hypot(*dt)))
                src.append(gyro[i])
        e = np.array(e)
        res[D] = (e, np.array(src))
        print(row(str(D), e))
    print('\nBy gyro file, D = 200 m:')
    e, src = res[200]
    for s in np.unique(src):
        print(row(s, e[src == s]))
    return res


def row(name, e) -> str:
    sh = e[:, 0] / e[:, 2]
    return (f'| {name} | {len(e)} | {np.median(e[:, 2]):.0f} | {np.median(e[:, 0]):.2f} / {np.percentile(e[:, 0], 90):.2f} / '
            f'{np.percentile(e[:, 0], 99):.2f} / {e[:, 0].max():.2f} | {np.median(sh):.4f} / {np.percentile(sh, 99):.4f} | '
            f'{np.median(e[:, 1]):.3f} / {np.percentile(e[:, 1], 99):.3f} / {e[:, 1].max():.2f} |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('splits', nargs='*', default=['fw'])
    ap.add_argument('--scale-err', type=float, default=0.0, help='stress test: pulses per metre off by this share')
    ap.add_argument('--gyro-bias-dps', type=float, default=0.0, help='stress test: constant gyro bias, deg/s')
    a = ap.parse_args()
    cal = calibrate()
    print('## Calibration on the map drive\n')
    print(json.dumps(cal, indent=1))
    tag = '' if not (a.scale_err or a.gyro_bias_dps) else f'-s{a.scale_err:g}-b{a.gyro_bias_dps:g}'
    if not tag:
        (L.out_dir() / 'ls-odo-calib.json').write_text(json.dumps(cal, indent=1))
    else:
        print(f'\nSTRESS TEST: pulses per metre x {1 + a.scale_err:g}, gyro bias {a.gyro_bias_dps:g} deg/s')
    for split in a.splits:
        odo = query_poses(split, cal, a.scale_err, a.gyro_bias_dps)
        odo.to_csv(L.out_dir() / f'ls-odo-{split}{tag}.csv', index=False)
        print(f'\n{split}: gyro file per drive: {odo.groupby("sequence")["gyro"].first().to_dict()}')
        diagnose(split, odo)


if __name__ == '__main__':
    main()
