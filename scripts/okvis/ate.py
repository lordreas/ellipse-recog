"""Absolute trajectory error of the OKVIS2-X export against the EuRoC ground truth.

Rigid alignment (rotation + translation, no scale; Umeyama/Kabsch on positions), then the root-mean-square
position error. Ground truth: mav0/state_groundtruth_estimate0/data.csv (pose of the IMU frame S in the
Vicon/Leica frame R), linearly interpolated at the estimated timestamps (pairs with a ground-truth gap
above 20 ms are skipped).

Usage: env -u PYTHONPATH uv run python scripts/okvis/ate.py V1_01_easy [MH_01_easy ...] [--table out.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'data' / 'datasets' / 'euroc'
WORK = REPO / 'data' / 'work' / 'demos' / 'euroc' / 'okvis'


def load_gt(seq: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.loadtxt(DATA / seq / 'mav0' / 'state_groundtruth_estimate0' / 'data.csv', delimiter=',', comments='#')
    return a[:, 0].astype(np.int64), a[:, 1:4]


def interp_gt(t_gt: np.ndarray, p_gt: np.ndarray, t: np.ndarray, max_gap_ns: float = 2e7):
    i = np.searchsorted(t_gt, t)
    ok = (i > 0) & (i < len(t_gt))
    i = np.clip(i, 1, len(t_gt) - 1)
    t0, t1 = t_gt[i - 1], t_gt[i]
    ok &= (t1 - t0) <= max_gap_ns
    w = ((t - t0) / np.maximum(t1 - t0, 1))[:, None]
    return (1 - w) * p_gt[i - 1] + w * p_gt[i], ok


def rigid_align(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimising sum |R src + t - dst|^2."""
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, md - R @ ms


def ate(seq: str, t: np.ndarray, p: np.ndarray) -> dict:
    t_gt, p_gt = load_gt(seq)
    q, ok = interp_gt(t_gt, p_gt, t)
    R, tt = rigid_align(p[ok], q[ok])
    e = np.linalg.norm(p[ok] @ R.T + tt - q[ok], axis=1)
    length = float(np.sum(np.linalg.norm(np.diff(q[ok], axis=0), axis=1)))
    return dict(rmse_m=float(np.sqrt(np.mean(e ** 2))), median_m=float(np.median(e)), max_m=float(e.max()),
                n=int(ok.sum()), n_total=len(t), length_m=length, R_GW=R.tolist(), t_GW=tt.tolist())


def evaluate(seq: str) -> dict:
    d = WORK / seq
    res = {}
    for name, f in [('causal', 'trajectory.csv'), ('loopclosed', 'trajectory_loopclosed.csv'),
                    ('final_ba', 'trajectory_final.csv'), ('keyframes_final_ba', 'keyframes.csv')]:
        if not (d / f).exists():
            continue
        df = pd.read_csv(d / f)
        res[name] = ate(seq, df.t_ns.to_numpy(np.int64), df[['px', 'py', 'pz']].to_numpy())
    tm = d / 'raw' / 'timing.csv'
    if tm.exists():
        res['timing'] = pd.read_csv(tm).iloc[0].to_dict()
    (d / 'ate.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--table', type=Path, default=None)
    a = ap.parse_args()
    rows = []
    for s in a.seqs:
        r = evaluate(s)
        row = dict(seq=s)
        for k in ('causal', 'loopclosed', 'final_ba'):
            if k in r:
                row[f'ate_{k}_m'] = round(r[k]['rmse_m'], 4)
        if 'final_ba' in r:
            row['n_frames'] = r['final_ba']['n']
            row['length_m'] = round(r['final_ba']['length_m'], 1)
        if 'timing' in r:
            row.update({f'{k}': round(v, 1) for k, v in r['timing'].items() if k.endswith('_s')})
        ei = WORK / s / 'export_info.json'
        if ei.exists():
            e = json.loads(ei.read_text())
            row.update(n_states=e.get('n_states_graph'), n_landmarks=e.get('n_landmarks'),
                       n_observations=e.get('n_observations'), n_snapshots=e.get('n_snapshots'),
                       reproj_px_median=round(e.get('reproj_px_median', float('nan')), 3))
        rows.append(row)
        print(json.dumps(row))
    if a.table:
        pd.DataFrame(rows).to_csv(a.table, index=False)
