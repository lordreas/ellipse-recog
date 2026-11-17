"""Drift of the ICP odometry of the query submaps against the oracle odometry (pose file). CPU only.

Per query: the backward odometry window of ``submap.odometry.OdometryMotion`` (cached in
``data/work/demos/scale/submap/odometry/``, so later submap runs with ``motion = odometry`` reuse it), then for the
scan nearest to 5, 10, 20, 40 m of travel before the query: the error of the relative pose (scan to query scan)
against the pose file, as translation (m) and rotation (deg), and the error of the query scan's velocity (m/s)
that the de-skew uses. The pose file is read here only, in the evaluation.

  env -u PYTHONPATH OMP_NUM_THREADS=4 uv run python scripts/study/lidar_submap_odometry.py --split validation \
      --sets A B B2 C D E --tag gs_val
Output: ``data/work/demos/scale/submap/odometry_<tag>.csv`` and a printed summary.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.eval.runner import RunConfig, SequenceCache, select_queries  # noqa: E402
from ellipse_recog.geometry import rotation_angle_deg  # noqa: E402
from ellipse_recog.methods.ours_submap import submap_root  # noqa: E402
from ellipse_recog.submap.motion import OracleMotion  # noqa: E402
from ellipse_recog.submap.odometry import OdometryMotion  # noqa: E402

DISTS = (5.0, 10.0, 20.0, 40.0)


def busy(limit: int) -> bool:
    """At least ``limit`` submap runs are active (the shared machine allows two jobs of this agent)."""
    out = subprocess.run(['pgrep', '-fc', '^/home/leonard/git/ellipse-recog/.venv/bin/python3 scripts/study/lidar_submap_run'],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0) >= limit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map-split', default='outbound')
    ap.add_argument('--split', default='validation')
    ap.add_argument('--sets', nargs='+', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--uids', default=None)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max-jobs', type=int, default=1, help='wait while this many submap runs are active')
    a = ap.parse_args()
    cfg = RunConfig(map_split=a.map_split, sets=a.sets, split=a.split, images=False)
    Q = select_queries(cfg)
    if a.every > 1:
        Q = pd.concat([g.iloc[::a.every] for _, g in Q.groupby('set', sort=False)]).reset_index(drop=True)
    if a.uids:
        keep = set(Path(a.uids).read_text().split())
        Q = Q[Q['uid'].isin(keep)].reset_index(drop=True)
    out = submap_root() / f'odometry_{a.tag}.csv'
    rows = pd.read_csv(out).to_dict('records') if out.exists() else []
    done = {r['uid'] for r in rows}
    seqs = SequenceCache(None)
    odo, orc = {}, {}
    t0 = time.time()
    for k, q in enumerate(Q.itertuples()):
        if q.uid in done:
            continue
        while a.max_jobs and busy(a.max_jobs):
            time.sleep(30)
        seq = seqs(q.sequence)
        if seq.name not in odo:
            odo[seq.name] = OdometryMotion(seq, cache_root=submap_root() / 'odometry', threads=a.threads)
            orc[seq.name] = OracleMotion(seq)
        iq = seq.lidar_index(int(q.lidar_stamp))
        t1 = time.time()
        w = odo[seq.name].window(iq, 40.0)
        dt = time.time() - t1
        o = orc[seq.name]
        Tq = np.linalg.inv(o.pose(iq))
        idx = np.array(sorted(w._T))
        s = o.travelled[iq] - o.travelled[idx]
        row = dict(uid=q.uid, set=q.set, sequence=q.sequence, scans=len(idx), span_m=float(s.max()), run_s=dt,
                   speed=float(np.linalg.norm(o.rate(iq)[:3])),
                   speed_err=float(np.linalg.norm(w.rate(iq)[:3] - o.rate(iq)[:3])),
                   yawrate_err_dps=float(np.degrees(abs(w.rate(iq)[5] - o.rate(iq)[5]))),
                   odo_span_m=float(np.nanmax(w.travelled)))
        for d in DISTS:
            if s.max() < d - 1.0:
                continue
            i = int(idx[np.argmin(np.abs(s - d))])
            To, Td = Tq @ o.pose(i), w.pose(i)
            row[f'te_{d:g}'] = float(np.linalg.norm(To[:3, 3] - Td[:3, 3]))
            row[f're_{d:g}'] = float(rotation_angle_deg(To[:3, :3].T @ Td[:3, :3]))
            row[f'odo_s_{d:g}'] = float(w.travelled[i])
        rows.append(row)
        if k % 20 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f'{k + 1}/{len(Q)} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(out, index=False)
    cols = [c for c in D.columns if c.startswith(('te_', 're_'))] + ['speed_err', 'yawrate_err_dps', 'scans']
    print(D[cols].describe(percentiles=[0.5, 0.9, 0.99]).round(3).to_string())


if __name__ == '__main__':
    main()
