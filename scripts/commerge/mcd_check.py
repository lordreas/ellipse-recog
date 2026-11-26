"""ORACLE check of the MCD data layer (uses the truth; diagnosis only): are the frames, the extrinsic, the time base and
the de-skew right?

For pairs of keyframes k, k + gap of one session, the second scan is placed on the first with the true relative pose
(T_W_Q(k)^-1 T_W_Q(k + gap)) and GICP (small_gicp, voxel 0.25 m, correspondence 1 m) refines it. The correction that
GICP applies (translation, rotation) is small when the truth, the frames and the de-skew agree. Variants:
  as-built      the data layer of mcd_lib (extrinsic body <- Mid-70 from the calibration file, de-skew, t_ref = middle)
  no-deskew     the same without the de-skew
  inv-extr      the extrinsic inverted (a wrong convention)
  shift+-50ms   the truth taken 50 ms later / earlier than the LiDAR time
Also the share of points within 0.1 m of the other scan after the correction (sharpness).

    env -u PYTHONPATH uv run python scripts/commerge/mcd_check.py --seq ntu_day_02 --n 120
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cm_lib as L  # noqa: E402
import mcd_lib as M  # noqa: E402


def keyframe_sweeps(seq: str, n: int, step: float = 1.0):
    """The first n keyframe sweeps (raw points, point times, header time) as mcd_prep selects them."""
    gt = M.GroundTruth.load(M.MCD / seq / 'pose_inW.csv')
    out, last = [], None
    for t, xyz, dt in M.read_livox(M.MCD / seq / f'{seq}_mid70.bag'):
        if not gt.covers(t - 0.2, t + 0.3) or len(xyz) < 100:
            continue
        p = gt.at(t + 0.05)[0][:3, 3]
        if last is not None and np.linalg.norm(p - last) < step:
            continue
        out.append((t, xyz, dt))
        last = p
        if len(out) >= n:
            break
    return gt, out


def build(gt, sweeps, T_B_L, deskew=True, shift=0.0):
    scans, Ts = [], []
    for t, xyz, dt in sweeps:
        if deskew:
            q, T = M.deskew_to_query(xyz, dt, t + shift, gt, T_B_L)
        else:
            T = gt.at(t + shift + 0.05)[0] @ M.RX_PI
            p_b = xyz.astype(np.float64) @ T_B_L[:3, :3].T + T_B_L[:3, 3]
            q = (p_b @ M.RX_PI[:3, :3].T).astype(np.float32)   # Q = B turned about x (RX_PI is its own inverse)
        scans.append(q)
        Ts.append(T)
    return scans, np.stack(Ts)


def check(scans, Ts, gap):
    import small_gicp
    from scipy.spatial import cKDTree
    te, re, sharp = [], [], []
    for k in range(0, len(scans) - gap):
        a, b = scans[k].astype(np.float64), scans[k + gap].astype(np.float64)
        T0 = np.linalg.inv(Ts[k]) @ Ts[k + gap]
        res = small_gicp.align(a, b, T0, registration_type='GICP', downsampling_resolution=0.25,
                               max_correspondence_distance=1.0, num_threads=4)
        if not res.converged:
            continue
        T = np.asarray(res.T_target_source)
        E = np.linalg.inv(T0) @ T
        te.append(float(np.linalg.norm(E[:3, 3])))
        re.append(float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))))
        d, _ = cKDTree(a).query(b @ T0[:3, :3].T + T0[:3, 3])
        sharp.append(float((d < 0.1).mean()))
    te, re, sharp = map(np.asarray, (te, re, sharp))
    return dict(pairs=len(te), te_median=float(np.median(te)), te_p90=float(np.percentile(te, 90)),
                re_median=float(np.median(re)), re_p90=float(np.percentile(re, 90)),
                within_0p1m_at_truth=float(np.median(sharp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='ntu_day_02')
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--gap', type=int, default=2)
    a = ap.parse_args()
    T_B_L = M.load_extrinsic(M.MCD / 'calib' / 'calib_atv.yaml')
    gt, sweeps = keyframe_sweeps(a.seq, a.n)
    rows = {}
    for name, kw in [('as-built', dict(T_B_L=T_B_L)),
                     ('no-deskew', dict(T_B_L=T_B_L, deskew=False)),
                     ('inv-extr', dict(T_B_L=np.linalg.inv(T_B_L))),
                     ('shift+50ms', dict(T_B_L=T_B_L, shift=0.05)),
                     ('shift-50ms', dict(T_B_L=T_B_L, shift=-0.05))]:
        scans, Ts = build(gt, sweeps, **kw)
        rows[name] = check(scans, Ts, a.gap)
        print(name, json.dumps({k: round(v, 4) for k, v in rows[name].items()}), flush=True)
    speed = np.median(np.linalg.norm(np.diff(gt.T[:, :3, 3], axis=0), axis=1) / np.diff(gt.t))
    rows['meta'] = dict(seq=a.seq, keyframes=len(sweeps), gap=a.gap, median_speed_mps=float(speed),
                        T_B_L=T_B_L.tolist())
    out = L.WORK / 'tables' / f'cm-mcd-check-{a.seq}.json'
    out.write_text(json.dumps(rows, indent=1))
    print(out, 'median speed', round(float(speed), 2), 'm/s')


if __name__ == '__main__':
    main()
