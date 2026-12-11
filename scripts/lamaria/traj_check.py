"""Check of an OKVIS2-X run on a LaMAria training sequence against the pseudo ground truth (evaluation only).

  traj_check.py <sequence> [--mode vio]

Reads the causal trajectory of the run (the state published right after each frame) and the pseudo ground truth,
brought to IMU poses by common.truth_imu. Prints and writes traj_check.json:
- coverage (frames, truth poses inside the run, largest gap between frames);
- body of the truth file (IMU or camera 0) as found from the relative rotations, and the relative rotation error over
  10 s after that (a check of the frames);
- local scale: median ratio of the chord lengths over 10 s and 30 s, OKVIS / truth (1 = metric);
- position error after a rigid fit (rotation, translation) and after a similarity fit (with scale);
- drift at revisits: for every pair (pose, nearest older pose within 2 m in the truth, at least 30 s and 20 m of path
  apart) the distance of the two poses in the OKVIS frame. A loop closure removes this distance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def fit(a: np.ndarray, b: np.ndarray, scale: bool = False):
    """R, t, s with b ~ s R a + t (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (A ** 2).sum() * len(a)) if scale else 1.0
    return R, mb - s * R @ ma, s


def revisit_pairs(t: np.ndarray, p: np.ndarray, radius: float = 2.0, gap_s: float = 30.0, gap_m: float = 20.0):
    """(i, j): pose i with its nearest older pose j within the radius, at least gap_s and gap_m of path earlier."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    tree = cKDTree(p)
    out = []
    for i, js in enumerate(tree.query_ball_point(p, radius)):
        js = np.array(js)
        js = js[(t[i] - t[js] >= gap_s) & (s[i] - s[js] >= gap_m)]
        if len(js):
            out.append((i, int(js[np.argmin(np.linalg.norm(p[js] - p[i], axis=1))])))
    return np.array(out, np.int64).reshape(-1, 2), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--mode', default='vio')
    a = ap.parse_args()
    c = C.okvis_trajectory(a.seq, a.mode)
    tg_ns, T_GS, info = C.truth_imu(a.seq, c)
    tc_ns = c['t_ns'].to_numpy(np.int64)
    T_WS = C.T_of(c[['px', 'py', 'pz']].to_numpy(float), c[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
    Tv, inside = C.interp_poses(tc_ns, T_WS, tg_ns)
    Tv, Tg, tg = Tv[inside], T_GS[inside], tg_ns[inside] * 1e-9
    pv, pg = Tv[:, :3, 3], Tg[:, :3, 3]
    k = max(1, int(round(10.0 / np.median(np.diff(tg)))))
    rel = np.einsum('nji,njk->nik', Tv[:-k, :3, :3], Tv[k:, :3, :3]), np.einsum('nji,njk->nik', Tg[:-k, :3, :3], Tg[k:, :3, :3])
    rot_err = np.degrees(Rotation.from_matrix(np.einsum('nji,njk->nik', rel[0], rel[1])).magnitude())
    R, t0, _ = fit(pv, pg)
    err = np.linalg.norm(pv @ R.T + t0 - pg, axis=1)
    Rs, ts, s = fit(pv, pg, scale=True)
    err_s = np.linalg.norm(s * pv @ Rs.T + ts - pg, axis=1)
    pairs, path = revisit_pairs(tg, pg)
    s10, n10 = C.chord_scale(pv, pg, tg, 10.0)
    s30, _ = C.chord_scale(pv, pg, tg, 30.0)
    out = dict(sequence=a.seq, mode=a.mode, frames=int(len(c)), keyframes=int(c['is_keyframe'].sum()),
               okvis_span_s=float((tc_ns[-1] - tc_ns[0]) * 1e-9), truth_poses=int(len(tg_ns)),
               truth_poses_covered=int(inside.sum()), largest_frame_gap_s=float(np.diff(tc_ns).max() * 1e-9), **info,
               relative_rotation_error_10s_median_deg=float(np.median(rot_err)), path_m=float(path[-1]),
               chord_scale_10s=s10, chord_scale_30s=s30, chords_10s=n10,
               ate_rmse_m=float(np.sqrt((err ** 2).mean())), ate_max_m=float(err.max()),
               ate_similarity_rmse_m=float(np.sqrt((err_s ** 2).mean())), similarity_scale_truth_per_okvis=s,
               revisit_pairs=int(len(pairs)))
    if len(pairs):
        d_true = np.linalg.norm(pg[pairs[:, 0]] - pg[pairs[:, 1]], axis=1)
        d_vio = np.linalg.norm(pv[pairs[:, 0]] - pv[pairs[:, 1]], axis=1)
        gap = tg[pairs[:, 0]] - tg[pairs[:, 1]]
        out.update(revisit_gap_s_median=float(np.median(gap)), revisit_gap_s_max=float(gap.max()),
                   revisit_true_distance_median_m=float(np.median(d_true)),
                   revisit_okvis_distance_median_m=float(np.median(d_vio)),
                   revisit_okvis_distance_90_m=float(np.percentile(d_vio, 90)),
                   revisit_okvis_distance_max_m=float(d_vio.max()))
    (C.WORK / a.seq / a.mode / 'traj_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
