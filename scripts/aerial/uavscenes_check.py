"""Check the UAVScenes poses of MARS-LVIG AMtown01 against our bag-based truth (RTK + attitude + mount).

UAVScenes (Wang et al., ICCV 2025; https://huggingface.co/datasets/sijieaaa/UAVScenes) re-publishes every 5th
camera frame of the MARS-LVIG sequences with a camera pose ``T4x4`` per frame (``sampleinfos_interpolated.json``)
and the raw RTK fixes. This script matches its AMtown01 frames to ours by the image header time and reports:
the transform from the UAVScenes world frame to our east-north-up frame (rigid fit of the camera centres), the
position residuals, the heading and tilt differences of the optical axis, and the time offset that fits best.
Ground-truth side only.

    env -u PYTHONPATH uv run python scripts/aerial/uavscenes_check.py
"""
from __future__ import annotations

import json
import os

import numpy as np

from ellipse_recog.aerial import camera as C
from ellipse_recog.aerial.data import Frames, Mount

DATA = '/home/leonard/git/ellipse-recog/data/datasets/mars_lvig/uavscenes_meta'


def load_samples(seq: str):
    d = json.load(open(f'{DATA}/interval5_CAM_LIDAR__interval5_{seq}__sampleinfos_interpolated.json'))
    t = np.array([float(x['OriginalImageName'][:-4]) for x in d])
    T = np.array([x['T4x4'] for x in d], float)
    return t, T, d


def rigid_fit(a, b):
    """R, t with b ~ R a + t (least squares, no scale), and the scale of the similarity fit for information."""
    ma, mb = a.mean(0), b.mean(0)
    H = (a - ma).T @ (b - mb)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = float(np.trace(np.diag(S) @ D) / ((a - ma) ** 2).sum())
    return R, mb - R @ ma, s


def main():
    F, M = Frames(), Mount.load()
    t_us, T, _ = load_samples('AMtown01')
    j = np.searchsorted(F.z['t'], t_us)
    j = np.clip(j, 1, F.n - 1)
    j = np.where(np.abs(F.z['t'][j - 1] - t_us) < np.abs(F.z['t'][j] - t_us), j - 1, j)
    dt = np.abs(F.z['t'][j] - t_us)
    ok = (dt < 1e-3) & F.ok[j]
    print(f'UAVScenes AMtown01: {len(t_us)} poses, {ok.sum()} matched to our frames by header time (|dt| < 1 ms)')
    t_us, T, j = t_us[ok], T[ok], j[ok]
    c_us = T[:, :3, 3]
    R_us = T[:, :3, :3]
    # our camera centres at the corrected image time (RTK interpolated), and our camera rotations
    c_en = F.enu[j]
    R_en = np.array([F.R_enu_cam(int(i), M) for i in j])
    R, t, s = rigid_fit(c_us, c_en)
    res = c_en - (c_us @ R.T + t)
    print(f'rigid fit UAVScenes -> ENU: scale of a similarity fit {s:.5f}; residual median {np.median(np.linalg.norm(res, axis=1)):.3f} m, '
          f'95% {np.percentile(np.linalg.norm(res, axis=1), 95):.3f} m; horizontal median {np.median(np.linalg.norm(res[:, :2], axis=1)):.3f} m')
    print('rotation of the fit (deg about z):', round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 3),
          ' tilt of its z axis (deg):', round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 3))
    # camera rotations in ENU from UAVScenes (cam-to-world assumed) vs ours
    R_usE = np.einsum('ij,njk->nik', R, R_us)
    th_us, tilt_us = C.camera_heading_tilt(R_usE)
    th_en, tilt_en = C.camera_heading_tilt(R_en)
    dth = np.degrees(np.angle(np.exp(1j * (th_us - th_en))))
    print(f'camera heading UAVScenes - ours: median {np.median(dth):.3f} deg, MAD {np.median(np.abs(dth - np.median(dth))):.3f}, '
          f'5-95% {np.percentile(dth, 5):.2f}..{np.percentile(dth, 95):.2f}')
    print(f'tilt of the optical axis: UAVScenes median {np.median(tilt_us):.2f} deg, ours {np.median(tilt_en):.2f} deg; '
          f'difference median {np.median(tilt_us - tilt_en):.3f}')
    # nadir point difference at the true height (optical axis direction difference projected to the ground)
    z_us = R_usE[:, :, 2]
    z_en = R_en[:, :, 2]
    h = F.agl[j]
    g_us = -z_us[:, :2] / z_us[:, 2:3] * h[:, None]
    g_en = -z_en[:, :2] / z_en[:, 2:3] * h[:, None]
    dg = g_us - g_en
    print(f'principal-axis ground point difference (from rotations only): median {np.nanmedian(np.linalg.norm(dg, axis=1)):.2f} m, '
          f'mean east-north {np.nanmean(dg, 0).round(2)}')
    # where the origin of our levelled query image lands on the ground: ours (truth with the fitted shifts) against
    # UAVScenes (its camera centre and rotation, the same pixel ray)
    t_ours = np.array([F.true_similarity(int(i), M, 80.0)[1] for i in j])
    d_cam = np.einsum('nji,j->ni', R_en, np.array([0.0, 0.0, -1.0]))      # our nadir ray in camera axes
    d_w = np.einsum('nij,nj->ni', R_usE, d_cam)
    c_usE = c_us @ R.T + t
    g = c_usE[:, :2] + d_w[:, :2] * (h / -d_w[:, 2])[:, None]
    dq = g - t_ours
    dq_cam = np.einsum('nji,nj->ni', np.array([C.rot2(float(a)) for a in th_en]), dq)
    print(f'query-origin ground point UAVScenes - ours (with shift_en, shift_q): median |d| {np.nanmedian(np.linalg.norm(dq, axis=1)):.2f} m, '
          f'95% {np.nanpercentile(np.linalg.norm(dq, axis=1), 95):.2f} m; median in the image frame {np.nanmedian(dq_cam, 0).round(2)} m')
    # best time offset of the RTK interpolation against the UAVScenes centres
    best = None
    for off in np.arange(-0.4, 0.41, 0.05):
        tt = F.z['t'][j] + off
        e = np.stack([np.interp(tt, F.z['t_rtk'], F.z['enu_rtk'][:, k]) for k in range(3)], -1)
        R2, t2, _ = rigid_fit(c_us, e)
        r = np.median(np.linalg.norm(e - (c_us @ R2.T + t2), axis=1))
        if best is None or r < best[1]:
            best = (off, r)
        print(f'  image time offset {off:+.2f} s: median residual {r:.3f} m')
    print(f'best image time offset for the RTK: {best[0]:+.2f} s (ours: -0.10 s)')
    out = dict(R=R.tolist(), t=t.tolist(), scale=s, heading_diff_median_deg=float(np.median(dth)),
               residual_median_m=float(np.median(np.linalg.norm(res, axis=1))), best_time_offset_s=float(best[0]))
    os.makedirs('/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets', exist_ok=True)
    json.dump(out, open('/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/uavscenes_check_AMtown01.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
