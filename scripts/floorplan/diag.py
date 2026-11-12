"""Item F3 helpers: diagnosis with ground truth (never used by the front-end or the engine).

- tilt error of the levelled frame (IMU only, IMU + vertical vanishing point);
- plan ray-cast at the true pose: true range per panorama azimuth; camera height above the floor per query
  from ``r_true * tan(depression)`` (diagnosis only);
- overlay figures: plan with the floor outline and the landmarks at the true pose; panorama with outline.
"""
from __future__ import annotations

import cv2
import numpy as np

from common import FRAMES, PLAN_RES, WORK, corrected, gt_pose, load_gt, true_pose2d, floor_of
from plan_landmarks import load_occupancy

_OCC = {}


def occupancy(floor: str):
    if floor not in _OCC:
        occ, (H, W) = load_occupancy(floor)
        _OCC[floor] = (occ.astype(bool), H, W)
    return _OCC[floor]


def raycast(floor: str, p: np.ndarray, ang: np.ndarray, rmax: float = 40.0, step: float = 0.02) -> np.ndarray:
    """Range from p (map metres) along map angles ``ang`` to the first occupied plan pixel (inf if none)."""
    occ, H, W = occupancy(floor)
    s = np.arange(step, rmax, step)
    X = p[0] + s[None, :] * np.cos(ang)[:, None]
    Y = p[1] + s[None, :] * np.sin(ang)[:, None]
    c = np.floor(X / PLAN_RES).astype(int)
    r = (H - 1 - np.floor(Y / PLAN_RES)).astype(int)
    inside = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    hit = np.zeros_like(inside)
    hit[inside] = occ[r[inside], c[inside]]
    first = hit.argmax(1)
    out = np.where(hit.any(1), s[first], np.inf)
    return out


def query_truth(seq: str, q: int, Q: dict | None = None, gt=None):
    """True 2D pose of the levelled frame of query q and the tilt errors (deg) of the IMU and VP up vectors."""
    Q = Q if Q is not None else dict(np.load(WORK / 'queries' / seq / f'{q:04d}.npz'))
    gt = gt if gt is not None else load_gt(seq)
    R_map_c0, p, dt = gt_pose(gt, float(Q['t']))
    up_true = R_map_c0.T @ np.array([0, 0, 1.0])
    tilt = {}
    for k in ('up_imu', 'up_vp'):
        u = Q[k] / np.linalg.norm(Q[k])
        tilt[k] = float(np.degrees(np.arccos(np.clip(u @ up_true, -1, 1))))
    R2, t2, head, _ = true_pose2d(R_map_c0, p, Q['R_c0_L'])
    return dict(R=R2, t=t2, heading=head, tilt_imu=tilt['up_imu'], tilt_vp=tilt['up_vp'], z=float(p[2]), dt=dt)


def height_estimate(seq: str, q: int, Q: dict, T: dict):
    """Camera height above the floor from the floor edge and the plan ray-cast at the true pose (diagnosis).
    Returns (h, number of columns used, ranges true, ranges image at h0)."""
    Q = corrected(Q)
    phi = Q['phi']
    ang = phi + T['heading']
    r_true = raycast(floor_of(seq), T['t'], ang)
    dep = Q['dep'].astype(float)
    h_col = r_true * np.tan(dep)
    ok = np.isfinite(h_col) & (r_true < 20) & (Q['lab_above'] != 255)
    # keep columns where the floor edge is at a plan wall: robust central part
    if ok.sum() < 30:
        return np.nan, int(ok.sum()), r_true
    h = np.median(h_col[ok])
    good = ok & (np.abs(h_col / h - 1) < 0.15)
    return float(np.median(h_col[good])) if good.sum() > 20 else float(h), int(good.sum()), r_true


def overlay(seq: str, q: int, map_npz, out_path, s: float | None = None, extra_title: str = ''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    Q = corrected(dict(np.load(WORK / 'queries' / seq / f'{q:04d}.npz')))
    T = query_truth(seq, q, Q)
    h, ncol, r_true = height_estimate(seq, q, Q, T)
    s = (h / float(Q['h0'])) if s is None and np.isfinite(h) else (s or 1.0)
    M = np.load(map_npz)
    fl = floor_of(seq)
    occ, H, W = occupancy(fl)
    phi = Q['phi']
    r_img = float(Q['h0']) / np.tan(Q['dep'].astype(float))
    pts = r_img[:, None] * np.stack([np.cos(phi), np.sin(phi)], -1)
    pm = s * pts @ T['R'].T + T['t']
    xq = s * Q['x'] @ T['R'].T + T['t'] if len(Q['x']) else np.zeros((0, 2))
    fig = plt.figure(figsize=(18, 10))
    ax = fig.add_subplot(2, 1, 1)
    c0, r0 = T['t']
    win = 18
    ax.imshow(occ[::2, ::2], cmap='gray_r', extent=[0, W * PLAN_RES, 0, H * PLAN_RES], alpha=0.5)
    ax.plot(M['x'][:, 0], M['x'][:, 1], 'b.', ms=4, label='plan landmarks')
    cc = M['kind'] == 3
    ax.plot(M['x'][cc, 0], M['x'][cc, 1], 'o', color='navy', ms=6, label='plan column centre')
    ax.plot(pm[:, 0], pm[:, 1], '.', color='orange', ms=1.5, label='floor outline (true pose)')
    k = Q['kind']
    ax.plot(xq[k == 0, 0], xq[k == 0, 1], 'r+', ms=10, mew=2, label='query corner')
    ax.plot(xq[k == 1, 0], xq[k == 1, 1], 'mx', ms=9, mew=2, label='query jump edge')
    ax.plot(xq[k == 2, 0], xq[k == 2, 1], 'o', mfc='none', mec='red', ms=7, mew=1.5, label='query vertical edge')
    ax.plot(xq[k == 3, 0], xq[k == 3, 1], 's', mfc='none', mec='lime', ms=9, mew=2, label='query facade column')
    ax.plot(xq[k == 4, 0], xq[k == 4, 1], 'D', mfc='none', mec='cyan', ms=9, mew=2, label='query column (class)')
    ax.plot(c0, r0, 'g^', ms=10)
    ax.set_xlim(c0 - win * 1.6, c0 + win * 1.6)
    ax.set_ylim(r0 - win * 0.8, r0 + win * 0.8)
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title(f'{seq} q{q}: h_est={h:.2f} m (cols {ncol}), scale {s:.2f}, tilt imu {T["tilt_imu"]:.2f} vp '
                 f'{T["tilt_vp"]:.2f} deg {extra_title}')
    ax2 = fig.add_subplot(2, 1, 2)
    P = cv2.imread(str(Q['image']))[..., ::-1]
    ax2.imshow(P)
    res = float(Q['res'])
    eps0 = np.radians(float(Q['eps_top']))
    cols = np.arange(len(phi)) + 0.5
    ax2.plot(cols, (eps0 + Q['dep']) / res, '-', color='orange', lw=0.8)
    ax2.plot(cols, (eps0 - Q['ele']) / res, '-', color='cyan', lw=0.8)
    # true floor edge from the plan ray-cast at the true pose and the estimated height
    if np.isfinite(h):
        dep_true = np.arctan2(h, r_true)
        ax2.plot(cols, (eps0 + dep_true) / res, '-', color='lime', lw=0.6, alpha=0.7)
    if len(Q['uv']):
        ax2.plot(Q['uv'][:, 0], Q['uv'][:, 1], 'r+', ms=10, mew=2)
    ax2.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_path, dpi=80)
    plt.close(fig)
    return dict(h=h, s=s, **T)
