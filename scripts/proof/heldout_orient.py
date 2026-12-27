"""Rotation between the truth body frame and the Ouster scan frame of a HeLiPR sequence, and a sensitive check of it
(docs/proof/heldout_orient.md). Sensor data and truth only; no method of the benchmark runs here, no answer is read.

  heldout_orient.py estimate --seq <name>     C and its spread; JSON to <OUTDIR>/<name>.json
  heldout_orient.py ratetest --seq <name>     rotation-rate slopes and the truth-only elevation slope (report)
  heldout_orient.py decide --seq <name>       the truth-rotation rule (red-team review section 5, T2-T5): outcome flip /
                                              correct / stop and C (pitch, yaw; roll 0) -> <OUTDIR>/<name>_mode.json,
                                              the one file the loader option HELIPR_ORIENT=rule reads
  heldout_orient.py check --seq <name>        the check of section 2 with the stored truth and, if <name>_mode.json
                                              changes the truth, with the decided truth; JSON to <OUTDIR>/<name>_check.json

OUTDIR: HELDOUT_ORIENT_DIR, default docs/proof/heldout_orient. Any sequence other than the sample (name sample_*) is
read only inside scripts/proof/heldout_chain.sh, after its record step: HELDOUT_RECORD must name the run record, and
the record must hold the SHA-256 of that sequence's truth file as it is now (town_guard). No other way in.

Conventions. Truth: T_w_b (the rows of LiDAR_GT/Ouster_gt.txt, read by data.Helipr with the option off). Scan frame s.
C = R_b_s, so that T_w_s = T_w_b @ [C 0; 0 1] (a right-multiplication of every truth rotation). Angles of C: roll about
x, pitch about y, yaw about z, small angles; C = Rz(yaw) Ry(pitch) Rx(roll).

Procedure of ``estimate`` (fixed; the same for every sequence):
  odometry   scan-to-scan GICP (small_gicp, voxel 0.25 m, correspondence 1.0 m) between scans i - 1 and i, start at
             identity; then pairs (i, i + 5) for every even i, started at the composed step chain and refined with the
             same GICP. Result B_i = T_si_sj in the scan frame. Truth A_i = inv(T_w_b_i) T_w_b_j.
  straight   pairs with truth rotation < 1 deg and truth step > 2 m: unit translation of B (scan frame) against unit
             translation of A (body frame). Gives pitch and yaw of C. Assumption: the sensor moves along a straight line
             between the two scans (no lever-arm term without rotation).
  turns      pairs with truth rotation > 4 deg: rotation axis of B against rotation axis of A. Gives roll and pitch of
             C. Assumption: none beyond a rigid mount (axes of the same rigid motion are equal up to C).
  C          Kabsch fit of all straight directions and turn axes together (equal weights per vector).
  ground     second, independent estimate of roll and pitch: per scan a plane fitted to the scan points (RANSAC, 3-25 m,
             0.1 m band, then least squares on the band) gives the ground normal n_s in the scan frame; the truth gives
             world up in the body frame, n_b = R_w_b^T e_z, and (column ``ground_grade``) the road normal with the
             along-track grade of the truth path over +-10 m taken out. Assumption: the road surface around the car is
             level across the lane (no cross slope) and, for ``ground``, also along it.
  heading    every per-pair and per-scan value also binned by truth heading (8 bins of 45 deg); a fixed rotation on the
             body side gives a flat curve, a tilt on the world side a sinusoid in heading (amplitude reported).
  lever arm  (R_A - I) t = C t_B - t_A on the turn pairs (least squares; only the horizontal part is observable).
  blocks     every value per 10 s block of the sequence (median and count).

Procedure of ``check`` (fixed; the same for every sequence):
  queries    one scan per 10 m of truth path (data.keyframes), at most 300 spread evenly over the list.
  targets    the scans of a 2 m keyframe list whose truth path position lies 20-60 m before or after the query.
  points     voxel 0.2 m, range 3-60 m (query) and up to 80 m (targets); all placed with the truth pose (with or
             without C).
  share      share of query points within 0.3 m of the joined targets.
  ground     ground points of each scan: within 0.15 m of its own plane fit (scan frame, as in ``estimate``, fit on
             3-40 m). For each query ground point, the target ground points of one target scan within 0.3 m in xy; dz =
             query z - median target z. Per (query, target) pair the median dz; then over all pairs (a) the median |dz|
             per baseline bin 20-30, 30-45, 45-60 m, (b) median |dz| per range bin of the query point, and (c) the tilt
             seen by the check: least-squares slope of the pair dz against the baseline split into forward and left in
             the query heading (deg; zero if the rotation is right).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
sys.path.insert(0, str(ROOT / 'scripts' / 'proof'))
import data as Dm  # noqa: E402

OUTDIR = Path(os.environ.get('HELDOUT_ORIENT_DIR', ROOT / 'docs' / 'proof' / 'heldout_orient'))
CACHE = Dm.OUT / 'helipr_orient'
K = 5                  # pair gap (scans)
PAIR_STEP = 2          # first scan of a pair: every PAIR_STEP-th
STRAIGHT_DEG, STRAIGHT_M, TURN_DEG = 1.0, 2.0, 4.0
BLOCK_S = 10.0
MIN_VECTORS = 3          # estimate: fewer straight or turn pairs -> no C (written as insufficient)
DEG = np.degrees


# ---------------------------------------------------------------------------------------------------------- helpers
def truth_poses(D, s):
    """The stored truth, exactly as the loader gives it with the option off."""
    return np.asarray(D.frames(s)['T'], np.float64)


def rot_angle(R):
    return np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))


def rot_axis(R):
    a = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def euler_small(C):
    """roll, pitch, yaw (deg) of C = Rz(yaw) Ry(pitch) Rx(roll)."""
    from scipy.spatial.transform import Rotation
    y, p, r = Rotation.from_matrix(C).as_euler('ZYX', degrees=True)
    return [float(r), float(p), float(y)]


def from_euler(roll, pitch, yaw):
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler('ZYX', [yaw, pitch, roll], degrees=True).as_matrix()


def kabsch(a, b):
    """R minimising sum |a_k - R b_k|^2 (a, b unit vectors, rows)."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def voxel(p, v):
    k = np.floor(p / v).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return p[np.sort(i)]


def plane_fit(p, rmin, rmax, seed=0, iters=200, band=0.1):
    """Ground plane of one scan in its own frame: RANSAC on points of range rmin-rmax below the sensor, least squares on
    the band. Returns the upward unit normal n and offset d (n . x + d = 0), or None."""
    r = np.linalg.norm(p[:, :2], axis=1)
    q = p[(r > rmin) & (r < rmax) & (p[:, 2] < -0.5)]
    if len(q) < 500:
        return None
    rng = np.random.default_rng(seed)
    best, bn = None, -1
    for _ in range(iters):
        t = q[rng.choice(len(q), 3, replace=False)]
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.9:
            continue
        c = int((np.abs((q - t[0]) @ n) < band).sum())
        if c > bn:
            bn, best = c, (n, -n @ t[0])
    if best is None:
        return None
    n, d = best
    for _ in range(3):
        inl = q[np.abs(q @ n + d) < band]
        m = inl.mean(0)
        _, _, Vt = np.linalg.svd(inl - m, full_matrices=False)
        n = Vt[2] * np.sign(Vt[2][2])
        d = -n @ m
    return n, d


def blocks(t, v):
    """Median and count of v (rows; NaN dropped) per BLOCK_S block of time t (s from the sequence start)."""
    b = np.floor((t - t.min()) / BLOCK_S).astype(int) if len(t) else np.zeros(0, int)
    out = []
    for k in range(int(b.max()) + 1 if len(b) else 0):
        m = b == k
        vv = v[m]
        vv = vv[np.all(np.isfinite(vv), axis=1)] if vv.ndim > 1 else vv[np.isfinite(vv)]
        out.append(dict(block=k, n=int(len(vv)),
                        median=np.round(np.median(vv, 0), 3).tolist() if len(vv) else None))
    return out


def heading_curve(psi, v):
    """Median of v per 45 deg heading bin, and a fit v = c + a cos(psi) + b sin(psi) (body-side: a = b = 0)."""
    bins = np.floor(((psi + np.pi) % (2 * np.pi)) / (np.pi / 4)).astype(int)
    curve = []
    for k in range(8):
        m = (bins == k) & np.isfinite(v)
        curve.append(dict(bin_deg=[-180 + 45 * k, -135 + 45 * k], n=int(m.sum()),
                          median=round(float(np.median(v[m])), 3) if m.any() else None))
    m = np.isfinite(v)
    if m.sum() < 5:
        return dict(bins=curve)
    A = np.column_stack([np.ones(m.sum()), np.cos(psi[m]), np.sin(psi[m])])
    x, *_ = np.linalg.lstsq(A, v[m], rcond=None)
    cov = np.unique(bins[m]).size
    return dict(bins=curve, const=round(float(x[0]), 3), sin_amplitude=round(float(np.hypot(x[1], x[2])), 3),
                heading_bins_covered=int(cov))


def ensure_scan_cache():
    CACHE.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------------------------------------------- odometry
def odometry(D, s, threads):
    """Step chain (i - 1, i) and pairs (i, i + K) for even i, both scan-to-scan GICP in the scan frame. Cached."""
    import small_gicp
    ensure_scan_cache()
    f = CACHE / f'{s}_odo.npz'
    if f.exists():
        return dict(np.load(f))
    n = D.n(s)
    pre = collections.OrderedDict()

    def get(i):
        if i not in pre:
            pre[i] = small_gicp.preprocess_points(D.scan(s, i).astype(np.float64), downsampling_resolution=0.25,
                                                  num_threads=threads)
            while len(pre) > K + 3:
                pre.popitem(last=False)
        return pre[i]

    def reg(i, j, init):
        ti, tri = get(i)
        sj, _ = get(j)
        r = small_gicp.align(ti, sj, tri, init, registration_type='GICP', max_correspondence_distance=1.0,
                             num_threads=threads)
        return np.asarray(r.T_target_source), bool(r.converged), int(r.num_inliers), float(r.error)

    step = np.tile(np.eye(4), (n, 1, 1))              # step[i] = T_s(i-1)_s(i)
    step_ok = np.zeros(n, bool)
    pairs, B, inl, conv = [], [], [], []
    t0 = time.time()
    for i in range(1, n):
        init = step[i - 1] if i > 1 else np.eye(4)
        step[i], step_ok[i], _, _ = reg(i - 1, i, init)
        a = i - K
        if a >= 0 and a % PAIR_STEP == 0:
            T0 = np.eye(4)
            for k in range(a + 1, i + 1):
                T0 = T0 @ step[k]
            T, c, ni, _ = reg(a, i, T0)
            pairs.append((a, i))
            B.append(T)
            inl.append(ni)
            conv.append(c)
        if i % 500 == 0:
            print(f'odometry {s}: {i}/{n} scans, {time.time() - t0:.0f} s', flush=True)
    out = dict(pairs=np.asarray(pairs, np.int64).reshape(-1, 2), B=np.asarray(B).reshape(-1, 4, 4),
               inliers=np.asarray(inl, np.int64), converged=np.asarray(conv, bool), step=step, step_ok=step_ok)
    np.savez(f, **out)
    return out


# ------------------------------------------------------------------------------------------------------- estimate
def calib_candidates(seq_dir: Path):
    """Rotations of the published calibration and their compositions / inverses (text files only)."""
    from heldout_loader import read_matrix
    c = {}
    try:
        R_io, t_io = read_matrix(seq_dir / 'Calibration' / 'IMU_Ouster_extrinsic.txt', 'IMU - Ouster')
        R_ii, t_ii = read_matrix(seq_dir / 'Calibration' / 'INS_IMU_extrinsic.txt', 'IMU - INS')
    except (FileNotFoundError, KeyError, ValueError):
        return {}, {}
    c['imu_ouster'] = R_io
    c['imu_ouster_inverse'] = R_io.T
    c['ins_imu'] = R_ii
    c['ins_imu_inverse'] = R_ii.T
    for a, Ra in (('ins_imu', R_ii), ('ins_imu_inverse', R_ii.T)):
        for b, Rb in (('imu_ouster', R_io), ('imu_ouster_inverse', R_io.T)):
            c[f'{a}@{b}'] = Ra @ Rb
            c[f'{b}@{a}'] = Rb @ Ra
    return c, dict(imu_ouster_t=t_io.tolist(), ins_imu_t=t_ii.tolist())


def ground_normals(D, s, P, idx):
    out = np.full((len(idx), 3), np.nan)
    for k, i in enumerate(idx):
        f = plane_fit(D.scan(s, int(i)).astype(np.float64), 3.0, 25.0, seed=int(i))
        if f is not None:
            out[k] = f[0]
    return out


def road_normal_world(P, i, half=10.0):
    """World-frame road normal with the along-track grade of the truth path over +-half m (no cross slope)."""
    p = P[:, :3, 3]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    a = np.searchsorted(d, d[i] - half)
    b = min(np.searchsorted(d, d[i] + half), len(p) - 1)
    if b <= a:
        return np.array([0, 0, 1.0])
    u = p[b] - p[a]
    u /= np.linalg.norm(u)
    n = np.array([0, 0, 1.0]) - u * u[2]
    return n / np.linalg.norm(n)


def cmd_estimate(a):
    D = Dm.dataset('helipr')
    s = a.seq
    P = truth_poses(D, s)
    t = D.times(s) - D.times(s)[0]
    psi_all = np.arctan2(P[:, 1, 0], P[:, 0, 0])      # truth heading of the body x axis
    od = odometry(D, s, a.threads)
    pr, B = od['pairs'], od['B']
    A = np.linalg.inv(P[pr[:, 0]]) @ P[pr[:, 1]]
    angA, angB = rot_angle(A[:, :3, :3]), rot_angle(B[:, :3, :3])
    tA, tB = A[:, :3, 3], B[:, :3, 3]
    ok = od['converged'] & (np.abs(DEG(angA - angB)) < 0.5) & \
        (np.abs(np.linalg.norm(tA, axis=1) - np.linalg.norm(tB, axis=1)) < 0.2)
    straight = ok & (DEG(angA) < STRAIGHT_DEG) & (np.linalg.norm(tA, axis=1) > STRAIGHT_M)
    turn = ok & (DEG(angA) > TURN_DEG)
    if straight.sum() < MIN_VECTORS or turn.sum() < MIN_VECTORS:     # too short a sequence: no C (decide stops)
        out = dict(seq=s, insufficient=True, C=None, C_roll_pitch_yaw_deg=None, C_flip_roll_pitch_yaw_deg=None,
                   pairs=dict(total=int(len(pr)), kept=int(ok.sum()), straight=int(straight.sum()),
                              turns=int(turn.sum())), need=f'at least {MIN_VECTORS} straight and {MIN_VECTORS} turn pairs')
        OUTDIR.mkdir(parents=True, exist_ok=True)
        (OUTDIR / f'{s}.json').write_text(json.dumps(out, indent=1) + '\n')
        print(json.dumps(out))
        return
    uA = tA[straight] / np.linalg.norm(tA[straight], axis=1, keepdims=True)
    uB = tB[straight] / np.linalg.norm(tB[straight], axis=1, keepdims=True)
    aA, aB = rot_axis(A[turn, :3, :3]), rot_axis(B[turn, :3, :3])
    C = kabsch(np.vstack([uA, aA]), np.vstack([uB, aB]))
    rpy = euler_small(C)
    # per-vector small-angle components (deg)
    st_pitch = DEG(np.arcsin(uB[:, 2]) - np.arcsin(uA[:, 2]))          # elevation: uA_z = uB_z - pitch
    st_yaw = DEG(np.arctan2(uA[:, 1], uA[:, 0]) - np.arctan2(uB[:, 1], uB[:, 0]))
    tu_pitch = DEG(aA[:, 0] - aB[:, 0])
    tu_roll = DEG(aB[:, 1] - aA[:, 1])
    tp = t[pr[:, 0]]
    psi_p = psi_all[pr[:, 0]]
    # residuals after C
    res_st = DEG(np.arccos(np.clip(np.sum(uA * (uB @ C.T), 1), -1, 1)))
    res_tu = DEG(np.arccos(np.clip(np.sum(aA * (aB @ C.T), 1), -1, 1)))
    # per-block Kabsch (all vectors of the block)
    blk = []
    bS = np.floor(tp[straight] / BLOCK_S).astype(int)
    bT = np.floor(tp[turn] / BLOCK_S).astype(int)
    for k in range(int(np.floor(t.max() / BLOCK_S)) + 1):
        ms, mt = bS == k, bT == k
        e = dict(block=k, t_s=[k * BLOCK_S, (k + 1) * BLOCK_S], straight=int(ms.sum()), turns=int(mt.sum()))
        if ms.sum() >= 3:
            e['straight_pitch_yaw_deg'] = [round(float(np.median(st_pitch[ms])), 3), round(float(np.median(st_yaw[ms])), 3)]
        if mt.sum() >= 3:
            e['turn_roll_pitch_deg'] = [round(float(np.median(tu_roll[mt])), 3), round(float(np.median(tu_pitch[mt])), 3)]
        if ms.sum() >= 3 and mt.sum() >= 3:
            e['kabsch_roll_pitch_yaw_deg'] = np.round(euler_small(kabsch(np.vstack([uA[ms], aA[mt]]),
                                                                         np.vstack([uB[ms], aB[mt]]))), 3).tolist()
        blk.append(e)
    # bootstrap spread of the joint fit
    rng = np.random.default_rng(20261226)
    boot = []
    for _ in range(500):
        i1 = rng.integers(0, len(uA), len(uA))
        i2 = rng.integers(0, len(aA), len(aA))
        boot.append(euler_small(kabsch(np.vstack([uA[i1], aA[i2]]), np.vstack([uB[i1], aB[i2]]))))
    boot = np.asarray(boot)
    # ground normals, every 5th scan
    gi = np.arange(0, len(P), 5)
    ns = ground_normals(D, s, P, gi)
    nb_level = np.einsum('nji,j->ni', P[gi, :3, :3], np.array([0, 0, 1.0]))
    nb_grade = np.stack([P[i, :3, :3].T @ road_normal_world(P, i) for i in gi])
    gr = {}
    for name, nb in (('ground', nb_level), ('ground_grade', nb_grade)):
        g_pitch = DEG(nb[:, 0] - ns[:, 0])
        g_roll = DEG(ns[:, 1] - nb[:, 1])
        m = np.isfinite(g_pitch)
        gr[name] = dict(scans=int(m.sum()), roll_deg_median=round(float(np.median(g_roll[m])), 3),
                        pitch_deg_median=round(float(np.median(g_pitch[m])), 3),
                        roll_deg_p10_p90=np.round(np.percentile(g_roll[m], [10, 90]), 3).tolist(),
                        pitch_deg_p10_p90=np.round(np.percentile(g_pitch[m], [10, 90]), 3).tolist(),
                        blocks=blocks(t[gi][m], np.column_stack([g_roll[m], g_pitch[m]])),
                        heading_roll=heading_curve(psi_all[gi][m], g_roll[m]),
                        heading_pitch=heading_curve(psi_all[gi][m], g_pitch[m]))
    # residual of the ground normals after C (degrees between C n_s and n_b)
    m = np.all(np.isfinite(ns), 1)
    gr['ground_residual_after_C_deg_median'] = round(float(np.median(DEG(np.arccos(np.clip(
        np.sum(nb_level[m] * (ns[m] @ C.T), 1), -1, 1))))), 3)
    gr['ground_residual_stored_deg_median'] = round(float(np.median(DEG(np.arccos(np.clip(
        np.sum(nb_level[m] * ns[m], 1), -1, 1))))), 3)
    # lever arm
    Rt = A[turn, :3, :3] - np.eye(3)
    rhs = tB[turn] @ C.T - tA[turn]
    lever, *_ = np.linalg.lstsq(Rt.reshape(-1, 3), rhs.reshape(-1), rcond=1e-3)
    lev_res = (Rt @ lever - rhs)
    lev0 = np.linalg.norm(rhs, axis=1)
    lev1 = np.linalg.norm(lev_res, axis=1)
    # calibration candidates
    cand, ct = calib_candidates(D.ROOT / s)
    calib = {k: dict(roll_pitch_yaw_deg=np.round(euler_small(R), 3).tolist(),
                     angle_to_C_deg=round(float(DEG(rot_angle(C.T @ R))), 3),
                     angle_to_C_without_yaw_deg=round(float(DEG(rot_angle(
                         from_euler(*euler_small(C)[:2], 0).T @ from_euler(*euler_small(R)[:2], 0)))), 3))
             for k, R in cand.items()}
    # INS attitude against truth attitude (offset and its variation)
    ins = ins_compare(D, s, P)
    # rotation rates: slope of each truth rotation-vector component on the GICP component (all kept pairs); +1 for a
    # rigid mount, -1 for a mirrored axis. Then the same with the truth pitch negated (model "pitch negated")
    rates = dict(stored=rate_slopes(A[ok], B[ok]))
    PF = negate_pitch(P)
    AF = np.linalg.inv(PF[pr[:, 0]]) @ PF[pr[:, 1]]
    rates['pitch_negated'] = rate_slopes(AF[ok], B[ok])
    flip = fit_model(AF, B, ok, C_stored=None)
    out = dict(
        seq=s, convention='C = R_b_s; T_w_s = T_w_b @ C; C = Rz(yaw) Ry(pitch) Rx(roll)',
        procedure=dict(pair_gap=K, pair_step=PAIR_STEP, straight_deg=STRAIGHT_DEG, straight_m=STRAIGHT_M,
                       turn_deg=TURN_DEG, gicp=dict(voxel=0.25, max_corr=1.0), block_s=BLOCK_S,
                       pair_kept='converged, |angle A - angle B| < 0.5 deg, |step A - step B| < 0.2 m'),
        C=C.tolist(), C_roll_pitch_yaw_deg=np.round(rpy, 3).tolist(),
        C_bootstrap_sd_deg=np.round(boot.std(0), 3).tolist(),
        pairs=dict(total=int(len(pr)), kept=int(ok.sum()), straight=int(straight.sum()), turns=int(turn.sum())),
        straight=dict(pitch_deg_median=round(float(np.median(st_pitch)), 3), yaw_deg_median=round(float(np.median(st_yaw)), 3),
                      pitch_deg_p10_p90=np.round(np.percentile(st_pitch, [10, 90]), 3).tolist(),
                      yaw_deg_p10_p90=np.round(np.percentile(st_yaw, [10, 90]), 3).tolist(),
                      truth_elevation_deg_median=round(float(DEG(np.median(np.arcsin(uA[:, 2])))), 3),
                      scan_elevation_deg_median=round(float(DEG(np.median(np.arcsin(uB[:, 2])))), 3),
                      residual_after_C_deg_median=round(float(np.median(res_st)), 3),
                      residual_stored_deg_median=round(float(np.median(DEG(np.arccos(np.clip(np.sum(uA * uB, 1), -1, 1))))), 3),
                      heading_pitch=heading_curve(psi_p[straight], st_pitch),
                      heading_yaw=heading_curve(psi_p[straight], st_yaw)),
        turns=dict(roll_deg_median=round(float(np.median(tu_roll)), 3) if len(tu_roll) else None,
                   pitch_deg_median=round(float(np.median(tu_pitch)), 3) if len(tu_pitch) else None,
                   roll_deg_p10_p90=np.round(np.percentile(tu_roll, [10, 90]), 3).tolist() if len(tu_roll) else None,
                   pitch_deg_p10_p90=np.round(np.percentile(tu_pitch, [10, 90]), 3).tolist() if len(tu_pitch) else None,
                   residual_after_C_deg_median=round(float(np.median(res_tu)), 3) if len(res_tu) else None,
                   residual_stored_deg_median=round(float(np.median(DEG(np.arccos(np.clip(np.sum(aA * aB, 1), -1, 1))))), 3)
                   if len(aA) else None,
                   heading_roll=heading_curve(psi_p[turn], tu_roll), heading_pitch=heading_curve(psi_p[turn], tu_pitch)),
        blocks=blk, ground=gr,
        lever_arm=dict(t_b_s_m=np.round(lever, 3).tolist(), observable='x, y (rotations are about z)',
                       turn_pairs=int(turn.sum()),
                       translation_misfit_m_median_before_after=[round(float(np.median(lev0)), 4), round(float(np.median(lev1)), 4)]
                       if turn.any() else None),
        heading_range_deg=[round(float(DEG(psi_all.min())), 1), round(float(DEG(psi_all.max())), 1)],
        C_flip=flip['C'], C_flip_roll_pitch_yaw_deg=flip['C_roll_pitch_yaw_deg'],
        C_flip_bootstrap_sd_deg=flip['C_bootstrap_sd_deg'],
        calibration=calib, calibration_translations=ct, ins=ins, rate_slopes=rates,
        pitch_negated_model=dict(note='truth rotation R = Rz(yaw) Ry(pitch) Rx(roll) replaced by Rz(yaw) Ry(-pitch) '
                                      'Rx(roll), then a constant C_flip on the right (data.py mode flip)',
                                 **flip))
    OUTDIR.mkdir(parents=True, exist_ok=True)
    f = OUTDIR / f'{s}.json'
    f.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('C_roll_pitch_yaw_deg', 'C_bootstrap_sd_deg', 'pairs')}))
    print(f)


def negate_pitch(P):
    from scipy.spatial.transform import Rotation
    e = Rotation.from_matrix(P[:, :3, :3]).as_euler('ZYX')
    Q = P.copy()
    Q[:, :3, :3] = Rotation.from_euler('ZYX', np.column_stack([e[:, 0], -e[:, 1], e[:, 2]])).as_matrix()
    return Q


def rate_slopes(A, B):
    from scipy.spatial.transform import Rotation
    ra = Rotation.from_matrix(A[:, :3, :3]).as_rotvec(degrees=True)
    rb = Rotation.from_matrix(B[:, :3, :3]).as_rotvec(degrees=True)
    return dict(slope_xyz=[round(float(np.polyfit(rb[:, c], ra[:, c], 1)[0]), 3) for c in range(3)],
                corr_xyz=[round(float(np.corrcoef(ra[:, c], rb[:, c])[0, 1]), 3) for c in range(3)],
                pairs=int(len(A)))


def fit_model(A, B, ok, C_stored=None):
    """The straight / turn Kabsch fit of cmd_estimate on given truth relative motions A (for the model check)."""
    angA = rot_angle(A[:, :3, :3])
    tA, tB = A[:, :3, 3], B[:, :3, 3]
    st = ok & (DEG(angA) < STRAIGHT_DEG) & (np.linalg.norm(tA, axis=1) > STRAIGHT_M)
    tu = ok & (DEG(angA) > TURN_DEG)
    uA = tA[st] / np.linalg.norm(tA[st], axis=1, keepdims=True)
    uB = tB[st] / np.linalg.norm(tB[st], axis=1, keepdims=True)
    aA, aB = rot_axis(A[tu, :3, :3]), rot_axis(B[tu, :3, :3])
    C = kabsch(np.vstack([uA, aA]), np.vstack([uB, aB]))
    sp = DEG(np.arcsin(uB[:, 2]) - np.arcsin(uA[:, 2]))
    tr = DEG(aB[:, 1] - aA[:, 1])
    rng = np.random.default_rng(20261226)
    boot = np.asarray([euler_small(kabsch(np.vstack([uA[i1], aA[i2]]), np.vstack([uB[i1], aB[i2]])))
                       for i1, i2 in ((rng.integers(0, len(uA), len(uA)), rng.integers(0, len(aA), len(aA)))
                                      for _ in range(500))])
    Rt = A[tu, :3, :3] - np.eye(3)
    rhs = tB[tu] @ C.T - tA[tu]
    lever, *_ = np.linalg.lstsq(Rt.reshape(-1, 3), rhs.reshape(-1), rcond=1e-3)
    return dict(C=C.tolist(), C_roll_pitch_yaw_deg=np.round(euler_small(C), 3).tolist(),
                C_bootstrap_sd_deg=np.round(boot.std(0), 3).tolist(),
                straight_pitch_deg_median_sd_p10_p90=[round(float(np.median(sp)), 3), round(float(sp.std()), 3)]
                + np.round(np.percentile(sp, [10, 90]), 3).tolist(),
                turn_roll_deg_median_p10_p90=[round(float(np.median(tr)), 3)] + np.round(np.percentile(tr, [10, 90]), 3).tolist()
                if len(tr) else None,
                residual_after_C_deg_median=dict(
                    straight=round(float(np.median(DEG(np.arccos(np.clip(np.sum(uA * (uB @ C.T), 1), -1, 1))))), 3),
                    turns=round(float(np.median(DEG(np.arccos(np.clip(np.sum(aA * (aB @ C.T), 1), -1, 1))))), 3)
                    if len(aA) else None),
                lever_arm_m=np.round(lever, 3).tolist(),
                lever_misfit_m_median_before_after=[round(float(np.median(np.linalg.norm(rhs, axis=1))), 4),
                                                    round(float(np.median(np.linalg.norm(Rt @ lever - rhs, axis=1))), 4)]
                if tu.any() else None)


def ins_compare(D, s, P):
    """Truth tilt against the INS attitude of Inertial_data/inspva.csv (roll, pitch columns 8, 9), where present."""
    f = D.ROOT / s / 'Inertial_data' / 'inspva.csv'
    if not f.exists():
        return None
    st = np.loadtxt(f, delimiter=',', usecols=0, dtype=np.int64)
    v = np.loadtxt(f, delimiter=',', usecols=range(1, 10), dtype=np.float64)
    from scipy.spatial.transform import Rotation
    stamps = D.frames(s)['stamp']
    k = np.clip(np.searchsorted(st, stamps), 0, len(st) - 1)
    eul = Rotation.from_matrix(P[:, :3, :3]).as_euler('ZYX', degrees=True)   # yaw, pitch, roll of the truth body
    ins_roll, ins_pitch, ins_az = v[k, 6], v[k, 7], v[k, 8]
    out = {}
    for name, x in (('truth_roll', eul[:, 2]), ('truth_pitch', eul[:, 1])):
        out[name] = dict(
            corr_with_ins_roll=round(float(np.corrcoef(x, ins_roll)[0, 1]), 3),
            corr_with_ins_pitch=round(float(np.corrcoef(x, ins_pitch)[0, 1]), 3),
            minus_ins_roll_median=round(float(np.median(x - ins_roll)), 3),
            minus_ins_pitch_median=round(float(np.median(x - ins_pitch)), 3),
            plus_ins_pitch_median=round(float(np.median(x + ins_pitch)), 3),
            plus_ins_roll_median=round(float(np.median(x + ins_roll)), 3),
            fit_on_ins_pitch_slope_offset=np.round(np.polyfit(ins_pitch, x, 1), 3).tolist(),
            fit_on_ins_roll_slope_offset=np.round(np.polyfit(ins_roll, x, 1), 3).tolist())
    out['ins_roll_pitch_median'] = [round(float(np.median(ins_roll)), 3), round(float(np.median(ins_pitch)), 3)]
    out['truth_roll_pitch_median'] = [round(float(np.median(eul[:, 2])), 3), round(float(np.median(eul[:, 1])), 3)]
    out['truth_yaw_minus_ins_enu_yaw_median_deg'] = round(float(np.median(((eul[:, 0] - (90 - ins_az)) + 180) % 360 - 180)), 3)
    return out


# ---------------------------------------------------------------------------------------------------------- check
def load_mode(s):
    f = OUTDIR / f'{s}_mode.json'
    return json.loads(f.read_text()) if f.exists() else None


def cmd_check(a):
    D = Dm.dataset('helipr')
    s = a.seq
    P0 = truth_poses(D, s)
    variants = [('off', P0)]
    m = load_mode(s)
    if m is not None and m.get('outcome') in ('flip', 'correct'):
        variants.append((m['outcome'], Dm.apply_orient(P0, m['outcome'], np.asarray(m['C'], np.float64))))
    out = run_check(D, s, variants, a.pairs_out)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    f = OUTDIR / f'{s}_check.json'
    f.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def run_check(D, s, variants, pairs_out=None):
    """The fixed check (module text) for each (name, poses) of ``variants``; the first must be the stored truth."""
    from scipy.spatial import cKDTree
    P0 = variants[0][1]
    n = len(P0)
    p = P0[:, :3, 3]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q_idx = Dm.keyframes(P0, np.arange(n), 10.0)
    if len(q_idx) > 300:
        q_idx = q_idx[np.linspace(0, len(q_idx) - 1, 300).round().astype(int)]
    kf = Dm.keyframes(P0, np.arange(n), 2.0)
    cache = collections.OrderedDict()

    def scan(i):
        if i not in cache:
            x = voxel(D.scan(s, int(i)).astype(np.float64), 0.2)
            x = x[np.linalg.norm(x, axis=1) < 80]
            f = plane_fit(x, 3.0, 40.0, seed=int(i))
            g = np.abs(x @ f[0] + f[1]) < 0.15 if f is not None else np.zeros(len(x), bool)
            cache[i] = (x, g)
            while len(cache) > 120:
                cache.popitem(last=False)
        return cache[i]

    res = {}
    for name, P in variants:
        share, pairs = [], []
        rbins = [3, 10, 20, 30, 45, 60]
        rdz = [[] for _ in rbins[:-1]]
        for i in q_idx:
            tg = kf[(np.abs(dist[kf] - dist[i]) >= 20) & (np.abs(dist[kf] - dist[i]) <= 60)]
            if len(tg) == 0:
                continue
            xq, gq = scan(i)
            rq = np.linalg.norm(xq, axis=1)
            keep = (rq > 3) & (rq < 60)
            wq = xq @ P[i][:3, :3].T + P[i][:3, 3]
            allt = np.concatenate([scan(j)[0] @ P[j][:3, :3].T + P[j][:3, 3] for j in tg])
            d, _ = cKDTree(allt).query(wq[keep], distance_upper_bound=0.3)
            share.append(float(np.isfinite(d).mean()))
            gsel = keep & gq
            wg, rg = wq[gsel], rq[gsel]
            fwd = P[i][:3, 0].copy()
            fwd[2] = 0
            fwd /= np.linalg.norm(fwd)
            left = np.array([-fwd[1], fwd[0], 0])
            for j in tg:
                xj, gj = scan(j)
                wj = xj[gj] @ P[j][:3, :3].T + P[j][:3, 3]
                if len(wj) < 50 or len(wg) < 50:
                    continue
                tr = cKDTree(wj[:, :2])
                nb = tr.query_ball_point(wg[:, :2], 0.3)
                dz = np.array([wg[k, 2] - np.median(wj[l, 2]) if len(l) else np.nan for k, l in enumerate(nb)])
                m = np.isfinite(dz)
                if m.sum() < 30:
                    continue
                b = P[i][:3, 3] - P[j][:3, 3]
                pairs.append((float(np.median(dz[m])), float(b @ fwd), float(b @ left), float(np.linalg.norm(b[:2]))))
                for k in range(len(rbins) - 1):
                    mm = m & (rg >= rbins[k]) & (rg < rbins[k + 1])
                    if mm.sum():
                        rdz[k].append(float(np.median(np.abs(dz[mm]))))
        pa = np.asarray(pairs).reshape(-1, 4)
        bb = [20, 30, 45, 60]
        if len(pa) < 3 or not share:
            res[name] = dict(queries=len(share), pairs=int(len(pa)), share_within_0p3m_median=None,
                             abs_dz_m_median_by_baseline={}, note='too few queries or pairs')
            continue
        x, *_ = np.linalg.lstsq(np.column_stack([pa[:, 1], pa[:, 2], np.ones(len(pa))]), pa[:, 0], rcond=None)
        res[name] = dict(
            queries=len(share), pairs=int(len(pa)),
            share_within_0p3m_median=round(float(np.median(share)), 4),
            share_within_0p3m_p10=round(float(np.percentile(share, 10)), 4),
            abs_dz_m_median_by_baseline={f'{bb[k]}-{bb[k + 1]}': round(float(np.median(np.abs(
                pa[(pa[:, 3] >= bb[k]) & (pa[:, 3] < bb[k + 1]), 0]))), 3) for k in range(3)
                if ((pa[:, 3] >= bb[k]) & (pa[:, 3] < bb[k + 1])).any()},
            abs_dz_m_median_by_query_range={f'{rbins[k]}-{rbins[k + 1]}': round(float(np.median(rdz[k])), 3)
                                            for k in range(len(rdz)) if rdz[k]},
            tilt_seen_deg=dict(forward=round(float(DEG(np.arctan(x[0]))), 3), left=round(float(DEG(np.arctan(x[1]))), 3),
                               offset_m=round(float(x[2]), 3)))
        if pairs_out:
            np.save(Path(pairs_out) / f'{s}_{name}_pairs.npy', pa)
    return dict(seq=s, variants=[v[0] for v in variants],
                procedure=dict(query_every_m=10, query_max=300, target_window_m=[20, 60], target_keyframes_m=2,
                               voxel=0.2, query_range_m=[3, 60], target_range_m=80, share_radius_m=0.3,
                               ground_band_m=0.15, ground_xy_radius_m=0.3), results=res)


EXPECT = dict(
    rate_slope_xyz='correct file: +1 / +1 / +1; constant offset: +1 / +1 / +1 (a small constant rotation mixes the '
                   'axes by its angle only); mirrored pitch: +1 / -1 / +1',
    elevation_on_grade='correct file: slope 0 (body pitch follows the road, intercept = minus the mount tilt); '
                       'constant offset: slope 0, intercept shifted by the offset; mirrored pitch: slope 2')


def cmd_ratetest(a):
    """Rotation-rate slopes (truth on GICP, pairs i, i + 5 of ``odometry``) and the truth-only slope of the travel
    elevation in the truth body frame on the road grade of the truth path (same pairs, truth step > 2 m)."""
    D = Dm.dataset('helipr')
    s = a.seq
    P = truth_poses(D, s)
    od = odometry(D, s, a.threads)
    pr, B = od['pairs'], od['B']
    A = np.linalg.inv(P[pr[:, 0]]) @ P[pr[:, 1]]
    tA, tB = A[:, :3, 3], B[:, :3, 3]
    ok = od['converged'] & (np.abs(DEG(rot_angle(A[:, :3, :3]) - rot_angle(B[:, :3, :3]))) < 0.5) & \
        (np.abs(np.linalg.norm(tA, axis=1) - np.linalg.norm(tB, axis=1)) < 0.2)
    dw = P[pr[:, 1], :3, 3] - P[pr[:, 0], :3, 3]
    m = np.linalg.norm(dw, axis=1) > 2.0
    if ok.sum() < MIN_VECTORS or m.sum() < MIN_VECTORS:
        out = dict(seq=s, insufficient=True, rate_pairs=int(ok.sum()), elevation_pairs=int(m.sum()), expected=EXPECT)
        OUTDIR.mkdir(parents=True, exist_ok=True)
        (OUTDIR / f'{s}_ratetest.json').write_text(json.dumps(out, indent=1) + '\n')
        print(json.dumps(out))
        return
    rs = rate_slopes(A[ok], B[ok])
    g = DEG(np.arcsin(dw[m, 2] / np.linalg.norm(dw[m], axis=1)))
    e = DEG(np.arcsin(tA[m, 2] / np.linalg.norm(tA[m], axis=1)))
    sl, ic = np.polyfit(g, e, 1)
    out = dict(seq=s, rate_slope_xyz=rs['slope_xyz'], rate_corr_xyz=rs['corr_xyz'], rate_pairs=rs['pairs'],
               elevation_on_grade=dict(slope=round(float(sl), 3), intercept_deg=round(float(ic), 3),
                                       corr=round(float(np.corrcoef(g, e)[0, 1]), 3), pairs=int(m.sum()),
                                       grade_deg_p10_p90=np.round(np.percentile(g, [10, 90]), 3).tolist()),
               expected=EXPECT)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / f'{s}_ratetest.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def cmd_figure(a):
    """Pair height offset against the forward baseline, one series per truth variant (input: check --pairs-out)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lab = {'off': 'stored truth', 'const': 'truth times C', 'flip': 'pitch negated, times C_flip'}
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, mk in (('off', 'o'), ('const', 's'), ('flip', '^')):
        f = Path(a.pairs_in) / f'{a.seq}_{name}_pairs.npy'
        if f.exists():
            pa = np.load(f)
            ax.plot(pa[:, 1], pa[:, 0], mk, ms=3, alpha=0.6, label=lab[name])
    ax.set_xlabel('baseline along the query heading, query minus target (m)')
    ax.set_ylabel('median ground height offset (m)')
    ax.set_title('Ground height offset between scans 20-60 m apart')
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print(a.out)


# ---------------------------------------------------------------------------------------------------------- decide
# The truth-rotation rule in the form of docs/proof/heldout_redteam.md section 5, lines T2-T5 (proposal for the author;
# the chain applies it only with HELDOUT_ROTATION_RULE=on). Limits: the midpoints of the model values (+1 / -1 for a
# rate slope, 0 / 2 for the elevation slope), not fitted to the sample.
RULE = dict(min_pairs=300, min_kept_share=0.5, grade_spread_deg=0.5, boot_draws=2000, boot_block_s=10.0,
            seed=20261226, rate_limit=0.5, elevation_limit=1.0, interval=[2.5, 97.5])


def _slope(x, y):
    x = x - x.mean()
    d = float(x @ x)
    return float(x @ (y - y.mean()) / d) if d > 0 else np.nan


def block_ci(t, cols, fn, rule=RULE):
    """Point value and 95 % interval of fn(rows) by a block bootstrap: blocks of rule['boot_block_s'] seconds of the
    pair time t, as many blocks drawn (with replacement) as the sequence holds, rule['boot_draws'] draws, fixed seed."""
    b = np.floor((t - t.min()) / rule['boot_block_s']).astype(int) if len(t) else np.zeros(0, int)
    ids = np.unique(b)
    members = [np.flatnonzero(b == k) for k in ids]
    rng = np.random.default_rng(rule['seed'])
    v = fn(*(c for c in cols))
    draws = []
    for _ in range(rule['boot_draws']):
        pick = rng.integers(0, len(ids), len(ids))
        ii = np.concatenate([members[k] for k in pick]) if len(ids) else np.zeros(0, int)
        draws.append(fn(*(c[ii] for c in cols)) if len(ii) > 2 else np.nan)
    lo, hi = np.nanpercentile(draws, rule['interval']) if np.isfinite(draws).any() else (np.nan, np.nan)
    return dict(value=round(float(v), 4), ci=[round(float(lo), 4), round(float(hi), 4)], blocks=int(len(ids)))


def rate_numbers(A, B, t, rule=RULE):
    """Rate slopes x, y, z (truth rotation-vector component on the GICP component) with block-bootstrap intervals."""
    ra = rotvec_deg(A[:, :3, :3])
    rb = rotvec_deg(B[:, :3, :3])
    return [block_ci(t, (rb[:, c], ra[:, c]), _slope, rule) for c in range(3)]


def rotvec_deg(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec(degrees=True)


def decide_outcome(n_total, n_kept, stored, flipped, elev, grade_spread, rule=RULE):
    """The rule (T2, T3) on its numbers. stored / flipped: three rate entries of rate_numbers (flipped: the truth with
    the ZYX pitch negated; may be None if not needed); elev: entry of the elevation slope. Returns (outcome, reasons,
    e_used)."""
    L, E = rule['rate_limit'], rule['elevation_limit']
    if n_kept < rule['min_pairs'] or n_kept < rule['min_kept_share'] * max(n_total, 1):
        return 'stop', [f'data rule: {n_kept} kept of {n_total} pairs (need >= {rule["min_pairs"]} and >= '
                        f'{rule["min_kept_share"]:.0%})'], False
    e_used = bool(grade_spread >= rule['grade_spread_deg'])
    lo = [x['ci'][0] for x in stored]
    hi = [x['ci'][1] for x in stored]
    if not all(np.isfinite(lo + hi)):
        return 'stop', ['a rate interval is not finite'], e_used
    if hi[1] < -L and (not e_used or elev['ci'][0] > E):
        if flipped is None:
            return 'stop', ['mirrored, but no flipped slopes given'], e_used
        flo = [x['ci'][0] for x in flipped]
        if all(v > L for v in flo):
            return 'flip', ['pitch interval below -0.5' + (', elevation interval above 1' if e_used else
                            ' (elevation slope not used: grade spread below the limit)'),
                            'after the flip all three intervals above +0.5'], e_used
        return 'stop', ['mirrored, but after the flip not all three intervals above +0.5'], e_used
    if all(v > L for v in lo) and (not e_used or elev['ci'][1] < E):
        return 'correct', ['all three intervals above +0.5' + (', elevation interval below 1' if e_used else
                           ' (elevation slope not used: grade spread below the limit)')], e_used
    return 'stop', ['neither the mirrored nor the correct case holds'], e_used


def check_pass(res_off, res_mode):
    """T5: the decided truth passes if its median share within 0.3 m is not lower and its median |dz| at 45-60 m is
    not higher than with the stored truth."""
    so, sm = res_off.get('share_within_0p3m_median'), res_mode.get('share_within_0p3m_median')
    do, dm = (res_off.get('abs_dz_m_median_by_baseline') or {}).get('45-60'), \
        (res_mode.get('abs_dz_m_median_by_baseline') or {}).get('45-60')
    if None in (so, sm, do, dm):
        return False, 'check numbers missing (too few queries or no pair at 45-60 m)'
    ok = sm >= so and dm <= do
    return ok, f'share {sm} vs stored {so}; |dz| 45-60 m {dm} vs stored {do}'


def cmd_decide(a):
    import hashlib
    import subprocess
    D = Dm.dataset('helipr')
    s = a.seq
    est_f = OUTDIR / f'{s}.json'
    if not est_f.exists():
        raise SystemExit(f'{est_f} missing: run estimate first')
    est = json.loads(est_f.read_text())
    P = truth_poses(D, s)
    t_all = D.times(s) - D.times(s)[0]
    od = odometry(D, s, a.threads)
    pr, B = od['pairs'], od['B']
    A = np.linalg.inv(P[pr[:, 0]]) @ P[pr[:, 1]]
    tA, tB = A[:, :3, 3], B[:, :3, 3]
    ok = od['converged'] & (np.abs(DEG(rot_angle(A[:, :3, :3]) - rot_angle(B[:, :3, :3]))) < 0.5) & \
        (np.abs(np.linalg.norm(tA, axis=1) - np.linalg.norm(tB, axis=1)) < 0.2)
    tp = t_all[pr[:, 0]]
    stored = rate_numbers(A[ok], B[ok], tp[ok]) if ok.sum() > 2 else [dict(value=np.nan, ci=[np.nan, np.nan])] * 3
    PF = Dm.negate_pitch(P[:, :3, :3])
    PFT = P.copy()
    PFT[:, :3, :3] = PF
    AF = np.linalg.inv(PFT[pr[:, 0]]) @ PFT[pr[:, 1]]
    flipped = rate_numbers(AF[ok], B[ok], tp[ok]) if ok.sum() > 2 else None
    dw = P[pr[:, 1], :3, 3] - P[pr[:, 0], :3, 3]
    m = np.linalg.norm(dw, axis=1) > 2.0
    g = DEG(np.arcsin(dw[m, 2] / np.linalg.norm(dw[m], axis=1)))
    e = DEG(np.arcsin(tA[m, 2] / np.linalg.norm(tA[m], axis=1)))
    elev = block_ci(tp[m], (g, e), _slope) if m.sum() > 2 else dict(value=np.nan, ci=[np.nan, np.nan])
    spread = float(np.subtract(*np.percentile(g, [90, 10]))) if m.sum() else 0.0
    outcome, reasons, e_used = decide_outcome(int(len(pr)), int(ok.sum()), stored, flipped, elev, spread)
    provisional = outcome
    out = dict(seq=s, rule=RULE, rule_source='docs/proof/heldout_redteam.md section 5, T2-T5',
               pairs=dict(total=int(len(pr)), kept=int(ok.sum()), kept_share=round(float(ok.mean()), 4) if len(ok) else 0),
               rate_slopes_stored_xyz=stored, rate_slopes_pitch_negated_xyz=flipped,
               elevation_slope=dict(elev, pairs=int(m.sum()), grade_spread_p90_p10_deg=round(spread, 3), used=e_used),
               estimate_file=str(est_f), estimate_sha256=hashlib.sha256(est_f.read_bytes()).hexdigest(),
               provisional_outcome=provisional, reasons=reasons)
    if outcome in ('flip', 'correct'):
        key = 'C_flip_roll_pitch_yaw_deg' if outcome == 'flip' else 'C_roll_pitch_yaw_deg'
    if outcome in ('flip', 'correct') and est.get(key) is None:
        outcome = 'stop'
        reasons = reasons + [f'the estimate file holds no {key} (too few straight or turn pairs)']
    if outcome in ('flip', 'correct'):
        pitch, yaw = float(est[key][1]), float(est[key][2])
        C = Dm.orient_matrix(pitch, yaw)
        out.update(C_source=f'{key}[1], [2] of the estimate file', C_pitch_deg=pitch, C_yaw_deg=yaw, C_roll_deg=0.0,
                   C=C.tolist())
        chk = run_check(D, s, [('off', P), (outcome, Dm.apply_orient(P, outcome, C))])
        passed, why = check_pass(chk['results']['off'], chk['results'][outcome])
        out['check'] = dict(passed=passed, why=why, results=chk['results'], procedure=chk['procedure'])
        if not passed:
            outcome = 'stop'
            reasons = reasons + [f'check (T5) failed: {why}']
            for k in ('C_pitch_deg', 'C_yaw_deg', 'C_roll_deg', 'C'):
                out[f'not_applied_{k}'] = out.pop(k)
    out['outcome'] = outcome
    out['reasons'] = reasons
    out['consequence'] = {'flip': 'loader (HELIPR_ORIENT=rule): ZYX pitch negated, then times C',
                          'correct': 'loader (HELIPR_ORIENT=rule): times C',
                          'stop': 'no rotation changed; the run goes on as protocol version 1 (T6)'}[outcome]
    try:
        out['commit'] = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                       check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out['commit'] = None
    OUTDIR.mkdir(parents=True, exist_ok=True)
    f = OUTDIR / f'{s}_mode.json'
    if f.exists():
        raise SystemExit(f'{f} exists: a decision is written once')
    f.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(s, 'outcome', outcome, flush=True)
    print(f)


from heldout_loader import town_guard  # noqa: E402  (one guard for every script that reads a sequence)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('estimate')
    e.add_argument('--seq', required=True)
    e.add_argument('--threads', type=int, default=8)
    c = sub.add_parser('check')
    c.add_argument('--seq', required=True)
    c.add_argument('--pairs-out', default=None, help='folder for the per-pair dz arrays (figure input)')
    r = sub.add_parser('ratetest')
    r.add_argument('--seq', required=True)
    r.add_argument('--threads', type=int, default=8)
    g = sub.add_parser('figure')
    g.add_argument('--seq', required=True)
    g.add_argument('--pairs-in', required=True)
    g.add_argument('--out', required=True)
    d = sub.add_parser('decide')
    d.add_argument('--seq', required=True)
    d.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    if a.cmd != 'figure':
        town_guard(a.seq)
    {'estimate': cmd_estimate, 'check': cmd_check, 'ratetest': cmd_ratetest, 'figure': cmd_figure,
     'decide': cmd_decide}[a.cmd](a)


if __name__ == '__main__':
    main()
