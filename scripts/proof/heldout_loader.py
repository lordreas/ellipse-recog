"""Loader and truth-format checks of the HeLiPR held-out test (docs/proof/heldout_protocol.md sections 4, 5, 8;
results: docs/proof/heldout_loader.md). Sensor data and truth only; no method runs here, no answer is read.

  heldout_loader.py check --seq sample_Roundabout01     every check of one sequence; JSON to stdout and to
                                                        OUT/helipr_xs/loader_check/<seq>.json
  heldout_loader.py gate --seq <name>                    pass rule of the check on a sequence (red-team finding 23):
                                                        exit 2 if it fails; JSON <seq>_gate.json beside the check
  heldout_loader.py globalcheck --seqs Town01,Town02     protocol section 5.2: one rigid transform local -> global per
                                                        sequence, the same for both sequences (needs global_Ouster_gt.txt)

Checks of ``check``:
  format   points per scan, rings, points at (0, 0, 0), per-point time span, range and height statistics, file size rule
  stamps   scans against truth stamps: equal stamps, interpolated, dropped (> 50 ms outside), largest truth gap
  frame    protocol 5.1 (the reader check of nclt_diagnosis.md 1a): scan i at its truth pose against the scans
           i - 10 .. i + 10 (i left out) joined with their truth poses; share of points within 0.3 m at the truth, with
           the scan turned by 90 deg, mirrored (y -> -y), and with the pose composed with the IMU-Ouster extrinsic of the
           calibration file (is the truth already the Ouster pose?)
  motion   units and axes: truth speed (m/s), the direction of travel in the sensor frame (forward = +x?), truth step
           against scan-to-scan GICP step (scale)
  tilt     roll and pitch of the Ouster frame in the truth (world z up assumed); mode of the point heights 3-15 m
           around the sensor (not always the ground)
  keys     keyframes every 2 m (map rule) and queries every 1 m (data.keyframes): counts and spacing
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402

NB = 10            # neighbouring scans on each side in the frame check
FRAME_R = 0.3


def read_matrix(path: Path, name: str):
    """Rotation (3 x 3) and translation (3,) of one block of a HeLiPR calibration file (text only, no code)."""
    txt = path.read_text()
    i = txt.find(name)
    if i < 0:
        raise KeyError(name)
    block = txt[i:]
    rs = block[block.index('Rotation'):block.index('Translation')]
    ts = block[block.index('Translation'):]
    ts = ts[:ts.index(']') + 1]
    num = r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?'
    R = np.array([float(x) for x in re.findall(num, rs)][:9]).reshape(3, 3)
    t = np.array([float(x) for x in re.findall(num, ts)][:3])
    return R, t


def voxel(p, v):
    k = np.floor(p / v).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return p[np.sort(i)]


def check_format(D, s, idx):
    out = dict(points=[], rings=set(), zero=0, t_max_ms=[], monotone_t=0, range_pct=[], z_pct=[], cols_per_ring=[],
               elev_ring0=[], elev_ring127=[], within_1m=0)
    for i in idx:
        a = D.raw(s, int(i))
        p = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
        r = np.linalg.norm(p, axis=1)
        out['points'].append(len(a))
        out['rings'].update(np.unique(a['ring']).tolist())
        out['zero'] += int((r == 0).sum())
        out['within_1m'] += int(((r > 0) & (r <= 1.0)).sum())
        out['t_max_ms'].append(float(a['t'].max()) / 1e6)
        out['monotone_t'] += int((np.diff(a['t'].astype(np.int64)) >= 0).all())
        out['range_pct'].append(np.percentile(r[r > 1], [1, 50, 99, 100]))
        out['z_pct'].append(np.percentile(p[r > 1, 2], [1, 50, 99]))
        out['cols_per_ring'].append(int(np.bincount(a['ring']).max()))
        el = np.degrees(np.arctan2(p[:, 2], np.linalg.norm(p[:, :2], axis=1)))
        ok = r > 2
        out['elev_ring0'].append(float(np.median(el[ok & (a['ring'] == 0)])))
        out['elev_ring127'].append(float(np.median(el[ok & (a['ring'] == a['ring'].max())])))
    return dict(scans_read=len(idx), points_min_median_max=[min(out['points']), int(np.median(out['points'])),
                                                             max(out['points'])],
                rings=len(out['rings']), ring_min_max=[min(out['rings']), max(out['rings'])],
                points_at_zero=out['zero'], points_within_1m=out['within_1m'],
                most_points_per_ring=int(np.max(out['cols_per_ring'])),
                per_point_t_max_ms_min_max=[min(out['t_max_ms']), max(out['t_max_ms'])],
                scans_with_monotone_t=out['monotone_t'],
                range_m_p1_p50_p99_max=np.median(out['range_pct'], 0).round(2).tolist(),
                z_m_p1_p50_p99=np.median(out['z_pct'], 0).round(2).tolist(),
                elevation_deg_ring0_last=[round(float(np.median(out['elev_ring0'])), 2),
                                          round(float(np.median(out['elev_ring127'])), 2)])


def check_stamps(D, s):
    f = D.frames(s)
    gt = np.loadtxt(D.ROOT / s / D.TRUTH, usecols=0, dtype=np.int64, ndmin=1)
    st = f['stamp']
    dgt = np.diff(np.sort(gt))
    dst = np.diff(st)
    return dict(scan_files=int(f['n_files']), files_bad_size=int(f['n_bad_size']), truth_rows=int(len(gt)),
                truth_rows_unique=int(len(np.unique(gt))), scans_with_truth=int(len(st)),
                scans_equal_stamp=int(f['same'].sum()), scans_interpolated=int((~f['same']).sum()),
                scans_dropped_outside=int(f['n_outside']),
                truth_stamps_without_scan=int((~np.isin(gt, st)).sum()),
                truth_gap_ms_median_max=[float(np.median(dgt) / 1e6), float(dgt.max() / 1e6)],
                scan_gap_ms_min_median_max=[float(dst.min() / 1e6), float(np.median(dst) / 1e6), float(dst.max() / 1e6)],
                time_span_s=float((st[-1] - st[0]) / 1e9))


def check_frame(D, s, idx, X_io):
    """Share of the points of scan i within FRAME_R of the joined neighbours, all placed with the truth."""
    from scipy.spatial import cKDTree
    P = D.poses(s)
    n = D.n(s)
    Rz = np.eye(4)
    Rz[:2, :2] = [[0, -1], [1, 0]]
    M = np.diag([1.0, -1.0, 1.0, 1.0])
    forms = {'truth': np.eye(4), 'turned_90deg': Rz, 'mirrored_y': M}
    res = {k: [] for k in list(forms) + ['truth_times_imu_ouster', 'truth_times_inverse']}
    for i in idx:
        i = int(i)
        nb = [j for j in range(max(0, i - NB), min(n, i + NB + 1)) if j != i]
        tgt = np.concatenate([voxel(D.scan(s, j).astype(np.float64), 0.2) @ P[j][:3, :3].T + P[j][:3, 3] for j in nb])
        tree = cKDTree(tgt)
        q = voxel(D.scan(s, i).astype(np.float64), 0.2)
        q = q[np.linalg.norm(q, axis=1) < 60]

        def share(Ti, Tq=None):
            # Tq: the same extrinsic applied to the neighbours as well (consistent hypothesis)
            if Tq is not None:
                tg = np.concatenate([voxel(D.scan(s, j).astype(np.float64), 0.2) @ (P[j] @ Tq)[:3, :3].T
                                     + (P[j] @ Tq)[:3, 3] for j in nb])
                tr = cKDTree(tg)
            else:
                tr = tree
            x = q @ Ti[:3, :3].T + Ti[:3, 3]
            d, _ = tr.query(x, distance_upper_bound=FRAME_R)
            return float(np.isfinite(d).mean())
        for k, F in forms.items():
            res[k].append(share(P[i] @ F))
        res['truth_times_imu_ouster'].append(share(P[i] @ X_io, X_io))
        Xi = np.linalg.inv(X_io)
        res['truth_times_inverse'].append(share(P[i] @ Xi, Xi))
    return {k: dict(median=round(float(np.median(v)), 4), min=round(float(np.min(v)), 4)) for k, v in res.items()} | \
        dict(scans=len(idx), neighbours_each_side=NB, radius_m=FRAME_R)


def check_motion(D, s):
    import small_gicp
    P = D.poses(s)
    t = D.times(s)
    dp = P[1:, :3, 3] - P[:-1, :3, 3]
    v = np.linalg.norm(dp, axis=1) / np.diff(t)
    # travel direction in the sensor frame of the earlier scan (moving parts only)
    loc = np.einsum('nji,nj->ni', P[:-1, :3, :3], dp)
    mv = np.linalg.norm(dp, axis=1) > 0.2
    u = loc[mv] / np.linalg.norm(loc[mv], axis=1, keepdims=True)
    # truth step against scan-to-scan GICP (sensor data only; scale and axes)
    n = D.n(s)
    pairs = np.linspace(1, n - 1, 30).astype(int)
    rt, rg, ang = [], [], []
    for j in pairs:
        a = D.scan(s, int(j - 1)).astype(np.float64)
        b = D.scan(s, int(j)).astype(np.float64)
        r = small_gicp.align(a, b, downsampling_resolution=0.25, max_correspondence_distance=1.0, num_threads=4)
        Tg = np.asarray(r.T_target_source)                 # T_{j-1 <- j}
        Tt = np.linalg.inv(P[j - 1]) @ P[j]
        if np.linalg.norm(Tt[:3, 3]) < 0.3:
            continue
        rt.append(np.linalg.norm(Tt[:3, 3]))
        rg.append(np.linalg.norm(Tg[:3, 3]))
        c = np.dot(Tt[:3, 3], Tg[:3, 3]) / (np.linalg.norm(Tt[:3, 3]) * np.linalg.norm(Tg[:3, 3]))
        ang.append(float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    rt, rg = np.asarray(rt), np.asarray(rg)
    return dict(speed_mps_median_max=[round(float(np.median(v)), 2), round(float(v.max()), 2)],
                path_m=round(float(np.linalg.norm(dp, axis=1).sum()), 1),
                travel_dir_in_sensor_median_xyz=np.median(u, 0).round(3).tolist() if len(u) else None,
                gicp_pairs=int(len(rt)),
                step_ratio_gicp_over_truth_median=round(float(np.median(rg / rt)), 4) if len(rt) else None,
                step_diff_m_median_max=[round(float(np.median(np.abs(rg - rt))), 3), round(float(np.abs(rg - rt).max()), 3)]
                if len(rt) else None,
                step_angle_deg_median_max=[round(float(np.median(ang)), 2), round(float(np.max(ang)), 2)] if ang else None)


def check_tilt(D, s, idx):
    from scipy.spatial.transform import Rotation
    P = D.poses(s)
    z = P[:, :3, 2]                                   # sensor z in the world
    tilt = np.degrees(np.arccos(np.clip(z[:, 2], -1, 1)))
    eul = Rotation.from_matrix(P[:, :3, :3]).as_euler('ZYX', degrees=True)   # yaw, pitch, roll
    gz = []
    for i in idx:
        p = D.scan(s, int(i)).astype(np.float64)
        w = p @ P[i][:3, :3].T                        # sensor-centred, world axes
        near = w[(np.linalg.norm(w[:, :2], axis=1) > 3) & (np.linalg.norm(w[:, :2], axis=1) < 15)]
        h = np.histogram(near[:, 2], bins=np.arange(-4, 2, 0.05))
        gz.append(float(h[1][np.argmax(h[0])] + 0.025))
    return dict(tilt_deg_median_p95_max=np.percentile(tilt, [50, 95, 100]).round(2).tolist(),
                roll_deg_median=round(float(np.median(eul[:, 2])), 2), pitch_deg_median=round(float(np.median(eul[:, 1])), 2),
                height_mode_m_median_3_15m=round(float(np.median(gz)), 2),
                truth_z_m_min_max=[round(float(P[:, 2, 3].min()), 2), round(float(P[:, 2, 3].max()), 2)])


def check_keys(D, s):
    out = {}
    P = D.poses(s)
    for step in (2.0, 1.0):
        k = Dm.keyframes(P, np.arange(D.n(s)), step)
        gaps = np.linalg.norm(np.diff(P[k, :3, 3], axis=0), axis=1)
        out[f'step_{step:g}m'] = dict(count=int(len(k)), spacing_m_min_median_max=[
            round(float(gaps.min()), 3), round(float(np.median(gaps)), 3), round(float(gaps.max()), 3)] if len(gaps) else None)
    out['sampled_equals_keyframes_1m'] = bool(np.array_equal(D.sampled(s), Dm.keyframes(P, np.arange(D.n(s)), 1.0)))
    return out


# Pass rule of the loader check (red-team finding 23), from the sample values (heldout_loader.md section 3) with the
# margins stated here: frame check share at the truth >= 0.75 (sample 0.986; the 2-5 m drop of traffic and parked
# cars allowed) and >= the larger alternative + 0.34 (half the sample separation 0.986 - 0.302); 128 rings; per-point
# time below 110 ms (sample 99.9: one 10 Hz sweep); no file of a wrong size; no repeated truth stamp; largest truth
# gap <= 200 ms (two scan periods; sample 100.3); scans dropped outside the truth span <= 5 % of the files (sample 0).
GATE = dict(truth_share_min=0.75, separation_min=0.34, rings=128, t_max_ms=110.0, truth_gap_max_ms=200.0,
            dropped_share_max=0.05)


def gate_faults(rep, g=GATE):
    f = []
    fr, st, fo = rep['frame'], rep['stamps'], rep['format']
    alt = max(fr['turned_90deg']['median'], fr['mirrored_y']['median'])
    if not fr['truth']['median'] >= g['truth_share_min']:
        f.append(f"frame share at the truth {fr['truth']['median']} < {g['truth_share_min']}")
    if not fr['truth']['median'] >= alt + g['separation_min']:
        f.append(f"frame share at the truth {fr['truth']['median']} < alternative {alt} + {g['separation_min']}")
    if fo['rings'] != g['rings']:
        f.append(f"rings {fo['rings']} != {g['rings']}")
    if not max(fo['per_point_t_max_ms_min_max']) < g['t_max_ms']:
        f.append(f"per-point time up to {max(fo['per_point_t_max_ms_min_max'])} ms")
    if st['files_bad_size']:
        f.append(f"{st['files_bad_size']} scan files of a wrong size")
    if st['truth_rows_unique'] != st['truth_rows']:
        f.append('repeated truth stamps')
    if not st['truth_gap_ms_median_max'][1] <= g['truth_gap_max_ms']:
        f.append(f"truth gap {st['truth_gap_ms_median_max'][1]} ms")
    if st['scans_dropped_outside'] > g['dropped_share_max'] * st['scan_files']:
        f.append(f"{st['scans_dropped_outside']} of {st['scan_files']} scans outside the truth span")
    return f


def cmd_gate(a):
    d = Dm.OUT / 'helipr_xs' / 'loader_check'
    rep = json.loads((d / f'{a.seq}.json').read_text())
    f = gate_faults(rep)
    (d / f'{a.seq}_gate.json').write_text(json.dumps(dict(seq=a.seq, rule=GATE, passed=not f, faults=f), indent=1))
    print(a.seq, 'loader gate', 'passed' if not f else 'FAILED: ' + '; '.join(f), flush=True)
    if f:
        raise SystemExit(2)


def town_guard(seq):
    """Every sequence but the sample (sample_*) is read only inside scripts/proof/heldout_chain.sh, after its record
    step: HELDOUT_RECORD names the run record, which must hold the SHA-256 of the sequence's truth file as it is now."""
    if seq.startswith('sample_'):
        return
    import hashlib
    rec = os.environ.get('HELDOUT_RECORD')
    if not rec or not Path(rec).is_file():
        sys.exit(f'{seq}: read only inside scripts/proof/heldout_chain.sh after its record step (HELDOUT_RECORD unset)')
    f = Dm.Helipr.ROOT / seq / Dm.Helipr.TRUTH
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    if not any(ln.startswith('sha256 ') and h in ln and str(f) in ln for ln in Path(rec).read_text().splitlines()):
        sys.exit(f'{seq}: the run record {rec} does not hold the SHA-256 of {f}')


def cmd_check(a):
    town_guard(a.seq)
    D = Dm.dataset('helipr')
    s = a.seq
    n = D.n(s)
    idx = np.linspace(NB, n - 1 - NB, 15).astype(int)
    R, t = read_matrix(D.ROOT / s / 'Calibration' / 'IMU_Ouster_extrinsic.txt', 'IMU - Ouster')
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, t
    rep = dict(seq=s, root=str(D.ROOT), scans=n)
    rep['format'] = check_format(D, s, np.linspace(0, n - 1, 25).astype(int))
    rep['stamps'] = check_stamps(D, s)
    rep['frame'] = check_frame(D, s, idx, X)
    rep['imu_ouster_extrinsic'] = dict(rotation_angle_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2,
                                                                                                    -1, 1)))), 3),
                                       translation_m=t.tolist())
    rep['motion'] = check_motion(D, s)
    rep['tilt'] = check_tilt(D, s, idx)
    rep['keys'] = check_keys(D, s)
    gl = D.ROOT / s / 'LiDAR_GT' / 'global_Ouster_gt.txt'
    rep['global_truth_file'] = gl.exists()
    txt = json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(txt)
    out = Dm.OUT / 'helipr_xs' / 'loader_check' / f'{s}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)


def cmd_globalcheck(a):
    """Section 5.2: rigid transform (Kabsch) from the local to the global truth positions per sequence; residuals; the
    transform of the first sequence applied to the others."""
    D = Dm.dataset('helipr')
    res, Ts = {}, {}
    for s in a.seqs.split(','):
        gl = np.loadtxt(D.ROOT / s / 'LiDAR_GT' / 'global_Ouster_gt.txt', usecols=(0,), dtype=np.int64)
        G = np.loadtxt(D.ROOT / s / 'LiDAR_GT' / 'global_Ouster_gt.txt', usecols=(1, 2, 3))
        lo = np.loadtxt(D.ROOT / s / D.TRUTH, usecols=(0,), dtype=np.int64)
        L_ = np.loadtxt(D.ROOT / s / D.TRUTH, usecols=(1, 2, 3))
        common, il, ig = np.intersect1d(lo, gl, return_indices=True)
        A, B = L_[il], G[ig]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ S @ U.T
        t = cb - R @ ca
        Ts[s] = (R, t)
        r = np.linalg.norm(A @ R.T + t - B, axis=1)
        res[s] = dict(rows=int(len(common)), residual_m_median_max=[float(np.median(r)), float(r.max())],
                      yaw_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), t=t.tolist())
    first = next(iter(Ts))
    for s in Ts:
        if s == first:
            continue
        dR = Ts[first][0].T @ Ts[s][0]
        res[f'{s}_vs_{first}'] = dict(rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))),
                                      dt_m=float(np.linalg.norm(Ts[first][1] - Ts[s][1])))
    txt = json.dumps(res, indent=1)
    print(txt)
    out = Dm.OUT / 'helipr_xs' / 'loader_check' / 'global_local.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('check')
    c.add_argument('--seq', required=True)
    c.add_argument('--chain', action='store_true', help='(kept for old command lines; the guard is HELDOUT_RECORD)')
    t = sp.add_parser('gate')
    t.add_argument('--seq', required=True)
    g = sp.add_parser('globalcheck')
    g.add_argument('--seqs', required=True)
    a = ap.parse_args()
    if a.cmd == 'globalcheck':
        for s_ in a.seqs.split(','):
            town_guard(s_)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    {'check': cmd_check, 'gate': cmd_gate, 'globalcheck': cmd_globalcheck}[a.cmd](a)


if __name__ == '__main__':
    main()
