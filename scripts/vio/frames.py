"""Step 2: ground truth between sequences.

For every sequence with an export: rigid fit T_WG of the estimated final trajectory (OKVIS world W) to the
ground truth (frame G) at the state times; residual (RMSE, max) and tilt of the fit.

Check that the sequences of one room share G: landmarks of sequence a and b moved into G with their own fit;
share of b's landmarks with an a landmark within 0.05 / 0.1 / 0.2 m, against the same share after a random
rigid displacement of b (yaw uniform, offset 0.5-2 m). A gated ICP of b onto a from the identity reports the
residual frame offset. For V1 / V2 also the distance of the landmarks to the Leica scan of the room
(``pointcloud0/data.ply``, frame G per the dataset).

Usage: env -u PYTHONPATH uv run python scripts/vio/frames.py [--source standin|okvis|auto]
Output: data/work/demos/euroc/frames/<source>.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402


def fit_world(ex: dict, seq: str, body_offset: bool = True) -> dict:
    """T_WG with p_W = T_WG p_G, and the constant offset T_off of the estimated body frame relative to the
    ground-truth body frame: T_WS_est(t) ~ T_WG @ T_GS_gt(t) @ T_off. Fit on the final trajectory (every frame)
    against the interpolated ground truth: T_WG by Kabsch on positions only; then, with T_WG fixed, the
    rotation offset as the mean of R_gt^T R_WG^T R_est and the lever arm by linear least squares.
    (A joint fit of T_WG with the lever arm moved the landmarks of V1_01 from 2.2 cm to 4.9 cm median distance
    to the Leica scan of the room, so T_WG stays the positions-only fit.) ``body_offset=False``: T_off = I."""
    from scipy.spatial.transform import Rotation as Rot
    gt_t, gt_T = E.load_gt(seq)
    t, T = ex['traj_t'], ex['traj_T']
    G = E.interp_poses(gt_t, gt_T, t)
    ok = np.isfinite(G[:, 0, 0])
    G, T = G[ok], T[ok]
    pg, pe, Rgt = G[:, :3, 3], T[:, :3, 3], G[:, :3, :3]
    T_off = np.eye(4)
    T_WG = E.rigid_fit(pg, pe)
    if body_offset:
        R_WG = T_WG[:3, :3]
        off = np.einsum('kji,kjl->kil', np.einsum('ij,kjl->kil', R_WG, Rgt), T[:, :3, :3])
        T_off[:3, :3] = Rot.from_matrix(off).mean().as_matrix()
        A = np.einsum('ij,kjl->kil', R_WG, Rgt).reshape(-1, 3)
        b = (pe - pg @ R_WG.T - T_WG[:3, 3]).reshape(-1)
        T_off[:3, 3] = np.linalg.lstsq(A, b, rcond=None)[0]
    P = np.einsum('ij,kjl,lm->kim', T_WG, G, T_off)
    res = np.linalg.norm(P[:, :3, 3] - pe, axis=1)
    rel = np.einsum('kji,kjl->kil', T[:, :3, :3], P[:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    tilt = np.degrees(np.arccos(np.clip(T_WG[2, 2], -1, 1)))
    return dict(T_WG=T_WG, T_off=T_off, n=int(ok.sum()), rmse=float(np.sqrt((res ** 2).mean())), max=float(res.max()),
                median=float(np.median(res)), rot_median_deg=float(np.median(ang)), rot_max_deg=float(ang.max()),
                tilt_deg=float(tilt), off_rot_deg=E.rot_angle_deg(T_off[:3, :3]),
                off_t_m=float(np.linalg.norm(T_off[:3, 3])))


def landmarks_G(ex: dict, T_WG: np.ndarray, min_obs: int = 5, max_sd: float = 0.5) -> np.ndarray:
    keep = (E.obs_count(ex) >= min_obs) & (E.largest_sd(ex['lm_cov']) <= max_sd)
    return E.apply(E.inv(T_WG), ex['lm_x'][keep])


def share_within(a: np.ndarray, b: np.ndarray, radii) -> list[float]:
    tree = cKDTree(a)
    d, _ = tree.query(b)
    return [float((d <= r).mean()) for r in radii]


def random_moves(b: np.ndarray, k: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    c = b.mean(0)
    for _ in range(k):
        y = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        off = rng.normal(size=3)
        off = off / np.linalg.norm(off) * rng.uniform(0.5, 2.0)
        yield (b - c) @ R.T + c + off


def gated_icp(a: np.ndarray, b: np.ndarray, radii=(0.3, 0.2, 0.1, 0.05, 0.05)) -> np.ndarray:
    """Rigid T with a ~ T b, from the identity, gated nearest neighbours."""
    tree = cKDTree(a)
    T = np.eye(4)
    for r in radii:
        p = E.apply(T, b)
        d, j = tree.query(p, distance_upper_bound=r)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            break
        T = E.rigid_fit(b[ok], a[j[ok]])
    return T


def load_ply(path: Path, step: int = 4) -> np.ndarray:
    with open(path) as f:
        n = 0
        while True:
            line = f.readline()
            if line.startswith('element vertex'):
                n = int(line.split()[-1])
            if line.startswith('end_header'):
                break
        a = np.loadtxt(f, usecols=(0, 1, 2), max_rows=n)
    return a[::step]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='auto')
    ap.add_argument('--min-obs', type=int, default=5)
    args = ap.parse_args()
    radii = (0.05, 0.1, 0.2)
    seqs = [s for s in E.SEQS if (E.okvis_dir(s) / 'landmarks.csv').exists() or list(E.standin_dir(s).glob('*final_map.g2o'))]
    if args.source != 'auto':
        seqs = [s for s in seqs if (args.source == 'standin' and list(E.standin_dir(s).glob('*final_map.g2o')))
                or (args.source == 'okvis' and (E.okvis_dir(s) / 'landmarks.csv').exists())]
    fits, lms, out = {}, {}, dict(source=args.source, min_obs=args.min_obs, radii=radii, fits={}, pairs=[], scan={})
    for s in seqs:
        ex = E.load_export(s, args.source)
        f = fit_world(ex, s)
        fits[s] = f
        lms[s] = landmarks_G(ex, f['T_WG'], args.min_obs)
        out['fits'][s] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
        out['fits'][s]['landmarks'] = len(lms[s])
        out['fits'][s]['source'] = ex['source']
        print(f"{s}: {ex['source']}, fit residual RMSE {f['rmse']:.3f} m (median {f['median']:.3f}, max {f['max']:.3f}), "
              f"rotation median {f['rot_median_deg']:.2f} deg (max {f['rot_max_deg']:.2f}), body offset "
              f"{f['off_rot_deg']:.2f} deg / {f['off_t_m']:.3f} m, tilt {f['tilt_deg']:.2f} deg, {len(lms[s])} landmarks",
              flush=True)
    for a, b in itertools.permutations(seqs, 2):
        if E.room(a) != E.room(b):
            continue
        same = share_within(lms[a], lms[b], radii)
        chance = np.array([share_within(lms[a], m, radii) for m in random_moves(lms[b], 20)])
        T = gated_icp(lms[a], lms[b])
        row = dict(map=a, other=b, share=same, chance_mean=chance.mean(0).tolist(), chance_max=chance.max(0).tolist(),
                   icp_offset_m=float(np.linalg.norm(T[:3, 3])), icp_rot_deg=E.rot_angle_deg(T[:3, :3]))
        out['pairs'].append(row)
        print(f"{b} in {a}: share within {radii} m = {np.round(same, 3).tolist()}, chance mean "
              f"{np.round(row['chance_mean'], 3).tolist()} max {np.round(row['chance_max'], 3).tolist()}; "
              f"gated ICP offset {row['icp_offset_m']:.3f} m / {row['icp_rot_deg']:.2f} deg", flush=True)
    scans = {}
    for s in seqs:
        ply = E.DATA / s / 'mav0' / 'pointcloud0' / 'data.ply'
        if not ply.exists():
            continue
        r = E.room(s)
        if r not in scans:
            scans[r] = cKDTree(load_ply(ply))
        d, _ = scans[r].query(lms[s])
        dc = np.concatenate([scans[r].query(m)[0] for m in random_moves(lms[s], 5)])
        out['scan'][s] = dict(median=float(np.median(d)), within_5cm=float((d <= 0.05).mean()),
                              chance_median=float(np.median(dc)), chance_within_5cm=float((dc <= 0.05).mean()))
        print(f"{s}: landmark to room scan median {np.median(d):.3f} m, within 5 cm {(d <= 0.05).mean():.3f} "
              f"(moved: median {np.median(dc):.3f} m, within 5 cm {(dc <= 0.05).mean():.3f})", flush=True)
    dst = E.WORK / 'frames' / f'{args.source}.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print('wrote', dst)


if __name__ == '__main__':
    main()
