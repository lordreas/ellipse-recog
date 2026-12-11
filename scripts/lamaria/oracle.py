"""ORACLE found-again share per evaluation unit (reads the pseudo ground truth; no method reads these numbers).

  oracle.py [unit ...]          (default: every built unit with positives)

Extension of found_again.py to the units of units.py (within a run and across runs), with the protocol's map:
- query landmarks of query i: the snapshot of its keyframe, landmarks last seen within 10 s and observed by at least
  3 keyframes ("kf3"), positions as estimated at t_i;
- map landmarks: within a run every landmark last seen at least 60 s before t_i, across runs every landmark of the
  map run; observed by at least 3 keyframes (last causal record) and at their last causal estimate;
- true mapping of the query into the map frame through the nearest reference j (truth):
  p_map = T_WS^map(t_j) T_rel T_WS^q(t_i)^-1 p,   T_rel = T_GS^map(t_j)^-1 T_GS^q(t_i),
  translation of T_rel in map units (times the local scale s_map of the map run: median chord ratio OKVIS / truth
  over 10 s). Two forms: "exact" also scales the query's offsets by s_map / s_q (the scale a metric method cannot
  know; ORACLE diagnosis); "rigid" keeps the query offsets as estimated (what a metric method can reach). Within a
  run both forms are the same.
- found again = a map landmark within r (0.2 / 0.5 / 1.0 m of the truth, times s_map); controls: "shifted" (the
  query moved 1 m sideways and turned 10 deg about the vertical), "chance" (the reference replaced by a random map
  keyframe at least 30 m from it, with the same rule of the past).
- ranges in metres of the truth from the device; groups kf3, kf3 within 5 m, kf3 beyond 5 m.
- bound: share of the positives with at least 10 (20) kf3 landmarks found again within 0.2 m (0.5 m) at the true pose
  ("exact" form), against the same share at the chance pose.

Output: data/work/demos/lamaria/oracle/<unit>.json (summary) and <unit>.csv (one row per positive query).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import prep as P  # noqa: E402
import units as U  # noqa: E402

RADII = (0.2, 0.5, 1.0)
WINDOW_S = 10.0
MIN_KF = 3
RANGES = ((0, 5), (5, 10), (10, 20), (20, 999))


def run_scale(R: dict) -> float:
    ok = R['truth']
    s, _ = C.chord_scale(R['T_WS'][ok, :3, 3], R['T_GS'][ok, :3, 3], R['t_ns'][ok] * 1e-9, 10.0)
    return float(s)


def load_prep(seq: str):
    d = P.out_dir(seq)
    return dict(np.load(d / 'landmarks.npz')), dict(np.load(d / 'snaps.npz'))


def query_rows(sn: dict, k_sel: int, t_ns: int):
    a, b = sn['ptr'][k_sel], sn['ptr'][k_sel + 1]
    m = (sn['n_kf'][a:b] >= MIN_KF) & (sn['last_obs_t'][a:b] >= t_ns - WINDOW_S * 1e9)
    return sn['x'][a:b][m]


def shares(tree: cKDTree, q: np.ndarray, radii) -> tuple[dict, np.ndarray]:
    d, _ = tree.query(q) if len(q) else (np.zeros(0), None)
    return {r: float((d <= rr).mean()) if len(q) else np.nan for r, rr in radii}, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('units', nargs='*')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--radii', default=None, help='diagnosis: other radii, e.g. 0.05,0.1,0.2 (output name gets --tag)')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    global RADII
    if a.radii:
        RADII = tuple(float(v) for v in a.radii.split(','))
    names = a.units or [p.stem for p in sorted(C.UNITS.glob('*.json'))]
    out = C.LAM / ('oracle' if C.STATE == 'log' else f'oracle_{C.STATE}')
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        u = U.load(name)
        info = u['info']
        if info['kind'] == 'control' or not u['positive'].any():
            continue
        Q, M = U.run(info['query']), U.run(info['map'])
        s_q, s_m = run_scale(Q), run_scale(M)
        _, snq = load_prep(info['query'])
        lmm, _ = load_prep(info['map'])
        stable = lmm['n_kf'] >= MIN_KF
        order = np.argsort(lmm['last_obs_t'][stable], kind='stable')
        mx, mt = lmm['x'][stable][order], lmm['last_obs_t'][stable][order]
        within = info['kind'] == 'within'
        tree_all = None if within else cKDTree(mx)
        sel_index = {int(k): i for i, k in enumerate(snq['kf'])}
        radii = [(r, r * s_m) for r in RADII]
        rng = np.random.default_rng(a.seed)
        rows = []
        mk_truth = np.flatnonzero(M['truth'])
        for i in np.flatnonzero(u['positive']):
            k = int(u['q_kf'][i])
            t_i = int(Q['t_ns'][k])
            p = query_rows(snq, sel_index[k], t_i)
            if len(p) < 5:
                continue
            refs = u['ref'][u['ref_ptr'][i]:u['ref_ptr'][i + 1]]
            j = int(refs[np.argmin(np.linalg.norm(M['T_GS'][refs, :3, 3] - Q['T_GS'][k, :3, 3], axis=1))])
            if within:
                n_old = int(np.searchsorted(mt, t_i - U.GAP_S * 1e9, side='right'))
                if n_old < 10:
                    continue
                tree = cKDTree(mx[:n_old])
            else:
                n_old, tree = len(mx), tree_all
            rel = (p - Q['T_WS'][k, :3, 3]) @ Q['T_WS'][k, :3, :3]         # offsets in the query IMU frame
            rng_m = np.linalg.norm(rel, axis=1) / s_q                         # metres of the truth

            def mapping(jj, exact=True):
                T_rel = C.inv(M['T_GS'][jj][None])[0] @ Q['T_GS'][k]
                T_rel[:3, 3] *= s_m
                q = rel * (s_m / s_q if exact else 1.0)
                return (q @ T_rel[:3, :3].T + T_rel[:3, 3]) @ M['T_WS'][jj, :3, :3].T + M['T_WS'][jj, :3, 3]

            near = rng_m < 5.0
            row = dict(query=i, t=float((t_i - Q['t_ns'][0]) * 1e-9), ref_kf=j, ref_dist_m=float(u['ref_dist'][i]),
                       ref_turn_deg=float(u['ref_turn_deg'][i]), n_kf3=int(len(p)), n_near=int(near.sum()),
                       range_median_m=float(np.median(rng_m)), map_landmarks=n_old)
            q_true = mapping(j, True)
            for form, q in (('exact', q_true), ('rigid', mapping(j, False))):
                if within and form == 'rigid':
                    continue
                sh, d = shares(tree, q, radii)
                row.update({f'{form}_all_{r}': v for r, v in sh.items()})
                for gname, g in (('near', near), ('far', ~near)):
                    if g.sum() >= 3:
                        row.update({f'{form}_{gname}_{r}': float((d[g] <= rr).mean()) for r, rr in radii})
                row.update({f'{form}_count_{r}': int((d <= rr).sum()) for r, rr in radii})
                if form == 'exact':
                    for lo, hi in RANGES:
                        mm = (rng_m >= lo) & (rng_m < hi)
                        row[f'n_{lo}_{hi}'] = int(mm.sum())
                        for r, rr in radii:
                            row[f'hit_{r}_{lo}_{hi}'] = int((d[mm] <= rr).sum())
            # controls: shifted pose (turned about the device position), chance reference
            T_rel = C.inv(M['T_GS'][j][None])[0] @ Q['T_GS'][k]
            c = (s_m * T_rel[:3, 3]) @ M['T_WS'][j, :3, :3].T + M['T_WS'][j, :3, 3]
            ang = rng.uniform(0, 2 * np.pi)
            Rz = Rotation.from_euler('z', 10.0, degrees=True).as_matrix()
            q_sh = (q_true - c) @ Rz.T + c + s_m * np.array([np.cos(ang), np.sin(ang), 0.0])
            sh, d = shares(tree, q_sh, radii)
            row.update({f'shifted_all_{r}': v for r, v in sh.items()})
            row.update({f'shifted_count_{r}': int((d <= rr).sum()) for r, rr in radii})
            far = mk_truth[np.linalg.norm(M['T_GS'][mk_truth, :3, 3] - M['T_GS'][j, :3, 3], axis=1) >= 30.0]
            if within:
                far = far[(t_i - M['t_ns'][far]) * 1e-9 >= U.GAP_S]
            if len(far):
                sh, d = shares(tree, mapping(int(rng.choice(far)), True), radii)
                row.update({f'chance_all_{r}': v for r, v in sh.items()})
                row.update({f'chance_count_{r}': int((d <= rr).sum()) for r, rr in radii})
            rows.append(row)
        d = pd.DataFrame(rows)
        d.to_csv(out / f'{name}{a.tag}.csv', index=False)
        summ = dict(unit=name, kind=info['kind'], split=info['split'], positives=int(u['positive'].sum()),
                    evaluated=int(len(d)), scale_query=round(s_q, 4), scale_map=round(s_m, 4),
                    kf3_landmarks_median=float(d['n_kf3'].median()), near_median=float(d['n_near'].median()),
                    range_median_m=float(d['range_median_m'].median()))
        med = {}
        for form in ('exact', 'rigid', 'shifted', 'chance'):
            for g in ('all', 'near', 'far'):
                for r in RADII:
                    col = f'{form}_{g}_{r}'
                    if col in d:
                        med[col] = round(100 * float(d[col].median()), 1)
        summ['median_share_percent'] = med
        summ['kf3_found_by_range_percent'] = {
            f'{lo}_{hi}_m': dict(landmarks=int(d[f'n_{lo}_{hi}'].sum()),
                                 **{f'within_{r}': round(100 * d[f'hit_{r}_{lo}_{hi}'].sum() / max(d[f'n_{lo}_{hi}'].sum(), 1), 1)
                                    for r in RADII}) for lo, hi in RANGES}
        bound = {}
        for form in ('exact', 'rigid', 'chance', 'shifted'):
            for r, n in ((0.2, 10), (0.5, 20)):
                col = f'{form}_count_{r}'
                if col in d:
                    bound[f'{form}_{n}_within_{r}'] = round(100 * float((d[col] >= n).mean()), 1)
        summ['bound_percent_of_positives'] = bound
        (out / f'{name}{a.tag}.json').write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ))


if __name__ == '__main__':
    main()
