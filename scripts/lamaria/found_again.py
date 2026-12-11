"""Found-again share of the OKVIS2-X landmarks at the revisits of a LaMAria training sequence (oracle diagnosis: it
reads the pseudo ground truth; no method reads these numbers).

  found_again.py <sequence> [--mode vio] [--window 10] [--radii 0.1,0.2,0.5]

Question: when the device comes back to a place, which share of the landmarks it sees now lies on a landmark that it
saw at the earlier visit? This bounds every method that matches landmark positions.

Inputs: the causal landmark snapshots of the export app (at every keyframe the landmarks seen in the last 10 s with the
position estimated at that time) and the pseudo ground truth as IMU poses (common.truth_imu).
- Revisit pair (i, j): keyframe i and the nearest older keyframe j within 2 m in the truth, at least 30 s and 20 m of
  path earlier.
- Query landmarks of i: the snapshot of keyframe i, landmarks last seen within ``window`` seconds, positions as
  estimated at t_i (causal).
- Old map of i: every landmark last seen at least 30 s before t_i, at its last causal estimate.
- The query landmarks are moved into the old part of the OKVIS frame with the true relative pose of the two visits:
  p_old = T_WS(t_j) T_rel T_WS(t_i)^-1 p, T_rel = T_GS(t_j)^-1 T_GS(t_i) from the truth, with its translation
  multiplied by the local scale of the run (median chord ratio OKVIS / truth over 10 s; 1 for a metric run), because
  the OKVIS frame of a run can be too large or too small by a constant factor. Radii are in metres of the truth
  (multiplied by the same scale in the OKVIS frame).
- Found again = a landmark of the old map within the radius. "one to one" = the share of the query landmarks that are
  the nearest query landmark of their old landmark (a dense surface gives a high found share and a low one-to-one share).
- Controls. "shifted": the same count after the query is moved 1 m sideways and turned 10 deg about the vertical: what
  the density of the surfaces gives without the right pose. "chance": the old keyframe replaced by a random older
  keyframe at least 30 m from j.
- Groups: all landmarks of the snapshot; "kf3": landmarks seen in at least 3 keyframes (the stable ones; most
  snapshot landmarks live for a few frames only); "kf3far" / "kf3near": those beyond / within 5 m of the device.
  Found shares by range for the kf3 group.
Output: found_again.json beside the run (summary and pairs), printed summary.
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

GAP_S, GAP_M, PAIR_M = 30.0, 20.0, 2.0


def shares(old: cKDTree, q: np.ndarray, radii) -> dict:
    """found share per radius and one-to-one share per radius of the query points q against the old map."""
    d, j = old.query(q)
    out = {}
    for r in radii:
        m = d <= r[1]
        out[f'found_{r[0]}'] = float(m.mean())
        # one to one: among the query points within r of old landmark j, only the nearest one counts
        o = np.lexsort((d, j))
        first = np.r_[True, j[o][1:] != j[o][:-1]]
        out[f'one_{r[0]}'] = float((first & m[o]).sum() / len(q))
    return out, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--mode', default='vio')
    ap.add_argument('--window', type=float, default=10.0)
    ap.add_argument('--radii', default='0.2,0.5,1.0')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    traj = C.okvis_trajectory(a.seq, a.mode)
    tg_ns, T_GS_all, info = C.truth_imu(a.seq, traj)
    si, data, ptr = C.snapshots(a.seq, a.mode)
    t_kf = si['t_ns'].to_numpy(np.int64)
    T_WS = C.T_of(si[['px', 'py', 'pz']].to_numpy(float), si[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
    T_GS, ok = C.interp_poses(tg_ns, T_GS_all, t_kf)
    pg, ts = T_GS[:, :3, 3], t_kf * 1e-9
    scale, _ = C.chord_scale(T_WS[ok][:, :3, 3], pg[ok], ts[ok], 10.0)
    radii = [(r, float(r) * scale) for r in a.radii.split(',')]
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pg, axis=0), axis=1))]

    kf_of = np.repeat(np.arange(len(si)), si['count'].to_numpy())
    order = np.lexsort((kf_of, data['id']))
    last = order[np.r_[np.flatnonzero(np.diff(data['id'][order])), len(order) - 1]]   # last causal estimate per landmark
    map_x, map_t = data['x'][last], data['last_obs_t'][last].astype(np.int64) * 1e-9
    o = np.argsort(map_t)
    map_x, map_t = map_x[o], map_t[o]

    tree_kf = cKDTree(pg)
    rng = np.random.default_rng(a.seed)
    rows = []
    for i in range(len(si)):
        if not ok[i]:
            continue
        js = np.array(tree_kf.query_ball_point(pg[i], PAIR_M))
        js = js[ok[js] & (ts[i] - ts[js] >= GAP_S) & (path[i] - path[js] >= GAP_M)]
        if not len(js):
            continue
        j = int(js[np.argmin(np.linalg.norm(pg[js] - pg[i], axis=1))])
        s = data[ptr[i]:ptr[i + 1]]
        s = s[s['last_obs_t'].astype(np.int64) * 1e-9 >= ts[i] - a.window]
        n_old = int(np.searchsorted(map_t, ts[i] - GAP_S))
        if len(s) < 10 or n_old < 10:
            continue
        old = cKDTree(map_x[:n_old])
        ph = np.c_[s['x'], np.ones(len(s))]
        rel_pos = s['x'] - T_WS[i, :3, 3]
        rng_i, below = np.linalg.norm(rel_pos, axis=1) / scale, -rel_pos[:, 2] / scale     # metres of the truth
        ground = below > 1.0

        def mapping(jj):
            T_rel = C.inv(T_GS[jj][None])[0] @ T_GS[i]
            T_rel[:3, 3] *= scale
            return T_WS[jj] @ T_rel @ C.inv(T_WS[i][None])[0]
        M = mapping(j)
        centre = M @ np.r_[T_WS[i, :3, 3], 1.0]
        ang = rng.uniform(0, 2 * np.pi)
        P = np.eye(4)
        P[:3, :3] = Rotation.from_euler('z', 10.0, degrees=True).as_matrix()
        P[:3, 3] = centre[:3] - P[:3, :3] @ centre[:3] + scale * np.array([np.cos(ang), np.sin(ang), 0.0])
        far = np.flatnonzero(ok & (ts[i] - ts >= GAP_S) & (np.linalg.norm(pg - pg[j], axis=1) >= 30.0))
        row = dict(kf=int(i), old_kf=int(j), t=float(ts[i] - ts[0]), gap_s=float(ts[i] - ts[j]),
                   true_distance_m=float(np.linalg.norm(pg[i] - pg[j])), landmarks=int(len(s)),
                   ground_share=float(ground.mean()), range_median_m=float(np.median(rng_i)), old_map=int(n_old),
                   turn_deg=float(np.degrees(Rotation.from_matrix(T_GS[i, :3, :3].T @ T_GS[j, :3, :3]).magnitude())))
        kf3 = s['n_keyframes'] >= 3
        groups = dict(all=np.ones(len(s), bool), kf3=kf3, kf3near=kf3 & (rng_i < 5.0), kf3far=kf3 & (rng_i >= 5.0))
        row.update(n_kf3=int(kf3.sum()), range_kf3_median_m=float(np.median(rng_i[kf3])) if kf3.any() else None)
        for name, MM in (('true', M), ('shifted', P @ M), ('chance', mapping(int(rng.choice(far))) if len(far) else None)):
            if MM is None:
                continue
            q = (ph @ MM.T)[:, :3]
            for gname, m in groups.items():
                if m.sum() < 5:
                    continue
                sh, d = shares(old, q[m], radii)
                row.update({f'{name}_{gname}_{k}': v for k, v in sh.items()})
                if name == 'true' and gname == 'kf3':
                    rr = rng_i[m]
                    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 999)):
                        mm = (rr >= lo) & (rr < hi)
                        row[f'n_kf3_{lo}_{hi}'] = int(mm.sum())
                        for r in radii:
                            row[f'hit_kf3_{r[0]}_{lo}_{hi}'] = int((d[mm] <= r[1]).sum())
        rows.append(row)
    d = pd.DataFrame(rows)
    out = dict(sequence=a.seq, mode=a.mode, window_s=a.window, **info, local_scale=scale, keyframes=int(len(si)),
               revisit_pairs=int(len(d)))
    if len(d):
        out.update(gap_s_median=float(d['gap_s'].median()), gap_s_max=float(d['gap_s'].max()),
                   landmarks_median=float(d['landmarks'].median()), kf3_landmarks_median=float(d['n_kf3'].median()),
                   ground_share_median=float(d['ground_share'].median()),
                   range_median_m=float(d['range_median_m'].median()),
                   range_kf3_median_m=float(d['range_kf3_median_m'].median()),
                   same_direction_share=float((d['turn_deg'] < 45).mean()))
        med = {}
        for gname in ('all', 'kf3', 'kf3near', 'kf3far'):
            for r in radii:
                for kind in ('found', 'one'):
                    key = f'{gname}_{kind}_{r[0]}'
                    med[key] = ' / '.join(f"{100 * d[f'{n}_{key}'].median():.1f}" if f'{n}_{key}' in d else '-'
                                          for n in ('true', 'shifted', 'chance'))
        out['median_share_percent_true_shifted_chance'] = med
        out['kf3_found_by_range'] = {
            f'{lo}_{hi}_m': dict(landmarks=int(d[f'n_kf3_{lo}_{hi}'].sum()),
                                 **{f'within_{r[0]}': (round(float(d[f'hit_kf3_{r[0]}_{lo}_{hi}'].sum()
                                                                   / d[f'n_kf3_{lo}_{hi}'].sum()), 4)
                                                       if d[f'n_kf3_{lo}_{hi}'].sum() else None) for r in radii})
            for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 999))}
    (C.WORK / a.seq / a.mode / 'found_again.json').write_text(json.dumps(dict(summary=out, pairs=rows), indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
