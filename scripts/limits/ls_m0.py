"""M0 of the agent "lseq" (docs/lidar_seq.md): is the agreement of two scans applicable on Boreas? Stored data only.

1. What is stored for a refused query (no engine run).
2. Check: the class of the first group from its stored position and yaw equals the class of the stored answer
   (accepted queries; the answer of an accepted query is its first group).
3. ORACLE upper bound: of the not-found queries, how many have a first group within 2 m and 5 deg of the truth, per
   set and per band of the distance to the map drive (`near_map_m`).
4. Time and distance between consecutive query scans per sequence (truth arc length `s`; description only).
5. The range of the landmarks of a scan (horizontal distance to the sensor).
6. ORACLE: landmarks two scans share (both scans put into the map frame with the truth; a landmark of the later scan
   is shared if a landmark of the earlier scan lies within 1 m) against the distance between the scans.
7. Sources of relative motion in the dataset folders (files, time coverage of the query scans).

    env -u PYTHONPATH uv run python scripts/limits/ls_m0.py [gs fw]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ls_lib as L  # noqa: E402
from ellipse_recog.boreas.paths import boreas_root  # noqa: E402

DIST_EDGES = [0, 10, 20, 40, 60, 80, 100, 120, 150, 200, 300]
SHARE_R = 1.0


def stored(d, split):
    q = d['q']
    print(f'\n### {L.SPLIT_NAME[split]}: what is stored ({len(q)} queries)\n')
    for k, m in L.METHODS.items():
        refused = q[f'cls_{k}'] == 'none'
        ng = (d['g_count'] > 0).sum(1)
        print(f'- {m}: refused {int(refused.sum())}; refused with est stored: 0 (est is null); refused with at least '
              f'one group in debug/: {int((refused & (ng > 0)).sum())}; groups with count > 0 per refused query: '
              f'median {np.median(ng[refused]):.0f}, 8 in {int((ng[refused] == 8).sum())}')
    same = np.array_equal(np.nan_to_num(d['g_t'], nan=-1e9), np.nan_to_num(d['g_t_obj'], nan=-1e9))
    print(f'- group lists of the two methods identical (position and order): {same}')


def check_first_group(d, split):
    q = d['q']
    te, ye = L.group_errors(d)
    c0 = L.classify(te[:, 0], ye[:, 0])
    print(f'\n### {L.SPLIT_NAME[split]}: class of the first group (position 3D, yaw) against the stored answer '
          '(accepted queries)\n')
    for k in L.METHODS:
        acc = (q[f'cls_{k}'] != 'none').to_numpy()
        same = int((c0[acc] == q[f'cls_{k}'].to_numpy()[acc]).sum())
        dte = np.abs(te[acc, 0] - q[f'te_{k}'].to_numpy(np.float64)[acc])
        diff = q[acc][c0[acc] != q[f'cls_{k}'].to_numpy()[acc]]
        print(f'- {k}: {same} of {int(acc.sum())} same class; largest |te(group) - te(answer)| {dte.max():.3f} m; '
              f'differ: {diff[["uid", "set", f"cls_{k}", f"te_{k}", f"re_{k}"]].to_dict("records")[:5]}')
        ok = acc & np.isfinite(q[f're_{k}'].to_numpy(np.float64))
        dr = q[f're_{k}'].to_numpy(np.float64)[ok] - ye[ok, 0]
        print(f'  full rotation error minus yaw error of the answer: median {np.median(dr):.2f} deg, 99% '
              f'{np.percentile(dr, 99):.2f}, largest {dr.max():.2f}')
    return te, ye, c0


def oracle_bound(d, split, te, ye, c0):
    q = d['q']
    n = len(q)
    ck = L.classify(te, ye)
    any_found = (ck == 'found').any(1)
    rows = []
    print(f'\n### {L.SPLIT_NAME[split]}: ORACLE upper bound of a new decision on first groups ({n} queries)\n')
    print('| Method | Set | queries | found now | not found | first group found (ORACLE) | first group near / wrong | '
          'true place in the 8 groups (ORACLE) | bound, % of queries |')
    print('|---|---|---|---|---|---|---|---|---|')
    for k in L.METHODS:
        for s in sorted(q['set'].unique()) + ['all']:
            sel = (q['set'] == s).to_numpy() if s != 'all' else np.ones(n, bool)
            nf = sel & (q[f'cls_{k}'] != 'found').to_numpy()
            b = int((nf & (c0 == 'found')).sum())
            rows.append(dict(method=k, set=s, queries=int(sel.sum()), found=int(sel.sum() - nf.sum()),
                             not_found=int(nf.sum()), bound=b, near0=int((nf & (c0 == 'near')).sum()),
                             wrong0=int((nf & (c0 == 'wrong')).sum()), any8=int((nf & any_found).sum())))
            r = rows[-1]
            print(f"| {k} | {s} | {r['queries']} | {r['found']} | {r['not_found']} | {b} | {r['near0']} / "
                  f"{r['wrong0']} | {r['any8']} | {100 * b / max(r['queries'], 1):.2f} |")
    print('\nBy band of the distance to the map drive (`near_map_m`), not-found queries of the object check: '
          'first group found (ORACLE) / not found')
    print('| Band m | queries | found now (object check) | not found | first group found (ORACLE) |')
    print('|---|---|---|---|---|')
    for band in L.BAND_LABELS:
        sel = (q['band'] == band).to_numpy()
        if not sel.any():
            continue
        nf = sel & (q['cls_obj'] != 'found').to_numpy()
        print(f"| {band} | {int(sel.sum())} | {int(sel.sum() - nf.sum())} | {int(nf.sum())} | "
              f"{int((nf & (c0 == 'found')).sum())} |")
    return rows


def spacing(d, split):
    q = d['q'].copy()
    out = []
    print(f'\n### {L.SPLIT_NAME[split]}: consecutive query scans per sequence (truth arc length; description)\n')
    print('| Sequence | sets | queries | time s: median / 90% | distance m: median / 90% | speed m/s: median |')
    print('|---|---|---|---|---|---|')
    for s, g in q.groupby('sequence'):
        g = g.sort_values('lidar_stamp')
        dt = np.diff(g['lidar_stamp'].to_numpy()) / 1e6
        ds = np.abs(np.diff(g['s'].to_numpy()))
        v = ds[dt > 0] / dt[dt > 0]
        out.append(dict(sequence=s, n=len(g), dt50=float(np.median(dt)), ds50=float(np.median(ds))))
        print(f"| {s} | {' '.join(sorted(g['set'].unique()))} | {len(g)} | {np.median(dt):.2f} / "
              f"{np.percentile(dt, 90):.2f} | {np.median(ds):.2f} / {np.percentile(ds, 90):.2f} | {np.median(v):.1f} |")
    return out


def landmark_range(d, split):
    r = np.concatenate([np.hypot(x[:, 0], x[:, 1]) for x in d['lm'] if x is not None and len(x)])
    n = np.array([len(x) for x in d['lm'] if x is not None])
    pc = np.percentile(r, [50, 90, 99, 99.9])
    print(f'\n### {L.SPLIT_NAME[split]}: horizontal range of the scan landmarks\n')
    print(f'- landmarks per scan: median {np.median(n):.0f} (5%-95%: {np.percentile(n, 5):.0f}-{np.percentile(n, 95):.0f}); '
          f'range median {pc[0]:.1f} m, 90% {pc[1]:.1f} m, 99% {pc[2]:.1f} m, 99.9% {pc[3]:.1f} m, largest {r.max():.1f} m')
    return dict(n_med=float(np.median(n)), r50=pc[0], r90=pc[1], r99=pc[2], r999=pc[3], rmax=float(r.max()))


def shared(d, split, step=3, kmax=40):
    """ORACLE: share of the later scan's landmarks within 1 m of a landmark of the earlier scan (truth poses)."""
    q = d['q']
    T = d['gt_T']
    world = []
    for i, x in enumerate(d['lm']):
        world.append(None if x is None or not len(x) else x.astype(np.float64) @ T[i, :3, :3].T + T[i, :3, 3])
    trees = {}
    rows = []
    for s, g in q.groupby('sequence'):
        idx = g.sort_values('lidar_stamp').index.to_numpy()
        for a in range(0, len(idx), step):
            ia = idx[a]
            if world[ia] is None:
                continue
            for k in range(1, kmax + 1):
                if a + k >= len(idx):
                    break
                ib = idx[a + k]
                if world[ib] is None:
                    continue
                dist = float(np.linalg.norm(T[ib, :2, 3] - T[ia, :2, 3]))
                if dist > DIST_EDGES[-1]:
                    break
                if ia not in trees:
                    trees[ia] = cKDTree(world[ia])
                dd, _ = trees[ia].query(world[ib], distance_upper_bound=SHARE_R)
                sh = np.isfinite(dd)
                rows.append(dict(seq=s, dist=dist, k=k, n_shared=int(sh.sum()), share=float(sh.mean()),
                                 absent=q.at[ib, 'set'] in L.ABSENT_SETS))
            trees.pop(ia, None)
    t = pd.DataFrame(rows)
    t['bin'] = pd.cut(t['dist'], DIST_EDGES, right=False)
    print(f'\n### {L.SPLIT_NAME[split]}: ORACLE landmarks shared by two scans of one drive (within {SHARE_R} m in the '
          'map frame, truth poses)\n')
    print('| Distance m | pairs | share of the later scan: median / 90% / 99% / largest | shared landmarks: median / '
          'largest | pairs with >= 3 shared |')
    print('|---|---|---|---|---|---|')
    for b, g in t.groupby('bin', observed=True):
        sh = g['share'].to_numpy()
        ns = g['n_shared'].to_numpy()
        print(f'| {b.left:.0f}-{b.right:.0f} | {len(g)} | {np.median(sh):.3f} / {np.percentile(sh, 90):.3f} / '
              f'{np.percentile(sh, 99):.3f} / {sh.max():.3f} | {np.median(ns):.0f} / {ns.max()} | '
              f'{int((ns >= 3).sum())} |')
    return t


def motion_sources(d, split):
    q = d['q']
    root = boreas_root()
    print(f'\n### {L.SPLIT_NAME[split]}: sources of relative motion in the dataset folders\n')
    print('| Sequence | queries | dmi.csv (wheel pulses) | imu_raw.csv | imu.csv | query stamps inside the dmi.csv time '
          'range |')
    print('|---|---|---|---|---|---|')
    out = []
    for s, g in q.groupby('sequence'):
        ap = root / s / 'applanix'
        has = {f: (ap / f).exists() for f in ('dmi.csv', 'imu_raw.csv', 'imu.csv')}
        inside = '-'
        if has['dmi.csv']:
            dm = pd.read_csv(ap / 'dmi.csv')
            t0, t1 = dm['GPSTime'].iloc[0], dm['GPSTime'].iloc[-1]
            ts = g['lidar_stamp'].to_numpy() / 1e6
            inside = f'{int(((ts >= t0) & (ts <= t1)).sum())} of {len(g)}'
        out.append(dict(sequence=s, **has))
        print(f"| {s} | {len(g)} | {has['dmi.csv']} | {has['imu_raw.csv']} | {has['imu.csv']} | {inside} |")
    return out


def main():
    splits = sys.argv[1:] or ['gs', 'fw']
    summary = {}
    for split in splits:
        d = L.load(split, landmarks=True)
        print(f'\n## {L.SPLIT_NAME[split]} (run {L.RUNS[split]})')
        stored(d, split)
        te, ye, c0 = check_first_group(d, split)
        rows = oracle_bound(d, split, te, ye, c0)
        sp = spacing(d, split)
        lr = landmark_range(d, split)
        sh = shared(d, split)
        ms = motion_sources(d, split)
        sh.to_csv(L.out_dir() / f'ls-m0-shared-{split}.csv', index=False)
        summary[split] = dict(bound=rows, spacing=sp, landmark_range=lr, motion_files=ms)
        del d
    (L.out_dir() / 'ls-m0-summary.json').write_text(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    main()
