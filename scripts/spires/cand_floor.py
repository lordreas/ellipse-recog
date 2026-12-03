"""ORACLE diagnosis of the upper floor of Christ Church (docs/spires_candidates.md, part 2, item 4).

Reads the result files of ``cand_cover.py run`` (with the group records) and the stored TLS cloud and viewpoints.
Per query group (ground floor, upper floor z > 5.3 m, Keble indoor, outdoor):
 (a) coverage at K = 1, 5, 50 (2 m and 5 deg; 2 m only; 10 m);
 (b) the first group: horizontal distance, height difference to the truth, share on another floor (|dz| > 2 m);
     map landmarks within 20 m (horizontal) of the truth on another floor;
 (c) a z test of the pose without ground truth: a hypothesis stays if a viewpoint of the 5 m grid lies within
     ``--zt-r`` m (horizontal) at a height within ``--zt-dz`` m of the hypothesis (viewpoints are 1.6 m above a floor,
     the sensor is 0.2-0.4 m above them); coverage after the test;
 (d) the offset of a wrong first group (2-15 m) against the long axis of the room (principal axis of the TLS points
     within 12 m, horizontal, between 0.5 and 3 m above the truth's floor level).

    env -u PYTHONPATH uv run python scripts/spires/cand_floor.py --runs objects+topview@r03_v5sub_tri_g50_rec
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cand_cover as C  # noqa: E402
import tls_bench as B  # noqa: E402

UPPER_Z = 5.3


def load(name: str) -> pd.DataFrame:
    p = C.CAND / 'runs' / f'{name}.jsonl'
    return pd.DataFrame([json.loads(x) for x in p.read_text().splitlines() if x.strip()])


def place(d: pd.DataFrame) -> pd.Series:
    z = d['truth'].map(lambda t: t[2])
    return pd.Series(np.where(d.env == 'outdoor', 'outdoor', np.where(d.site != B.CC, 'Keble indoor', np.where(
        z > UPPER_Z, 'CC upper floor', 'CC ground floor'))), index=d.index)


def ranks(row, keep=None):
    """1-based ranks (pose, position only, 10 m) in the list after an optional keep mask."""
    t = np.asarray(row['g_t'], float).reshape(-1, 3)
    if keep is not None:
        t = t[keep]
    if not len(t):
        return None, None, None
    yaw = np.asarray(row['g_yaw'], float)
    if keep is not None:
        yaw = yaw[keep]
    tr = np.asarray(row['truth'])
    d = np.linalg.norm(t[:, :2] - tr[:2], axis=1)
    dy = np.abs((yaw - row['yaw_true'] + 180) % 360 - 180)
    f = lambda m: int(np.flatnonzero(m)[0]) + 1 if m.any() else None  # noqa: E731
    return f((d <= 2) & (dy <= 5)), f(d <= 2), f(d <= 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--zt-r', type=float, default=5.0)
    ap.add_argument('--zt-dz', type=float, default=1.0)
    a = ap.parse_args()
    eyes = {s: np.load(B.OUT / 'vscan' / f'{s}_grid5.npy') for s in (B.CC, B.KC, B.OQ)}
    etree = {s: cKDTree(e[:, :2]) for s, e in eyes.items()}
    tls = B.tls_cloud(B.CC)
    ttree = cKDTree(tls[:, :2])
    lines = []
    for name in a.runs:
        d = load(name)
        d['place'] = place(d)
        mapx = {s: np.load(C.map_dir(name.split('_v')[0], s, 'v' + name.split('_v')[1].split('_')[0]) /
                           'landmarks.npz')['xyz'] for s in d.site.unique()}
        rows = []
        for _, r in d.iterrows():
            t = np.asarray(r['g_t'], float).reshape(-1, 3)
            tr = np.asarray(r['truth'])
            rp, rq, r10 = ranks(r)
            # (c) z test: a viewpoint within zt_r (horizontal) at a height within zt_dz of the hypothesis
            if len(t):
                e = eyes[r.site]
                keep = np.array([bool(len(nb)) and bool((np.abs(e[nb, 2] - z) <= a.zt_dz).any())
                                 for nb, z in zip(etree[r.site].query_ball_point(t[:, :2], a.zt_r), t[:, 2])])
                zp, _, _ = ranks(r, keep)
                keep_true_lost = rp is not None and not keep[rp - 1]
            else:
                zp, keep_true_lost = None, False
            first = dict(dxy=np.nan, dz=np.nan)
            if len(t):
                first = dict(dxy=float(np.linalg.norm(t[0, :2] - tr[:2])), dz=float(t[0, 2] - tr[2]))
            mx = mapx[r.site]
            near = np.linalg.norm(mx[:, :2] - tr[:2], axis=1) <= 20
            other = int((near & (np.abs(mx[:, 2] - tr[2]) > 3.0)).sum())
            # (d) long axis of the room around the truth (CC only)
            ang = np.nan
            if r.site == B.CC and len(t) and 2 < first['dxy'] <= 15:
                nb = np.asarray(ttree.query_ball_point(tr[:2], 12.0))
                if len(nb):
                    h = tls[nb, 2] - (tr[2] - 1.9)
                    q = tls[nb[(h > 0.5) & (h < 3.0)], :2]
                    if len(q) > 50:
                        w, v = np.linalg.eigh(np.cov((q - q.mean(0)).T))
                        ax = v[:, 1]
                        off = (t[0, :2] - tr[:2]) / first['dxy']
                        ang = float(np.degrees(np.arccos(min(1.0, abs(off @ ax)))))
                        first['elong'] = float(np.sqrt(w[1] / max(w[0], 1e-9)))
            rows.append(dict(place=r.place, rp=rp, rq=rq, r10=r10, zp=zp, lost=keep_true_lost, other=other,
                             n_near=int(near.sum()), ang=ang, **first))
        x = pd.DataFrame(rows)
        lines += [f'### {name}', '',
                  '| queries | number | K=1 | K=5 | K=50 | K=5, 2 m | K=50, 2 m | K=50, 10 m | K=5 after z test | '
                  'true group removed by z test | first group: horizontal m (median) | first group: dz m (median abs) | '
                  'first group on another floor (abs dz > 2 m) | map landmarks within 20 m: on another floor (median) |',
                  '|' + '---|' * 14]
        for pl, g in x.groupby('place'):
            c = lambda s, k: f'{100 * (s.fillna(999) <= k).mean():.1f}'  # noqa: E731
            lines.append(f'| {pl} | {len(g)} | {c(g.rp, 1)} | {c(g.rp, 5)} | {c(g.rp, 50)} | {c(g.rq, 5)} | '
                         f'{c(g.rq, 50)} | {c(g.r10, 50)} | {c(g.zp, 5)} | {int(g.lost.sum())} | '
                         f'{g.dxy.median():.1f} | {g.dz.abs().median():.2f} | {100 * (g.dz.abs() > 2).mean():.1f}% | '
                         f'{g.other.median():.0f} of {g.n_near.median():.0f} |')
        cc = x[x.place.isin(['CC upper floor', 'CC ground floor']) & x.ang.notna()]
        lines += ['', 'Wrong first groups 2-15 m from the truth (Christ Church): angle between the offset and the long '
                  'axis of the room (0 deg = along the axis; uniform: median 45 deg, 22% below 20 deg):', '',
                  '| floor | groups | angle median (deg) | below 20 deg | room elongation (median sqrt of the '
                  'eigenvalue ratio) |', '|---|---|---|---|---|']
        for pl, g in cc.groupby('place'):
            lines.append(f'| {pl} | {len(g)} | {g.ang.median():.0f} | {100 * (g.ang < 20).mean():.0f}% | '
                         f'{g["elong"].median():.1f} |')
        lines.append('')
    out = C.CAND / 'floor.md'
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
