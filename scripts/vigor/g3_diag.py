"""Step G3: found-again share, chance level and pose-search bound of a landmark variant (diagnosis with
ground truth, before any hashing).

    env -u PYTHONPATH uv run python scripts/vigor/g3_diag.py --area m1 --variant mk1 --part tune --n 120

Per query panorama (true pose: rotation by the turn angle, translation = labelled position, scale 1):
- n: landmarks; found-again share at the true pose for gates 1.0 and 1.5 m (``core/diagnose.found_again``),
  raw and after a local alignment (shift up to 5 m in 0.25 m steps, scale 0.85-1.15 in 0.05 steps, heading
  -2..2 deg in 1 deg steps) that absorbs the label error and the camera height;
- chance level: the same two numbers at wrong poses (heading random, camera on a random map landmark):
  raw from ``core/diagnose.chance_level`` and with the same local alignment (10 wrong poses per query);
- per kind of landmark: the found-again share after the local alignment;
- pose-search bound: votes of all (query, map) landmark pairs over the whole map for every heading (2 deg)
  and scale (0.9, 1.0, 1.1) into 1 m cells (two grids offset by half a cell; a query landmark counts once
  per cell). The query is "bounded-found" if the best cell within 5 m and 10 deg of the true pose has more
  distinct query landmarks than the best cell elsewhere. No retrieval on these landmarks can find more.

Writes ``g3/<area>_<variant>_<part>.csv`` (one row per query) and prints the summary.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import data as D
import frontend as FE

sys.path.insert(0, str(D.REPO / 'src'))
from ellipse_recog.core.diagnose import chance_level, found_again  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402

SHIFTS = np.arange(-5.0, 5.0001, 0.25)
SCALES = np.round(np.arange(0.85, 1.1501, 0.05), 3)
ROTS = np.radians([-2, -1, 0, 1, 2])


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def local_align(q, tree, R0, t0, gate):
    """Best count of query landmarks with a map landmark within ``gate`` over the local pose grid around
    (R0, t0). Returns count, scale, rotation offset, shift and the hit flags at the best pose."""
    sx, sy = np.meshgrid(SHIFTS, SHIFTS)
    sh = np.c_[sx.ravel(), sy.ravel()]
    best = (-1, None)
    for s in SCALES:
        for a in ROTS:
            P = s * q @ (R0 @ rot(a)).T + t0                     # (N, 2)
            X = (P[None] + sh[:, None]).reshape(-1, 2)
            d, _ = tree.query(X, distance_upper_bound=gate)
            hit = np.isfinite(d).reshape(len(sh), len(q))
            c = hit.sum(1)
            j = int(np.argmax(c))
            if c[j] > best[0]:
                best = (int(c[j]), (s, a, sh[j], hit[j]))
    return best[0], best[1]


def bound_votes(q, M, box, R_true, t_true, scales=(0.9, 1.0, 1.1), step_deg=2.0, cell=1.0, dev='cuda'):
    """Pose-search bound by exhaustive voting on the GPU. Returns (near_best, far_best, far_pose)."""
    import torch
    qt = torch.as_tensor(q, dtype=torch.float32, device=dev)
    Mt = torch.as_tensor(M, dtype=torch.float32, device=dev)
    N = len(q)
    th_true = math.atan2(R_true[1, 0], R_true[0, 0])
    x0, x1, y0, y1 = box
    near_best, far_best, far_pose = 0, 0, None
    for off in (0.0, 0.5):
        ox, oy = x0 - 10 - off * cell, y0 - 10 - off * cell
        nx = int(math.ceil((x1 - x0 + 20) / cell)) + 1
        ny = int(math.ceil((y1 - y0 + 20) / cell)) + 1
        cx = (torch.arange(nx, device=dev) + 0.5) * cell + ox
        cy = (torch.arange(ny, device=dev) + 0.5) * cell + oy
        near_cell = ((cx[:, None] - t_true[0]) ** 2 + (cy[None] - t_true[1]) ** 2) <= 25.0
        for s in scales:
            for k in range(int(round(360 / step_deg))):
                th = math.radians(k * step_deg)
                c, sn = math.cos(th), math.sin(th)
                Rm = torch.tensor([[c, -sn], [sn, c]], device=dev)
                P = s * qt @ Rm.T                                  # (N, 2)
                T = Mt[None] - P[:, None]                          # (N, M, 2)
                bx = torch.floor((T[..., 0] - ox) / cell).long()
                by = torch.floor((T[..., 1] - oy) / cell).long()
                ok = (bx >= 0) & (bx < nx) & (by >= 0) & (by < ny)
                ii = torch.arange(N, device=dev)[:, None].expand_as(bx)[ok]
                cid = (bx[ok] * ny + by[ok])
                key = torch.unique(cid * N + ii)
                cnt = torch.bincount(key // N, minlength=nx * ny).view(nx, ny)
                dth = abs((math.degrees(th - th_true) + 180) % 360 - 180)
                if dth <= 10.0:
                    nb = int(cnt[near_cell].max()) if near_cell.any() else 0
                    near_best = max(near_best, nb)
                    cnt = cnt.masked_fill(near_cell, 0)
                m = int(cnt.max())
                if m > far_best:
                    j = int(cnt.argmax())
                    far_best = m
                    far_pose = (float(cx[j // ny]), float(cy[j % ny]), math.degrees(th), s)
    return near_best, far_best, far_pose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--variant', default='mk1')
    ap.add_argument('--part', default='tune', choices=['tune', 'report'])
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--no-bound', action='store_true')
    ap.add_argument('--chance-poses', type=int, default=10)
    ap.add_argument('--only-bound', action='store_true')
    ap.add_argument('--tile', action='store_true', help='bound with the map restricted to the matching tile')
    ap.add_argument('--min-n', type=int, default=3)
    ap.add_argument('--pids', default='', help='csv with a column pid: these panoramas of the area (any part)')
    ap.add_argument('--margin', type=float, default=20.0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    A = D.load_area(a.area)
    Mp = FE.map_set(a.area, a.variant)
    M = LandmarkSet(Mp['x'], kind=Mp['kind'])
    tree = cKDTree(M.x)
    T = pd.read_csv(D.OUT / f'tiles_{a.area}.csv').set_index('file')
    if a.pids:
        Q = pd.read_csv(D.OUT / f'panos_{a.area}.csv')
        Q = Q[Q.pid.isin(pd.read_csv(a.pids).pid)]
    else:
        Q = FE.queries(a.area, a.part, in_map=True)
    Q = Q[(Q.x.abs() < A['box'][1] - a.margin) & (Q.y.abs() < A['box'][3] - a.margin)]   # full map around the query
    Q = Q.sample(min(a.n, len(Q)), random_state=0) if len(Q) > a.n else Q
    rng = np.random.default_rng(0)
    rows = []
    t0 = time.time()
    for i, (_, r) in enumerate(Q.iterrows()):
        L = FE.query_set(r, a.variant)
        q = L['x']
        row = dict(pid=r.pid, n=len(q), slope=r.slope)
        for kname, kv in FE.KINDS.items():
            row[f'n_{kname}'] = int((L['kind'] == kv).sum())
        if len(q) < a.min_n:
            rows.append(row)
            continue
        R0, t_true = rot(L['delta']), np.array([r.x, r.y])
        qs = LandmarkSet(q, kind=L['kind'])
        for g in (() if a.only_bound else (1.0, 1.5)):
            fa = found_again(qs, M, R0, t_true, 1.0, radius=g, tree=tree)
            row[f'fa_raw_{g}'] = fa['share']
            c, (s, da, sh, hit) = local_align(q, tree, R0, t_true, g)
            row[f'fa_loc_{g}'] = c / len(q)
            if g == 1.0:
                row.update(loc_scale=s, loc_rot=math.degrees(da), loc_de=sh[0], loc_dn=sh[1])
                for kname, kv in FE.KINDS.items():
                    m = L['kind'] == kv
                    row[f'fa_loc_{g}_{kname}'] = hit[m].mean() if m.any() else np.nan
            cl = chance_level(qs, M, radius=g, samples=50, seed=i)
            row[f'ch_raw_{g}'] = cl['mean']
            # chance with the same local alignment at wrong poses
            cs = []
            for _ in range(a.chance_poses if g == 1.0 else min(a.chance_poses, 3)):
                a_ = rng.uniform(0, 2 * math.pi)
                tw = M.x[rng.integers(len(M))]
                if np.hypot(*(tw - t_true)) < 30:
                    continue
                cw, _ = local_align(q, tree, rot(a_), tw, g)
                cs.append(cw / len(q))
            row[f'ch_loc_{g}'] = float(np.mean(cs)) if cs else np.nan
            row[f'ch_loc_max_{g}'] = float(np.max(cs)) if cs else np.nan
        if not a.no_bound:
            if a.tile:
                tc = T.loc[r.tile, ['x', 'y']].values.astype(float)
                half = 640 * D.gsd(A['frame']['lat0']) / 2
                box = [tc[0] - half, tc[0] + half, tc[1] - half, tc[1] + half]
                inb = (np.abs(M.x[:, 0] - tc[0]) <= half) & (np.abs(M.x[:, 1] - tc[1]) <= half)
                nb, fb, fp = bound_votes(q, M.x[inb], box, R0, t_true) if inb.sum() >= 3 else (0, 0, None)
            else:
                nb, fb, fp = bound_votes(q, M.x, A['box'], R0, t_true)
            row.update(bound_near=nb, bound_far=fb, bound_ok=nb > fb,
                       far_dist=float(np.hypot(fp[0] - r.x, fp[1] - r.y)) if fp else np.nan)
        rows.append(row)
        if i % 10 == 0:
            print(f'{i}/{len(Q)} {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    out = D.OUT / 'g3'
    out.mkdir(exist_ok=True)
    stem = f'{a.area}_{a.variant}_{a.part}{a.tag}'
    df.to_csv(out / f'{stem}.csv', index=False)
    summ = summarize(df)
    summ['map_landmarks'] = int(len(M))
    json.dump(summ, open(out / f'{stem}.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


def summarize(df):
    s = dict(queries=int(len(df)), map_landmarks=None,
             n_median=float(df.n.median()), n_ge15=float((df.n >= 15).mean()))
    v = df[df.n >= 3]
    for c in [c for c in v.columns if c.startswith(('fa_', 'ch_'))]:
        s[c] = round(float(v[c].mean()), 3)
    if 'bound_ok' in v:
        s['bound'] = round(float(v.bound_ok.mean()), 3)
        s['bound_all'] = round(float((df.bound_ok == True).sum() / len(df)), 3)  # noqa: E712
        s['bound_n'] = int(v.bound_ok.notna().sum())
    s['loc_scale_median'] = float(v.loc_scale.median()) if 'loc_scale' in v else None
    if 'bound_near' in v:
        s['bound_near_median'] = float(v.bound_near.median())
        s['bound_far_median'] = float(v.bound_far.median())
    return s


if __name__ == '__main__':
    main()
