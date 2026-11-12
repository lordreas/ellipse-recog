"""Item F3: found-again share, chance level and pose-search bound (diagnosis with ground truth, no hashing).

Per query of a run, against the plan landmarks of a floor:
- found-again share at the true pose (``core/diagnose.found_again``), radius 0.3 m and 3-sigma gate, for
  three scales: raw (nominal camera height h0), true (camera height from the plan ray-cast, diagnosis only)
  and best (best of the scale grid at the true position and heading);
- chance level (``core/diagnose.chance_level``, radius 0.3 m, at the true scale);
- pose-search bound: the count of query landmarks within 0.3 m of a plan landmark for every pose of a grid
  (positions every 0.25 m on free plan cells, heading every 2 deg, scales SCALES). The query counts as
  found by the bound if the best pose near the truth (exact truth or a grid pose within 0.5 m and 5 deg)
  has a higher count than every grid pose farther than 1 m or 10 deg from the truth.

    env -u PYTHONPATH uv run python scripts/floorplan/f3.py floor_1_2025-05-05_run_1 [--map 1] [--tag base]
writes ``data/work/demos/floorplan/f3/<tag>_<seq>_map<F>.csv`` and a summary json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from common import WORK, floor_of, load_gt
from diag import height_estimate, occupancy, query_truth
from ellipse_recog.core.diagnose import chance_level, found_again
from ellipse_recog.core.types import LandmarkSet

SCALES = np.array([0.80, 0.85, 0.90, 0.95, 1.00])
RAST = 0.05
# image kind -> typed class shared with the plan (plan_landmarks.TYPES); -1 matches any plan landmark
IMAGE_TYPE = {0: -1, 1: -1, 2: -1, 3: 0, 4: 0, 5: 1}


def image_types(kind: np.ndarray) -> np.ndarray:
    return np.array([IMAGE_TYPE.get(int(k), -1) for k in kind], int)


def typed_found(xq, tq, map_x, map_t, R, t, s, radius, trees=None):
    """Per query landmark: a plan landmark of the same type (any type for -1) within ``radius``."""
    from scipy.spatial import cKDTree
    trees = trees or {k: cKDTree(map_x[map_t == k]) for k in np.unique(map_t)} | {-1: cKDTree(map_x)}
    p = s * xq @ np.asarray(R).T + t
    hit = np.zeros(len(p), bool)
    for k in np.unique(tq):
        sel = tq == k
        if k not in trees:
            continue
        d, _ = trees[k].query(p[sel], distance_upper_bound=radius)
        hit[sel] = np.isfinite(d)
    return hit, trees


def typed_chance(xq, tq, map_x, map_t, radius, samples=200, seed=0):
    rng = np.random.default_rng(seed)
    c = xq.mean(0)
    trees = None
    out = np.empty(samples)
    for k in range(samples):
        a = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        t = map_x[rng.integers(len(map_x))] - R @ c
        hit, trees = typed_found(xq, tq, map_x, map_t, R, t, 1.0, radius, trees)
        out[k] = hit.mean()
    return out.mean()


class PoseGrid:
    def __init__(self, floor: str, map_x: np.ndarray, step: float = 0.25, head_step_deg: float = 2.0,
                 radius: float = 0.3, device='cuda', map_t: np.ndarray | None = None):
        occ, H, W = occupancy(floor)
        x0, y0 = map_x.min(0) - 1.0
        x1, y1 = map_x.max(0) + 1.0
        self.origin = np.array([x0, y0])
        nx, ny = int((x1 - x0) / RAST) + 1, int((y1 - y0) / RAST) + 1

        def raster(xs):
            seed = np.ones((ny, nx), bool)
            if len(xs):
                ij = np.floor((xs - self.origin) / RAST).astype(int)
                seed[ij[:, 1], ij[:, 0]] = False
            return ndimage.distance_transform_edt(seed) * RAST <= radius
        self.D = torch.tensor(raster(map_x), device=device)
        # typed rasters: index k = plan type k, last index = any type (query type -1)
        self.ntypes = 0 if map_t is None else int(map_t.max()) + 1
        if map_t is not None:
            self.DT = torch.tensor(np.stack([raster(map_x[map_t == k]) for k in range(self.ntypes)]
                                            + [raster(map_x)]), device=device)
        self.shape = (ny, nx)
        # candidate positions: grid points on free plan cells inside the box
        gx = np.arange(x0 + 1.0, x1 - 1.0, step)
        gy = np.arange(y0 + 1.0, y1 - 1.0, step)
        P = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        from common import PLAN_RES
        c = np.floor(P[:, 0] / PLAN_RES).astype(int)
        r = (H - 1 - np.floor(P[:, 1] / PLAN_RES)).astype(int)
        free = ~occ[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)]
        self.pos = P[free]
        self.tpos = torch.tensor(self.pos, device=device, dtype=torch.float32)
        self.heads = np.radians(np.arange(0, 360, head_step_deg))
        self.device = device

    def counts(self, xq: np.ndarray, scales=SCALES, tq: np.ndarray | None = None):
        """Count per (scale, heading, position) -> tensor (S, A, K); with query types ``tq`` the count is
        typed (a landmark counts only near a plan landmark of its type; -1 any)."""
        dev = self.device
        q = torch.tensor(xq, device=dev, dtype=torch.float32)
        if tq is not None:
            ti = torch.tensor(np.where(tq < 0, self.ntypes, tq), device=dev, dtype=torch.long)
        out = torch.zeros((len(scales), len(self.heads), len(self.pos)), device=dev, dtype=torch.int16)
        ny, nx = self.shape
        o = torch.tensor(self.origin, device=dev, dtype=torch.float32)
        for si, s in enumerate(scales):
            for ai, a in enumerate(self.heads):
                R = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], device=dev, dtype=torch.float32)
                p = s * q @ R.T                                  # (N, 2)
                P = (p[None, :, :] + self.tpos[:, None, :] - o) / RAST
                ij = torch.floor(P).long()
                inside = (ij[..., 0] >= 0) & (ij[..., 0] < nx) & (ij[..., 1] >= 0) & (ij[..., 1] < ny)
                ij0 = ij[..., 0].clamp(0, nx - 1)
                ij1 = ij[..., 1].clamp(0, ny - 1)
                hit = (self.D[ij1, ij0] if tq is None else self.DT[ti[None, :].expand_as(ij0), ij1, ij0]) & inside
                out[si, ai] = hit.sum(1).to(torch.int16)
        return out


def run(seq: str, map_floor: str | None, tag: str, bound: bool = True, step: int = 1, map_kinds=None,
        query_kinds=None, radius: float = 0.3, height: str = 'nominal', H_building: float = 3.32, scales=None):
    global SCALES
    if scales is not None:
        SCALES = np.array(scales)
    map_floor = map_floor or floor_of(seq)
    M = np.load(WORK / f'map_floor_{map_floor}.npz')
    mk = np.isin(M['kind'], map_kinds) if map_kinds is not None else np.ones(len(M['x']), bool)
    mapset = LandmarkSet(M['x'][mk])
    gt = load_gt(seq)
    map_t = M['type'][mk] if 'type' in M.files else None
    grid = PoseGrid(map_floor, M['x'][mk], radius=radius, map_t=map_t) if bound else None
    rows = []
    files = sorted((WORK / 'queries' / seq).glob('[0-9][0-9][0-9][0-9].npz'))[::step]
    for f in files:
        q = int(f.stem)
        Q = dict(np.load(f))
        if query_kinds is not None:
            sel = np.isin(Q['kind'], query_kinds)
            for key in ('x', 'cov', 'kind', 'col', 'uv'):
                Q[key] = Q[key][sel]
        T = query_truth(seq, q, Q, gt)
        h, ncol, _ = height_estimate(seq, q, Q, T) if map_floor == floor_of(seq) else (np.nan, 0, None)
        h0 = float(Q['h0'])
        if height == 'ratio':                     # image-only height: (h / H) from floor and ceiling edge times H
            from height_ratio import ratio
            rr, _ = ratio(Q)
            if np.isfinite(rr):
                k = rr * H_building / h0
                Q['x'] = k * Q['x']
                Q['cov'] = k * k * Q['cov']
                h0 = h0 * k
        s_true = h / h0 if np.isfinite(h) else 1.0
        n = len(Q['x'])
        row = dict(seq=seq, query=q, n=n, h_est=h, s_true=s_true, z_gt=T['z'], tilt_imu=T['tilt_imu'],
                   tilt_vp=T['tilt_vp'], heading=np.degrees(T['heading']))
        for k in range(5):
            row[f'n_kind{k}'] = int((Q['kind'] == k).sum())
        if n == 0:
            rows.append(row)
            continue
        qs = LandmarkSet(Q['x'], cov=Q['cov'], kind=Q['kind'])
        fa = {}
        for name, s in (('raw', 1.0), ('true', s_true)):
            a = found_again(qs, mapset, T['R'], T['t'], s, radius=radius)
            b = found_again(qs, mapset, T['R'], T['t'], s, n_sigma=3.0)
            row[f'fa03_{name}'] = a['share']
            row[f'fa3s_{name}'] = b['share']
            fa[name] = a
        best = max(SCALES, key=lambda s: found_again(qs, mapset, T['R'], T['t'], s, radius=radius)['count'])
        row['s_best'] = best
        row['fa03_best'] = found_again(qs, mapset, T['R'], T['t'], best, radius=radius)['share']
        for k in range(5):
            sel = Q['kind'] == k
            row[f'fa03_true_kind{k}'] = float(fa['true']['hit'][sel].mean()) if sel.any() else np.nan
        if map_t is not None:                        # typed matching (same type on both sides, -1 any)
            tq = image_types(Q['kind'])
            hit, _ = typed_found(Q['x'], tq, M['x'][mk], map_t, T['R'], T['t'], 1.0, radius)
            row['fa_typed_raw'] = float(hit.mean())
            for k in (-1, 0, 1):
                sel = tq == k
                row[f'fa_typed_t{k}'] = float(hit[sel].mean()) if sel.any() else np.nan
                row[f'n_type{k}'] = int(sel.sum())
            row['chance_typed'] = typed_chance(Q['x'], tq, M['x'][mk], map_t, radius, 100, q)
        qs_s = LandmarkSet(s_true * Q['x'])
        ch = chance_level(qs_s, mapset, radius=radius, samples=200, seed=q)
        row['chance03'] = ch['mean']
        row['chance03_max'] = ch['max']
        if bound and n >= 3:
            C = grid.counts(Q['x'], SCALES)                 # (S, A, K)
            c_exact = max(found_again(qs, mapset, T['R'], T['t'], s, radius=radius)['count'] for s in SCALES)
            dpos = np.linalg.norm(grid.pos - T['t'], axis=1)
            dh = np.abs((np.degrees(grid.heads - T['heading']) + 180) % 360 - 180)
            near = torch.tensor((dh[:, None] <= 5) & (dpos[None, :] <= 0.5), device=C.device)
            far = torch.tensor((dh[:, None] > 10) | (dpos[None, :] > 1.0), device=C.device)
            c_near = int(torch.where(near[None], C, torch.zeros_like(C)).max())
            Cf = torch.where(far[None], C, torch.zeros_like(C))
            c_far = int(Cf.max())
            si, ai, ki = np.unravel_index(int(torch.argmax(Cf)), tuple(Cf.shape))
            c_true = max(c_exact, c_near)
            off = grid.pos[ki] - T['t']
            if map_t is not None:
                tq = image_types(Q['kind'])
                Ct = grid.counts(Q['x'], SCALES, tq)
                hit_ex = max(typed_found(Q['x'], tq, M['x'][mk], map_t, T['R'], T['t'], s, radius)[0].sum()
                             for s in SCALES)
                ct_true = max(int(hit_ex), int(torch.where(near[None], Ct, torch.zeros_like(Ct)).max()))
                Ctf = torch.where(far[None], Ct, torch.zeros_like(Ct))
                ct_far = int(Ctf.max())
                si2, ai2, ki2 = np.unravel_index(int(torch.argmax(Ctf)), tuple(Ctf.shape))
                off2 = grid.pos[ki2] - T['t']
                row.update(bound_typed_true=ct_true, bound_typed_wrong=ct_far, bound_typed_ok=bool(ct_true > ct_far),
                           typed_wrong_dist=float(np.linalg.norm(off2)),
                           typed_wrong_dh=float((np.degrees(grid.heads[ai2] - T['heading']) + 180) % 360 - 180))
            row.update(bound_true=c_true, bound_wrong=c_far, bound_ok=bool(c_true > c_far),
                       wrong_dx=float(off[0]), wrong_dy=float(off[1]), wrong_dist=float(np.linalg.norm(off)),
                       wrong_dh=float((np.degrees(grid.heads[ai] - T['heading']) + 180) % 360 - 180),
                       wrong_s=float(SCALES[si]))
        rows.append(row)
        print(f"{seq} q{q} n={n} fa03 raw {row.get('fa03_raw', 0):.2f} true {row.get('fa03_true', 0):.2f} "
              f"3s {row.get('fa3s_true', 0):.2f} chance {row.get('chance03', 0):.2f} h {h:.2f} "
              f"bound {row.get('bound_true', '-')} vs {row.get('bound_wrong', '-')}", flush=True)
    df = pd.DataFrame(rows)
    out = WORK / 'f3' / f'{tag}_{seq}_map{map_floor}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    summ = summarise(df)
    summ.update(seq=seq, map=map_floor, tag=tag, radius=radius, map_kinds=map_kinds, query_kinds=query_kinds,
                height=height, H_building=H_building, scales=SCALES.tolist(),
                note='columns fa03_* use the radius given here')
    (out.with_suffix('.json')).write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return df


def summarise(df: pd.DataFrame) -> dict:
    d = df[df['n'] > 0]
    out = dict(queries=int(len(df)), with_landmarks=int(len(d)),
               n_median=float(df['n'].median()), n_ge15=float((df['n'] >= 15).mean()))
    for c in ('fa03_raw', 'fa03_true', 'fa03_best', 'fa3s_raw', 'fa3s_true', 'chance03', 'chance03_max',
              'fa03_true_kind0', 'fa03_true_kind1', 'fa03_true_kind2', 'fa03_true_kind3', 'fa03_true_kind4', 'h_est', 's_true', 'tilt_imu', 'tilt_vp'):
        if c in d:
            out[c + '_median'] = float(np.nanmedian(d[c]))
            out[c + '_mean'] = float(np.nanmean(d[c]))
    if 'h_est' in d:
        out['h_est_p10_p90'] = [float(np.nanpercentile(d['h_est'], 10)), float(np.nanpercentile(d['h_est'], 90))]
    if 'bound_ok' in d:
        b = d.dropna(subset=['bound_ok'])
        out['bound_share'] = float(b['bound_ok'].astype(bool).mean())
        out['bound_n'] = int(len(b))
    if 'bound_typed_ok' in d:
        b = d.dropna(subset=['bound_typed_ok'])
        out['bound_typed_share'] = float(b['bound_typed_ok'].astype(bool).mean())
    for c in ('fa_typed_raw', 'fa_typed_t-1', 'fa_typed_t0', 'fa_typed_t1', 'chance_typed', 'n_type-1', 'n_type0',
              'n_type1'):
        if c in d:
            out[c + '_median'] = float(np.nanmedian(d[c]))
            out[c + '_mean'] = float(np.nanmean(d[c]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--map', default=None)
    ap.add_argument('--tag', default='base')
    ap.add_argument('--no-bound', action='store_true')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--map-kinds', type=int, nargs='*', default=None)
    ap.add_argument('--radius', type=float, default=0.3)
    ap.add_argument('--height', default='nominal', choices=['nominal', 'ratio'])
    ap.add_argument('--H', type=float, default=3.32)
    ap.add_argument('--scales', type=float, nargs='*', default=None)
    ap.add_argument('--query-kinds', type=int, nargs='*', default=None)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(5.0 / 32.0)
    for s in a.seqs:
        run(s, a.map, a.tag, not a.no_bound, a.step, a.map_kinds, a.query_kinds, a.radius, a.height, a.H,
            a.scales)
