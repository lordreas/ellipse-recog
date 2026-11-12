"""Item F4: the shared engine in 2D on the floor plan (no pose prior, no odometry, one time instant per query).

Map: the plan landmarks of one floor (``map_floor_<F>.npz``). Map views: the plan landmarks in line of sight
within ``view_range`` of viewpoints on a ``view_step`` grid inside the building (the plan analogue of one
panorama); tuples are formed inside a view, as on Boreas inside a scan.
Query: the landmarks of one panorama (``queries/<seq>/<k>.npz``), metres at the nominal camera height;
``scale_sigma`` = 0.1 (camera height unknown). The engine estimates a similarity (scale option).
Found: position error < 0.5 m and heading error < 5 deg. Queries against the plan of another floor are
"not in map" queries: every answer to them counts as wrong.

    env -u PYTHONPATH uv run python scripts/floorplan/engine_run.py --config configs/floorplan/base.toml \
        --tune floor_1_2025-05-05_run_1 --report floor_1_2025-07-07_run_1 ... --variant base
"""
from __future__ import annotations

import argparse
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from common import PLAN_RES, ROOT, WORK, floor_of, load_gt
from diag import occupancy, query_truth, height_estimate
from ellipse_recog.core.engine import Engine, config_from_dict, limit_gpu_memory
from ellipse_recog.core.types import LandmarkSet


# ---------------------------------------------------------------- map views

def footprint(floor: str, close_m: float = 4.0) -> np.ndarray:
    """Inside of the building: plan occupancy closed with a large kernel, holes filled, minus the walls."""
    import cv2
    occ, H, W = occupancy(floor)
    k = int(close_m / PLAN_RES / 4) | 1
    small = cv2.resize(occ.astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA) > 0
    closed = cv2.morphologyEx(small.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fill = np.zeros_like(closed)
    cv2.drawContours(fill, cnts, -1, 1, cv2.FILLED)
    fill = cv2.resize(fill, (W, H), interpolation=cv2.INTER_NEAREST) > 0
    return fill & ~occ


def build_views(floor: str, x: np.ndarray, step: float = 2.0, rmax: float = 15.0, tol: float = 0.35,
                sample: float = 0.05):
    occ, H, W = occupancy(floor)
    inside = footprint(floor)
    gx = np.arange(x[:, 0].min(), x[:, 0].max(), step)
    gy = np.arange(x[:, 1].min(), x[:, 1].max(), step)
    V = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    c = (V[:, 0] / PLAN_RES).astype(int)
    r = (H - 1 - V[:, 1] / PLAN_RES).astype(int)
    V = V[inside[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)]]
    views = []
    for v in V:
        d = np.linalg.norm(x - v, axis=1)
        cand = np.where((d < rmax) & (d > 0.3))[0]
        if len(cand) < 4:
            continue
        L = d[cand] - tol
        n = int(np.ceil(L.max() / sample))
        s = np.arange(1, n + 1) * sample                              # (n,)
        u = (x[cand] - v) / d[cand, None]
        P = v[None, None, :] + s[None, :, None] * u[:, None, :]       # (C, n, 2)
        cc = np.clip((P[..., 0] / PLAN_RES).astype(int), 0, W - 1)
        rr = np.clip((H - 1 - P[..., 1] / PLAN_RES).astype(int), 0, H - 1)
        blocked = occ[rr, cc] & (s[None, :] < L[:, None])
        vis = cand[~blocked.any(1)]
        if len(vis) >= 4:
            views.append(vis)
    return views, V


# ---------------------------------------------------------------- run

def load_cfg(path: str) -> tuple[dict, dict]:
    d = tomllib.loads(Path(path).read_text())
    eng = d.get('engine', {})
    return eng, d.get('floorplan', {})


def make_engine(floor: str, eng_d: dict, fp: dict):
    cfg = config_from_dict(eng_d)
    M = np.load(WORK / f'map_floor_{floor}.npz')
    mk = np.isin(M['kind'], fp.get('map_kinds', [0, 1, 2, 3]))
    xm = M['x'][mk]
    views, _ = build_views(floor, xm, fp.get('view_step', 2.0), fp.get('view_range', 15.0))
    t0 = time.time()
    ms = fp.get('map_sigma')
    cm = None if ms is None else np.broadcast_to(ms ** 2 * np.eye(2), (len(xm), 2, 2)).copy()
    km = M['type'][mk] if ('type' in M.files and fp.get('typed', False)) else None
    eng = Engine(LandmarkSet(xm, cov=cm, kind=km, views=views), cfg)
    name = f"map_floor_{floor}_k{''.join(str(k) for k in fp.get('map_kinds', [0, 1, 2, 3]))}"
    np.savez(WORK / f'{name}.npz', x=xm, kind=M['kind'][mk], kind_names=M['kind_names'], bg_image=M['bg_image'],
             bg_extent=M['bg_extent'], bg_mask=M['bg_mask'], full_index=np.where(mk)[0])
    return eng, cfg, dict(views=len(views), build_s=time.time() - t0, map_landmarks=int(mk.sum()),
                          map_file=str(WORK / f'{name}.npz'))


def query_scale(Q: dict, fp: dict) -> float:
    """Factor from the nominal height h0 to the camera height used for this query: 1 (nominal) or, with
    ``height = 'ratio'``, h = (h / H from floor and ceiling edge) * H_building (image only)."""
    if fp.get('height', 'nominal') != 'ratio':
        return 1.0
    from height_ratio import ratio
    r, _ = ratio(Q)
    return float(r * fp['H_building'] / float(Q['h0'])) if np.isfinite(r) else 1.0


def query_set(Q: dict, fp: dict) -> LandmarkSet:
    keep = np.isin(Q['kind'], fp.get('kinds', [0, 1, 2]))
    k = query_scale(Q, fp)
    if fp.get('typed', False):                     # typed classes shared with the plan (f3.IMAGE_TYPE)
        from f3 import image_types
        kind = image_types(Q['kind'][keep])
    else:
        kind = Q['kind'][keep]
    return LandmarkSet(k * Q['x'][keep], cov=k * k * Q['cov'][keep], kind=kind,
                       scale_sigma=fp.get('scale_sigma', 0.1), meta=dict(height_factor=k)), keep


def pose_error(res, T):
    if res.R is None:
        return np.nan, np.nan
    te = float(np.linalg.norm(np.asarray(res.t) - T['t']))
    he = np.arctan2(res.R[1, 0], res.R[0, 0])
    re = float(abs((np.degrees(he - T['heading']) + 180) % 360 - 180))
    return te, re


def evaluate(eng, cfg, fp, seq: str, map_floor: str, part: str, variant: str, debug_ids=(), step: int = 1,
             map_file: str = '', only=None):
    gt = load_gt(seq)
    in_map = floor_of(seq) == map_floor
    rows = []
    files = sorted((WORK / 'queries' / seq).glob('[0-9][0-9][0-9][0-9].npz'))[::step]
    if only:
        files = [f for f in files if f'{seq}/{f.stem}' in only]
    ddir = WORK / 'debug' / variant
    for f in files:
        q = int(f.stem)
        Q = dict(np.load(f))
        T = query_truth(seq, q, Q, gt)
        qs, keep = query_set(Q, fp)
        t0 = time.time()
        res = eng.localize(qs) if len(qs) >= 4 else None
        dt = (time.time() - t0) * 1e3
        answered = bool(res is not None and res.accepted)
        te, re = pose_error(res, T) if res is not None else (np.nan, np.nan)
        found = bool(answered and in_map and te < 0.5 and re < 5.0)
        bte, bre = np.nan, np.nan                     # pose of the best group, also when it is rejected
        row_best = {}
        if res is not None and len(res.groups.get('count', [])):
            bt = np.asarray(res.groups['t'][0])[:2]
            bR = np.asarray(res.groups['R'][0])
            row_best = dict(best_x=float(bt[0]), best_y=float(bt[1]),
                            best_h=float(np.degrees(np.arctan2(bR[1, 0], bR[0, 0]))),
                            best_s=float(np.asarray(res.groups['s'][0])) if 's' in res.groups else 1.0)
            bte = float(np.linalg.norm(bt - T['t']))
            bre = float(abs((np.degrees(np.arctan2(bR[1, 0], bR[0, 0]) - T['heading']) + 180) % 360 - 180))
        row = dict(query=f'{seq}/{q:04d}', seq=seq, map=map_floor, part=part, in_map=in_map, answered=answered,
                   found=found, wrong=bool(answered and not found), te=te, re=re, n=len(qs),
                   count=int(res.count) if res is not None else 0,
                   score=float(res.score) if res is not None else -np.inf, time_ms=dt,
                   est_s=float(res.s) if res is not None and res.R is not None else np.nan,
                   best_te=bte, best_re=bre, best_found=bool(in_map and bte < 0.5 and bre < 5.0),
                   true_x=T['t'][0], true_y=T['t'][1],
                   est_x=float(res.t[0]) if res is not None and res.t is not None else np.nan,
                   est_y=float(res.t[1]) if res is not None and res.t is not None else np.nan)
        row.update(row_best)
        if res is not None and 'count_other' in res.stats:
            row['count_other_engine'] = float(res.stats['count_other'])
        row['same_place'] = bool(answered and te < 0.5 and re < 5.0)   # for other-floor maps: same x, y, heading
        if res is not None and len(res.groups.get('count', [])) > 1:
            gt_ = np.asarray(res.groups['t'])[:, :2]
            gR = np.asarray(res.groups['R'])
            gh = np.degrees(np.arctan2(gR[:, 1, 0], gR[:, 0, 0]))
            gc = np.asarray(res.groups['count'])
            other = (np.linalg.norm(gt_ - gt_[0], axis=1) > 1.0) | (np.abs((gh - gh[0] + 180) % 360 - 180) > 10)
            row['count_other'] = int(gc[other].max()) if other.any() else 0
            row['ratio_other'] = float(gc[0] / max(row['count_other'], 1))
            row['count2'] = int(res.groups['count'][1])
        rows.append(row)
        if (seq, q) in debug_ids or f'{seq}/{q:04d}' in debug_ids:
            write_debug(ddir, seq, q, Q, keep, qs, res, T, row, map_floor, map_file, cfg)
    return rows


def write_debug(ddir: Path, seq, q, Q, keep, qs, res, T, row, map_floor, map_file, cfg):
    ddir.mkdir(parents=True, exist_ok=True)
    h = height_estimate(seq, q, Q, T)[0] if floor_of(seq) == map_floor else np.nan
    true_s = h / (float(Q['h0']) * qs.meta.get('height_factor', 1.0)) if np.isfinite(h) else np.nan
    votes = res.votes if res is not None else {}
    d = dict(q_x=qs.x, q_cov=qs.cov, q_kind=qs.kind,
             est_R=res.R if res is not None and res.R is not None else np.full((2, 2), np.nan),
             est_t=res.t if res is not None and res.t is not None else np.full(2, np.nan),
             est_s=float(res.s) if res is not None else np.nan, accepted=bool(row['answered']),
             true_R=T['R'], true_t=T['t'], true_s=true_s,
             matches=res.matches if res is not None and res.matches is not None else np.zeros((0, 2), int),
             vote_t=np.asarray(votes.get('t', np.zeros((0, 2)))),
             vote_w=np.asarray(votes.get('weight', np.zeros(0))),
             vote_group=np.asarray(votes.get('group', np.zeros(0, int))),
             vote_yaw=(np.arctan2(np.asarray(votes['R'])[:, 1, 0], np.asarray(votes['R'])[:, 0, 0])
                       if 'R' in votes and len(votes['R']) else np.zeros(0)),
             vote_s=np.asarray(votes.get('s', np.zeros(0))),
             best_group=0, vote_cell=float(cfg.vote_cell),
             best_R=np.asarray(res.groups['R'][0])[:2, :2] if res is not None and len(res.groups.get('count', [])) else np.full((2, 2), np.nan),
             best_t=np.asarray(res.groups['t'][0])[:2] if res is not None and len(res.groups.get('count', [])) else np.full(2, np.nan),
             best_s=float(np.asarray(res.groups['s'][0])) if res is not None and 's' in res.groups and len(res.groups['s']) else np.nan,
             group_count=np.asarray(res.groups.get('count', np.zeros(0))) if res is not None else np.zeros(0),
             accept_line=float(cfg.accept_count + cfg.accept_slope * row['n']),
             count=row['count'], n=row['n'], in_map=row['in_map'],
             text=(f"{seq} q{q} map floor {map_floor}: {'answered' if row['answered'] else 'no answer'}, "
                   f"{'found' if row['found'] else ('WRONG' if row['wrong'] else '-')}, te {row['te']:.2f} m, "
                   f"re {row['re']:.1f} deg, count {row['count']}/{row['n']}, est_s {row['est_s']:.2f}, "
                   f"true_s {true_s:.2f}"),
             image=str(Q['image']), landmark_uv=Q['uv'][keep],
             map=map_file)
    np.savez_compressed(ddir / f'{seq}__{q:04d}__map{map_floor}.npz', **d)


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for part, d in df.groupby('part'):
        im = d[d['in_map']]
        nim = d[~d['in_map']]
        out[part] = dict(n=int(len(im)), found=int(im['found'].sum()), wrong=int(im['wrong'].sum()),
                         best_group_correct=int(im['best_found'].sum()),
                         answered=int(im['answered'].sum()),
                         not_in_map_n=int(len(nim)), not_in_map_answered=int(nim['answered'].sum()),
                         found_share=float(im['found'].mean()) if len(im) else np.nan,
                         n_median=float(d['n'].median()), time_ms_median=float(d['time_ms'].median()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--tune', nargs='*', default=[])
    ap.add_argument('--report', nargs='*', default=[])
    ap.add_argument('--variant', required=True)
    ap.add_argument('--cross', action='store_true', help='also run every query against the other floor')
    ap.add_argument('--floors', nargs='*', default=['1', '2'])
    ap.add_argument('--debug', type=int, default=30, help='debug files per variant (evenly spread)')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--only', nargs='*', default=None, help='query ids <seq>/<k>: evaluate only these, debug for all')
    a = ap.parse_args()
    limit_gpu_memory(5.0)
    eng_d, fp = load_cfg(a.config)
    engines = {}
    info = {}
    for fl in a.floors:
        engines[fl] = make_engine(fl, eng_d, fp)
        info[fl] = engines[fl][2]
        print('map floor', fl, info[fl], flush=True)
    rows = []
    seqs = [(s, 'tune') for s in a.tune] + [(s, 'report') for s in a.report]
    # debug picks: evenly spread over all queries of all runs
    nq = {s: len(list((WORK / 'queries' / s).glob('[0-9][0-9][0-9][0-9].npz'))) for s, _ in seqs}
    per = max(1, a.debug // max(1, len(seqs)))
    dbg = set()
    for s, _ in seqs:
        for k in np.linspace(0, nq[s] - 1, per).astype(int):
            dbg.add(f'{s}/{k:04d}')
    if a.only:
        dbg = set(a.only)
        seqs = [(s, p) for s, p in seqs if any(o.startswith(s + '/') for o in a.only)]
    for s, part in seqs:
        fl = floor_of(s)
        targets = [fl] + ([o for o in a.floors if o != fl] if a.cross else [])
        for mf in targets:
            if mf not in engines:
                continue
            eng, cfg, _ = engines[mf]
            r = evaluate(eng, cfg, fp, s, mf, part, a.variant, dbg, a.step, engines[mf][2]['map_file'], a.only)
            rows += r
            d = pd.DataFrame(r)
            print(f"{s} map {mf} ({part}): n {len(d)} answered {d['answered'].sum()} found {d['found'].sum()} "
                  f"wrong {d['wrong'].sum()} median time {d['time_ms'].median():.0f} ms", flush=True)
    df = pd.DataFrame(rows)
    out = WORK / 'results' / f'{a.variant}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    summ = summarise(df)
    summ['config'] = dict(engine=eng_d, floorplan=fp)
    summ['maps'] = info
    (out.parent / f'{a.variant}_summary.json').write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k != 'config'}, indent=1, default=str))


if __name__ == '__main__':
    main()
