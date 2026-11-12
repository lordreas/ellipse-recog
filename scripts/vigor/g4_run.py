"""Step G4: the shared engine in 2D on the satellite demo.

    env -u PYTHONPATH uv run python scripts/vigor/g4_run.py --area m1 --variant mk2 --config configs/vigor/e2d.toml \
        --mode area --part tune [--n 200] [--outside 100] [--debug 30]

Modes: ``tile`` = map restricted to the matching tile of the query (fine localisation, error in metres);
``area`` = the whole study-area map (place recognition), plus panoramas outside the area as "not in map".
The query is the landmark set of the turned panorama (query frame), ``scale_sigma`` from the config (one
unknown camera-height scale per query). The engine never sees the label or the turn. A query is found if
the answer is within ``found_m`` metres and ``found_deg`` degrees of the labelled pose.

Writes ``results/<variant>__<config>__<mode>.csv`` (+ ``summary.json`` entry) and debug files
``debug/<variant>__<config>__<mode>/<pid>.npz`` in the common format of the demos.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

import data as D
import frontend as FE
import pano

sys.path.insert(0, str(D.REPO / 'src'))
from ellipse_recog.core.engine import Engine, config_from_dict, limit_gpu_memory  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def load_config(path):
    c = tomllib.load(open(path, 'rb'))
    eng = c.get('engine', {})
    extra = eng.pop('extra', {})
    cfg = config_from_dict(eng)
    cfg.extra.update(extra)
    return cfg, c.get('run', {})


def turned_image(row):
    """Save the turned panorama once (the image the method sees) for the debug files."""
    p = D.CACHE / 'turned' / f'{row.pid}.jpg'
    if not p.exists():
        import cv2
        img, _, _ = pano.load(row.file)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(p)


def evaluate(res, R_true, t_true, found_m, found_deg):
    if res.R is None or not res.accepted:
        return np.nan, np.nan
    te = float(np.hypot(*(np.asarray(res.t)[:2] - t_true)))
    a_est = math.atan2(res.R[1, 0], res.R[0, 0])
    a_true = math.atan2(R_true[1, 0], R_true[0, 0])
    re = abs((math.degrees(a_est - a_true) + 180) % 360 - 180)
    return te, re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--variant', default='mk2')
    ap.add_argument('--config', default=str(D.REPO / 'configs' / 'vigor' / 'e2d.toml'))
    ap.add_argument('--mode', default='area', choices=['tile', 'area'])
    ap.add_argument('--part', default='tune', choices=['tune', 'report'])
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--outside', type=int, default=100)
    ap.add_argument('--debug', type=int, default=30)
    ap.add_argument('--gpu-gb', type=float, default=5.0)
    a = ap.parse_args()
    limit_gpu_memory(a.gpu_gb)
    cfg, run = load_config(a.config)
    found_m, found_deg = run.get('found_m', 5.0), run.get('found_deg', 10.0)
    scale_sigma = run.get('scale_sigma', 0.1)
    cname = Path(a.config).stem
    tag = f'{a.variant}__{cname}__{a.mode}'
    A = D.load_area(a.area)
    Mp = FE.map_set(a.area, a.variant)
    Mx = Mp['x']
    Q = FE.queries(a.area, a.part, in_map=True)
    if a.n:
        Q = Q.sample(min(a.n, len(Q)), random_state=0).sort_values('pid')
    O = FE.queries(a.area, a.part, in_map=False) if (a.mode == 'area' and a.outside) else Q.iloc[:0]
    if len(O) > a.outside:
        O = O.sample(a.outside, random_state=0).sort_values('pid')
    T = pd.read_csv(D.OUT / f'tiles_{a.area}.csv').set_index('file')
    half = 640 * D.gsd(A['frame']['lat0']) / 2
    eng = None
    if a.mode == 'area':
        t0 = time.time()
        eng = Engine(LandmarkSet(Mx, cov=Mp['cov'], kind=Mp['kind']), cfg)
        print(f'engine: {len(Mx)} map landmarks, {len(eng.map_tuples)} map tuples, {time.time() - t0:.1f} s', flush=True)
        eng.warmup()
    out_dbg = D.OUT / 'debug' / tag
    out_dbg.mkdir(parents=True, exist_ok=True)
    rows = []
    allq = [(r, True) for _, r in Q.iterrows()] + [(r, False) for _, r in O.iterrows()]
    rng = np.random.default_rng(0)
    dbg_pick = set(rng.choice(len(allq), size=min(a.debug, len(allq)), replace=False).tolist())
    t_start = time.time()
    for i, (r, in_map) in enumerate(allq):
        L = FE.query_set(r, a.variant)
        q = L['x']
        R_true, t_true = rot(float(L['delta'])), np.array([r.x, r.y])
        e = eng
        if a.mode == 'tile':
            tc = T.loc[r.tile, ['x', 'y']].values.astype(float)
            inb = (np.abs(Mx[:, 0] - tc[0]) <= half) & (np.abs(Mx[:, 1] - tc[1]) <= half)
            e = Engine(LandmarkSet(Mx[inb], cov=Mp['cov'][inb], kind=Mp['kind'][inb]), cfg) if inb.sum() >= 4 else None
            idx_map = np.nonzero(inb)[0]
        qs = LandmarkSet(q, cov=L['cov'] if len(q) else None, kind=L['kind'], scale_sigma=scale_sigma)
        t0 = time.perf_counter()
        if e is None or len(q) < 4:
            from ellipse_recog.core.types import Result
            res = Result(n=len(q))
        else:
            try:
                res = e.localize(qs)
            except RuntimeError as err:                 # engine error: counted, the query gets no answer
                from ellipse_recog.core.types import Result
                print(f'engine error on {r.pid}: {str(err)[:120]}', flush=True)
                res = Result(n=len(q), stats=dict(error=1.0))
        dt = (time.perf_counter() - t0) * 1e3
        te, re = evaluate(res, R_true, t_true, found_m, found_deg)
        answered = bool(res.accepted and res.R is not None)
        found = bool(answered and in_map and te <= found_m and re <= found_deg)
        line = cfg.accept_count + cfg.accept_slope * len(q)
        g = res.groups or {}
        gc = np.asarray(g.get('count', []))
        # evaluation only: the best-ranked group within the found limits of the labelled pose
        true_rank, true_count = -1, 0
        if len(gc) and 't' in g and 'R' in g:
            gt = np.asarray(g['t'])[:, :2]
            gR = np.asarray(g['R'])
            for j in range(len(gc)):
                dtj = float(np.hypot(*(gt[j] - t_true)))
                a_j = math.atan2(gR[j][1, 0], gR[j][0, 0]) - math.atan2(R_true[1, 0], R_true[0, 0])
                dthj = abs((math.degrees(a_j) + 180) % 360 - 180)
                if dtj <= found_m and dthj <= found_deg:
                    true_rank, true_count = j, int(gc[j])
                    break
        rows.append(dict(query=r.pid, part=a.part, in_map=in_map, answered=answered, found=found,
                         wrong=answered and not found, te=te, re=re, n=len(q), count=res.count, score=res.score,
                         time_ms=dt, slope=r.slope, s=res.s if answered else np.nan,
                         best_count=int(gc[0]) if len(gc) else 0, second_count=int(gc[1]) if len(gc) > 1 else 0,
                         accept_line=line, candidates=res.stats.get('candidates', 0), true_rank=true_rank,
                         count_other=res.stats.get('count_other', np.nan), error=bool(res.stats.get('error', 0)),
                         true_count=true_count))
        if i in dbg_pick or answered:
            v = res.votes or {}
            matches = res.matches if res.matches is not None else np.zeros((0, 2), int)
            if a.mode == 'tile' and len(matches):
                matches = np.c_[matches[:, 0], idx_map[matches[:, 1]]]
            vR = np.asarray(v.get('R', np.zeros((0, 2, 2))))
            np.savez(out_dbg / f'{r.pid}.npz', q_x=q, q_cov=L['cov'], q_kind=L['kind'],
                     est_R=res.R if res.R is not None else np.full((2, 2), np.nan),
                     est_t=np.asarray(res.t)[:2] if res.t is not None else np.full(2, np.nan),
                     est_s=res.s, accepted=answered, true_R=R_true, true_t=t_true, true_s=1.0,
                     matches=matches, vote_t=np.asarray(v.get('t', np.zeros((0, 2))))[:, :2],
                     vote_w=np.asarray(v.get('weight', np.zeros(0))), vote_group=np.asarray(v.get('group', np.zeros(0))),
                     vote_R=vR[:, :2, :2] if len(vR) else np.zeros((0, 2, 2)),
                     vote_yaw=np.arctan2(vR[:, 1, 0], vR[:, 0, 0]) if len(vR) else np.zeros(0),
                     best_group=0, group_count=gc, vote_cell=cfg.vote_cell, accept_line=line,
                     group_t=np.asarray(g.get('t', np.zeros((0, 2))))[:, :2] if len(gc) else np.zeros((0, 2)),
                     group_R=np.asarray(g.get('R', np.zeros((0, 2, 2))))[:, :2, :2] if len(gc) else np.zeros((0, 2, 2)),
                     true_rank=true_rank,
                     count=res.count, n=len(q), in_map=in_map,
                     text=f'{r.pid} {"in map" if in_map else "not in map"}; n={len(q)} count={res.count} '
                          f'line={line:.1f}; ' + (f'te={te:.1f} m re={re:.1f} deg' if answered else 'no answer'),
                     image=turned_image(r), landmark_uv=L['uv'], map=str(FE.map_path(a.area, a.variant)),
                     mode=a.mode)
        if i % 25 == 0:
            df = pd.DataFrame(rows)
            print(f'{i}/{len(allq)} found {df.found.sum()} wrong {df.wrong.sum()} answered-out '
                  f'{(df.answered & ~df.in_map).sum()} {time.time() - t_start:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    out = D.OUT / 'results'
    out.mkdir(exist_ok=True)
    df.to_csv(out / f'{tag}__{a.part}.csv', index=False)
    s = summary(df)
    sp = out / 'summary.json'
    allsum = json.load(open(sp)) if sp.exists() else {}
    allsum[f'{tag}__{a.part}'] = s
    json.dump(allsum, open(sp, 'w'), indent=1)
    print(json.dumps(s, indent=1))


def summary(df):
    i = df[df.in_map]
    o = df[~df.in_map]
    return dict(n_in=int(len(i)), found=int(i.found.sum()), wrong=int(i.wrong.sum()), answered=int(i.answered.sum()),
                n_out=int(len(o)), out_answered=int(o.answered.sum()),
                found_share=round(float(i.found.mean()), 4) if len(i) else None,
                n_landmarks_median=float(i.n.median()) if len(i) else None,
                te_median_found=float(i[i.found].te.median()) if i.found.any() else None,
                time_ms_median=float(df.time_ms.median()), timing='under load')


if __name__ == '__main__':
    main()
