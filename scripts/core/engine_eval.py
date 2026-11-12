"""Evaluate the engine on the Boreas validation queries from cached objects (3D or 2D, optional query scale).

The evaluator reads the ground truth (the ``gt`` pose and label that the standard runner stored for the
run ``vote-val``); the engine never sees it. Found = answered, in map, pose error within 2 m and 5 deg
(``2m5d``) and within 15 m (``place``); wrong = answered and not at the place (in-map queries) ; not-in-map
answered = answered queries of set E (label ``absent``).

    env -u PYTHONPATH uv run python scripts/core/engine_eval.py --name planar
    env -u PYTHONPATH uv run python scripts/core/engine_eval.py --name full --cfg vote_dof='"full"'
    env -u PYTHONPATH uv run python scripts/core/engine_eval.py --name 2d --dim 2 --cfg extra='{"quad_unit": 20}'
    env -u PYTHONPATH uv run python scripts/core/engine_eval.py --name s110 --scale 1.10 --cfg scale='"normalised"'

Writes ``data/work/demos/boreas/results/<name>.csv`` (one row per query) and ``<name>.summary.json``.
Times are wall times of ``Engine.localize`` per query (under load when other processes run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.boreas.paths import work_root
from ellipse_recog.core.engine import Engine, config_from_dict, config_to_dict, limit_gpu_memory, map_key
from ellipse_recog.core.types import LandmarkSet
from ellipse_recog.landmarks.base import CachedExtractor, Landmarks, make_extractor
from ellipse_recog.landmarks.map import LandmarkMap
from ellipse_recog.methods.ours_engine import boreas_views

MAP = 'maps/outbound/ours-681279b46ff1'


def engine_for(cfg, cache_dir: Path) -> Engine:
    key = hashlib.sha1(json.dumps(map_key(cfg), sort_keys=True).encode()).hexdigest()[:8]
    path = cache_dir / f'ours-681279b46ff1-{key}.npz'
    if path.exists():
        return Engine.load(path, cfg)
    lm = LandmarkMap.load(work_root() / MAP / 'landmarks.npz')
    x = lm.xyz if cfg.dim == 3 else lm.xyz[:, :2]
    t0 = time.perf_counter()
    e = Engine(LandmarkSet(x, views=boreas_views(lm)), cfg)
    print(f'built {len(e.map_tuples)} map tuples in {time.perf_counter() - t0:.1f} s; saved {path}')
    e.save(path)
    return e


def rot_err(A, B):
    d = A.shape[0]
    c = np.trace(A.T @ B)
    c = (c - 1) / 2 if d == 3 else c / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for name, g in list(df.groupby('set')) + [('all', df)]:
        inmap = g[g.in_map]
        out[name] = dict(n=int(len(g)), in_map=int(len(inmap)), answered=int(g.answered.sum()),
                         found_place=int(inmap.place.sum()), found_2m5d=int(inmap.found.sum()),
                         wrong=int((inmap.answered & ~inmap.place).sum()),
                         not_in_map_answered=int((~g.in_map & g.answered).sum()),
                         candidates_median=float(g.candidates.median()),
                         true_group_found=int((inmap.get('true_group_rank', pd.Series(-1, index=inmap.index)) >= 0).sum()),
                         false_count_max=int(g.get('false_group_count', pd.Series(0, index=g.index)).max()),
                         candidates_per_probe=float(g.candidates.sum() / max(g.probes.sum(), 1)),
                         time_ms_median=float(g.time_ms.median()), time_ms_p90=float(g.time_ms.quantile(0.9)),
                         scale_rel_err_median=float((np.abs(inmap.s - inmap.s_true) / inmap.s_true)[inmap.place].median())
                         if inmap.place.any() else float('nan'))
        if 'tuples_true_exist' in inmap:
            out[name].update(tuple_recall=float(inmap.tuples_true_found.sum() / max(inmap.tuples_true_exist.sum(), 1)),
                             tuples_true_exist_median=float(inmap.tuples_true_exist.median()),
                             correct_candidates_median=float(inmap.correct_candidates.median()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--config', type=Path, default=Path('configs/boreas/engine.toml'))
    ap.add_argument('--method', default='ours_engine')
    ap.add_argument('--cfg', action='append', default=[], help='EngineConfig field=JSON value (repeatable)')
    ap.add_argument('--dim', type=int, default=3)
    ap.add_argument('--scale', type=float, nargs='+', default=[1.0],
                    help='query objects multiplied by this factor; several: one CSV per factor (<name>_s<f>)')
    ap.add_argument('--run', default='vote-val')
    ap.add_argument('--sets', nargs='*', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu-gb', type=float, default=5.0)
    ap.add_argument('--keep', type=float, default=1.0,
                    help='random share of the query objects kept (subset of prob_vote.py --keep: seed 0 and uid)')
    ap.add_argument('--level', choices=['none', 'gt'], default='none',
                    help="DIAGNOSIS ONLY: 'gt' levels the query objects with the ground-truth roll and pitch (stand-in "
                         "for an IMU vertical; heading and position stay unknown to the engine)")
    ap.add_argument('--recall', action='store_true',
                    help='tuple recall: share of query tuples whose true map tuple exists and is among the candidates')
    a = ap.parse_args()
    p = tomllib.loads(a.config.read_text())['methods'][a.method]
    ecfg = dict(p.get('engine', {}))
    for kv in a.cfg:
        k, v = kv.split('=', 1)
        if k == 'extra':
            ecfg['extra'] = {**ecfg.get('extra', {}), **json.loads(v)}
        else:
            ecfg[k] = json.loads(v)
    ecfg['dim'] = a.dim
    ecfg['extra'] = {'keep_votes': bool(a.recall), **ecfg.get('extra', {})}   # per-candidate copies only for recall
    cfg = config_from_dict(ecfg)
    limit_gpu_memory(a.gpu_gb)
    out_dir = work_root() / 'demos' / 'boreas' / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    eng = engine_for(cfg, work_root() / 'demos' / 'boreas' / 'engine')
    eng.warmup()
    ext = CachedExtractor(make_extractor(p['landmarks'], **p.get('landmark_params', {})))
    ref = pd.read_json(work_root() / 'runs' / a.run / 'results' / 'ours_vote.jsonl', lines=True)
    if a.sets:
        ref = ref[ref.set.isin(a.sets)]
    if a.limit:
        ref = ref.iloc[:a.limit]
    if a.recall:                                           # keys of the map tuples (vertex sets)
        mt = np.sort(eng.map_tuples, 1)

        def keys(t):                                       # one opaque key per sorted vertex set
            t = np.ascontiguousarray(t, dtype=np.int64)
            return t.view(np.dtype((np.void, 8 * t.shape[1]))).ravel()
        map_keys = np.unique(keys(mt))
        from scipy.spatial import cKDTree
        tree = cKDTree(eng.map.x)
        from ellipse_recog.core.tuples import query_pool
    for factor in a.scale:
        name = a.name if len(a.scale) == 1 else f'{a.name}_s{factor:g}'
        rows = []
        for _, r in ref.iterrows():
            lm = Landmarks.load(ext.path(r['uid']))
            x = lm.xyz.astype(np.float64)
            if a.keep < 1:                                 # the subsets of prob_vote.py --keep (seed 0)
                rng = np.random.default_rng([0, int(r['uid'][:8], 16)])
                x = x[np.sort(rng.choice(len(x), int(round(a.keep * len(x))), replace=False))]
            G = np.asarray(r['gt'], float).reshape(4, 4)
            Rg, tg = G[:3, :3], G[:3, 3]
            Lv = np.eye(3)
            if a.level == 'gt':                            # diagnosis: query frame levelled (z up), heading kept
                yaw = np.arctan2(Rg[1, 0], Rg[0, 0])
                Lv = np.array([[np.cos(-yaw), -np.sin(-yaw), 0], [np.sin(-yaw), np.cos(-yaw), 0], [0, 0, 1.0]]) @ Rg
                x = x @ Lv.T
            x = x[:, :a.dim] * factor
            t0 = time.perf_counter()
            res = eng.localize(LandmarkSet(x))
            dt = time.perf_counter() - t0
            if a.level == 'gt' and res.R is not None:      # estimate of the levelled frame -> lidar frame
                res.R = res.R @ Lv
            Rl = Rg @ Lv.T                                 # true rotation of the (levelled) query frame
            if a.dim == 2:
                yaw = np.arctan2(Rg[1, 0], Rg[0, 0])
                Rg, tg = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]), tg[:2]
            row = dict(query=r['uid'], set=r['set'], label=r['label'], in_map=r['label'] != 'absent',
                       part='tune', answered=bool(res.accepted), n=res.n, count=res.count, score=res.score,
                       time_ms=1e3 * dt, time_idle=False, s_true=1.0 / factor, **{k: v for k, v in res.stats.items()},
                       **{f't_{k}': 1e3 * v for k, v in res.timing.items()})
            if a.recall and len(x) >= 8:
                d_, nn_ = tree.query(x @ Rl.T + tg)
                ok_ = d_ <= cfg.count_radius
                pool = query_pool(x, cfg)
                has = ok_[pool].all(1)
                exists = np.zeros(len(pool), bool)
                if has.any():
                    exists[has] = np.isin(keys(np.sort(nn_[pool[has]], 1)), map_keys)
                hit = np.zeros(len(pool), bool)
                v = res.votes
                if v and len(v.get('q_tuple', [])):
                    qt, mtv = np.asarray(v['q_tuple']), np.asarray(v['m_tuple'])
                    corr = (ok_[qt] & (nn_[qt] == mtv)).all(1)
                    row_correct = int(corr.sum())
                    if corr.any():                         # query tuples (as vertex sets) with a correct candidate
                        pk = {tuple(sorted(t)): i for i, t in enumerate(pool.tolist())}
                        for t_ in qt[corr].tolist():
                            i = pk.get(tuple(sorted(t_)))
                            if i is not None:
                                hit[i] = True
                else:
                    row_correct = 0
                row.update(tuples_true_exist=int(exists.sum()), tuples_true_found=int((hit & exists).sum()),
                           correct_candidates=row_correct)
            g = res.groups
            if len(g.get('count', [])):                       # diagnosis: the best group at the true place
                dist = np.linalg.norm(g['t'] - tg, axis=1)
                far = dist > 15.0                              # groups away from the true place (wrong if accepted)
                Rtop = g['R'][0] @ Lv if a.dim == 3 else g['R'][0]       # top group, lidar frame
                row.update(top_count=int(g['count'][0]), top_te=float(dist[0]), top_re=rot_err(Rtop, Rg),
                           far_count=int(g['count'][far].max()) if far.any() else 0)
                near = dist <= 2.0
                row.update(true_group_count=int(g['count'][near].max()) if near.any() else 0,
                           true_group_rank=int(np.argmax(near)) if near.any() else -1,
                           false_group_count=int(g['count'][~near].max()) if (~near).any() else 0)
            if res.accepted:
                row.update(te=float(np.linalg.norm(res.t - tg)), re=rot_err(res.R, Rg), s=res.s)
            else:
                row.update(te=np.inf, re=np.inf, s=np.nan)
            row['place'] = row['answered'] and row['te'] <= 15.0
            row['found'] = row['answered'] and row['te'] <= 2.0 and row['re'] <= 5.0
            row['wrong'] = row['answered'] and not (row['in_map'] and row['place'])
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f'{name}.csv', index=False)
        summ = summarise(df)
        (out_dir / f'{name}.summary.json').write_text(json.dumps(dict(
            name=name, dim=a.dim, scale=factor, cfg=config_to_dict(cfg), split='validation (tune)', sets=summ),
            indent=1, default=str))
        s = summ['all']
        print(f"{name}: found {s['found_place']}/{s['in_map']} (2m5d {s['found_2m5d']}), wrong {s['wrong']}, "
              f"not-in-map answered {s['not_in_map_answered']}/{s['n'] - s['in_map']}, candidates/probe "
              f"{s['candidates_per_probe']:.1f}, median {s['time_ms_median']:.1f} ms; a group at the true place in "
              f"{s['true_group_found']}, largest false count {s['false_count_max']}, scale error {s['scale_rel_err_median']:.4f}")
        if 'tuple_recall' in s:
            print(f"  tuple recall {s['tuple_recall']:.3f} (query tuples with a true map tuple: median "
                  f"{s['tuples_true_exist_median']:.0f}), correct candidates median {s['correct_candidates_median']:.0f}")
        for k, v in summ.items():
            if k != 'all':
                print(f"  {k}: found {v['found_place']}/{v['in_map']} wrong {v['wrong']} absent-answered "
                      f"{v['not_in_map_answered']} median {v['time_ms_median']:.1f} ms")




if __name__ == '__main__':
    main()
