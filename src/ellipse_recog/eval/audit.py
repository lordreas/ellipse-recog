"""Landmark audit (plan section 9): can a landmark type support tuple retrieval at all?

Uses ground truth, involves no retrieval. Per query set:

- landmarks per frame;
- repeatability at 0.1, 0.2, 0.5 m: query landmarks with a map landmark within
  that distance after the ground-truth transform, and the reverse for map
  landmarks inside the query's sensing range;
- tuple survival: query tuples (selection rule of ``ours``) whose vertices all
  have map counterparts (within the verification radius), and whose
  counterpart tuple is in the index;
- feature rank: for ground-truth-matched landmarks, rank of the true match by
  cosine similarity among all map landmarks.

``python -m ellipse_recog.eval.audit --config <toml> --method <name> [--sets A B] [--limit 100]``
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..api import make_method
from ..tuplehash.index import tuple_pool
from .runner import RunConfig, SequenceCache, prepare_map, select_queries

DISTANCES = (0.1, 0.2, 0.5)


def audit_frame(method, rec) -> dict:
    lm = method.extract(rec.frame)
    out = {'n': len(lm)}
    if not len(lm):
        return out
    T = rec.T_map_lidar
    p = lm.xyz.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    d, nn = method.index.map_tree.query(p)
    for r in DISTANCES:
        out[f'rep_q_{r}'] = float(np.mean(d <= r))
    # reverse: map landmarks within the sensed range of this frame
    rng_max = float(np.max(np.linalg.norm(lm.xyz[:, :2], axis=1)))
    near = np.asarray(method.index.map_tree.query_ball_point(T[:3, 3], rng_max), int)
    if len(near):
        local = (method.lmap.xyz[near] - T[:3, 3]) @ T[:3, :3]
        zr = (local[:, 2] >= lm.xyz[:, 2].min() - 0.5) & (local[:, 2] <= lm.xyz[:, 2].max() + 0.5)
        near = near[zr]
    if len(near):
        dq, _ = cKDTree(p).query(method.lmap.xyz[near])
        for r in DISTANCES:
            out[f'rep_m_{r}'] = float(np.mean(dq <= r))
        out['map_in_range'] = int(len(near))
    # tuple survival
    f = method._features(lm.features, len(lm))
    if method.params.get('query_pool', 'ported') == 'ported':
        tuples = tuple_pool(lm.xyz.astype(np.float64), f, method.desc, method.cfg, 'geometry', query=True)
    else:
        from ..methods.ours import _map_rule_pool
        tuples = _map_rule_pool(method.params['query_cap'])(lm.xyz.astype(np.float64), f, method.desc, method.cfg,
                                                           'geometry')
    out['query_tuples'] = int(len(tuples))
    if len(tuples):
        vr = method.cfg.verification_radius
        matched = d <= vr
        all_matched = matched[tuples].all(1)
        out['tuple_vertices_matched'] = float(all_matched.mean())
        index_set = method._tuple_set
        cnt = 0
        for t in tuples[all_matched]:
            key = tuple(sorted(int(nn[i]) for i in t))
            cnt += key in index_set
        out['tuple_survival'] = cnt / len(tuples)
        out['tuples_surviving'] = cnt
    # feature rank
    name = method.params.get('feature')
    if name and name in lm.features and name in method.lmap.features:
        qf = lm.features[name]
        mf = np.nan_to_num(method.lmap.features[name])
        good = (d <= 0.2) & np.isfinite(qf).all(1) & np.isfinite(method.lmap.features[name][nn]).all(1)
        if good.any():
            sims = np.nan_to_num(qf[good]) @ mf.T
            true = sims[np.arange(good.sum()), nn[good]]
            rank = 1 + (sims > true[:, None]).sum(1)
            out['feat_rank_med'] = float(np.median(rank))
            out['feat_rank1'] = float(np.mean(rank == 1))
            out['feat_rank10'] = float(np.mean(rank <= 10))
            out['feat_matched'] = int(good.sum())
    return out


def run_audit(cfg: RunConfig, method_name: str, out_dir: Path, log=print) -> pd.DataFrame:
    params = dict(cfg.methods[method_name])
    method = make_method(params.pop('method', method_name), params)
    method.name = method_name
    seqs = SequenceCache(cfg.roots()[0])
    prepare_map(method, cfg, seqs, log)
    method._tuple_set = set(map(tuple, np.sort(method.index.tuples, axis=1).tolist()))
    queries = select_queries(cfg)
    rows = []
    t0 = time.time()
    for k, (_, q) in enumerate(queries.iterrows()):
        seq = seqs(q['sequence'])
        if not seq.has_frame(int(q['lidar_stamp'])):
            continue
        rec = seq.record(int(q['lidar_stamp']), with_image=method.needs_images_for_map())
        rows.append({'set': q['set'], 'uid': q['uid'], **audit_frame(method, rec)})
        if k % 50 == 0:
            log(f'audit {k}/{len(queries)} {time.time() - t0:.0f} s')
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f'{method_name}.csv', index=False)
    summary = df.drop(columns=['uid']).groupby('set').mean(numeric_only=True)
    summary['frames'] = df.groupby('set').size()
    info = {'method': method_name, 'config': method.config(), 'map_landmarks': int(len(method.lmap)),
            'index_tuples': int(len(method.index.tuples))}
    (out_dir / f'{method_name}.json').write_text(json.dumps({**info, 'summary': summary.reset_index().to_dict('records')},
                                                            indent=1, default=float))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--method', nargs='+', required=True)
    ap.add_argument('--sets', nargs='*')
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    cfg = RunConfig.load(a.config)
    if a.sets:
        cfg.sets = a.sets
    cfg.limit = a.limit
    out = a.out or cfg.roots()[1] / 'audit'
    for m in a.method:
        s = run_audit(cfg, m, out)
        print(f'== {m}')
        print(s.round(3).T.to_string())


if __name__ == '__main__':
    main()
