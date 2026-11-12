"""The prob hooks inside the shared engine (core/engine.py) on Boreas validation: covariance gate and vote
weights with the LiDAR covariances of prob_sigma_range.py (query sigma(range), map object sigma, both
x ``--inflate``). Compares with the offline runs of prob_vote.py (same settings).

The evaluator reads ground truth only to score (as scripts/core/engine_eval.py). ``map_var_max`` (bound of
the map term in ``lookup_reach``) is set here in ``cfg.extra`` until the engine sets it itself.

Usage:
  env -u PYTHONPATH uv run python scripts/core/prob_engine_check.py --name e_cov_count --gate covariance
  env -u PYTHONPATH uv run python scripts/core/prob_engine_check.py --name e_cov_lik --gate covariance --weight likelihood
  env -u PYTHONPATH uv run python scripts/core/prob_engine_check.py --name e_cov_lik_llr --gate covariance --weight likelihood --decision likelihood
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prob_common import OUT, load_state, sigma_model
from ellipse_recog.boreas.paths import work_root
from ellipse_recog.core import uncertainty as U
from ellipse_recog.core.engine import Engine, config_from_dict, limit_gpu_memory
from ellipse_recog.core.types import LandmarkSet
from ellipse_recog.landmarks.base import CachedExtractor, Landmarks, make_extractor
from ellipse_recog.landmarks.map import LandmarkMap
from ellipse_recog.methods.ours_engine import boreas_views

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_eval import MAP, engine_for, rot_err      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--gate', default='covariance')
    ap.add_argument('--weight', default='count')
    ap.add_argument('--inflate', type=float, default=1.25)
    ap.add_argument('--decision', default='line', choices=['line', 'likelihood'])
    ap.add_argument('--log-odds', type=float, default=78.2, help='likelihood decision: threshold (prob_analyze.py)')
    ap.add_argument('--log-slope', type=float, default=0.009, help='likelihood decision: threshold slope per landmark')
    ap.add_argument('--pf', type=float, default=0.4, help='likelihood decision: p_found')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gpu-gb', type=float, default=2.5)
    ap.add_argument('--chunk', type=int, default=64, help='probes per lookup (GPU memory)')
    ap.add_argument('--reach-max', type=float, default=1.6, help='cap of the lookup reach (prob_vote.py: grid 1.6)')
    a = ap.parse_args()
    limit_gpu_memory(a.gpu_gb)
    base = engine_for(config_from_dict({}), work_root() / 'demos' / 'boreas' / 'engine')    # cached map tuples
    sa, sb, sig_map = sigma_model()
    lm = LandmarkMap.load(work_root() / MAP / 'landmarks.npz')
    cov_m = U.isotropic_cov(sig_map * a.inflate, 3)
    cfg = config_from_dict(dict(gate=a.gate, vote_weight=a.weight, decision=a.decision, log_odds_threshold=a.log_odds,
                                extra={'prior_in_map': 0.05, 'lookup_chunk': a.chunk, 'reach_max': a.reach_max,
                                       'p_found': a.pf, 'log_odds_slope': a.log_slope}))
    t0 = time.perf_counter()
    eng = Engine(LandmarkSet(lm.xyz, cov=cov_m, views=boreas_views(lm)), cfg, tuples=base.map_tuples,
                 hashes=base.map_hashes)
    if eng.Sm is not None:
        cfg.extra['map_var_max'] = float(torch.quantile(U.max_eigenvalue(eng.Sm.double())[:1_000_000], 0.999))
    print(f'engine with map covariances in {time.perf_counter() - t0:.1f} s; map_var_max {cfg.extra.get("map_var_max")}',
          flush=True)
    eng.warmup()
    ext = CachedExtractor(make_extractor('objects', max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0))
    ref = pd.read_json(work_root() / 'runs' / 'vote-val' / 'results' / 'ours_vote.jsonl', lines=True)
    if a.limit:
        ref = ref.groupby('set').head(a.limit)
    rows = []
    for k, (_, r) in enumerate(ref.iterrows()):
        x = Landmarks.load(ext.path(r['uid'])).xyz.astype(np.float64)
        cov_q = U.isotropic_cov(U.lidar_sigma(np.linalg.norm(x, axis=1), sa, sb) * a.inflate, 3)
        t1 = time.perf_counter()
        res = eng.localize(LandmarkSet(x, cov=cov_q))
        dt = time.perf_counter() - t1
        G = np.asarray(r['gt'], float).reshape(4, 4)
        row = dict(query=r['uid'], set=r['set'], in_map=r['label'] != 'absent', part='tune', answered=bool(res.accepted),
                   n=res.n, count=res.count, score=res.score, time_ms=1e3 * dt, **res.stats)
        te = float(np.linalg.norm(res.t - G[:3, 3])) if res.accepted else np.inf
        row.update(te=te, re=rot_err(res.R, G[:3, :3]) if res.accepted else np.inf)
        row['found'] = row['answered'] and row['in_map'] and te <= 15
        row['wrong'] = row['answered'] and not row['found']
        rows.append(row)
        if k % 100 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(ref)}; {load_state()}', flush=True)
    df = pd.DataFrame(rows)
    (OUT / 'results').mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'results' / f'{a.name}.csv', index=False)
    s = {st: dict(found=int(g.found.sum()), in_map=int(g.in_map.sum()), wrong=int((g.wrong & g.in_map).sum()),
                  e_answered=int((g.answered & ~g.in_map).sum()), n=len(g)) for st, g in df.groupby('set')}
    summ = dict(name=a.name, gate=a.gate, weight=a.weight, decision=a.decision, inflate=a.inflate, sets=s,
                found=int(df.found.sum()), wrong=int((df.wrong & df.in_map).sum()),
                e_answered=int((df.answered & ~df.in_map).sum()), candidates_median=float(df.candidates.median()),
                time_ms_median=float(df.time_ms.median()), machine=load_state())
    (OUT / 'results' / f'{a.name}.summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
