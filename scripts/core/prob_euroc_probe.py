"""EuRoC tune part (V1 maps and queries only): the engine with prob's covariance options, per group diagnosis.

Same sets, query frames and truth as the agent vio (``scripts/vio/probe.py``, ``sets.py``, ``run_engine.py``):
map = one V1 sequence, queries = windows of the other V1 sequences; the query frame is the body frame at the
window end, levelled by the VIO's own roll and pitch when ``vote_dof = 'gravity'``, and centred on the landmark
centroid. Ground truth only scores. For every query and every group (best first, engine decision order) the
votes, count, pooled pairs and pose error are stored, so that the decision can be redone offline
(``prob_euroc_decide.py``) and the reason for a lost query is visible (true group cut from the 8 groups, true
group present but outscored, true group count low).

Covariance models (``--cov``): 'export' (OKVIS conditional covariance, poses held fixed) x k^2 + floor^2 I;
'marginal' (``covariance_marginal.npz: cov_gauge``) x k^2 + floor^2 I; 'iso' sigma^2 I; 'range' isotropic
sigma = a + b * range (range from the window-end body position for queries, from the observing keyframes for
the map).

Usage:
  env -u PYTHONPATH uv run python scripts/core/prob_euroc_probe.py --name r_count --set vote_weight='"count"'
  env -u PYTHONPATH uv run python scripts/core/prob_euroc_probe.py --name g_lik --set vote_dof='"gravity"' \
      vote_weight='"likelihood"' extra.max_tilt_deg=10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'vio'))
import euroc as E  # noqa: E402
from run_engine import level  # noqa: E402
from sets import Seq, build_map, build_query  # noqa: E402
from ellipse_recog.core.engine import Engine, config_from_dict, limit_gpu_memory  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402

OUT = REPO / 'data/work/demos/prob/euroc'
V1 = ['V1_01_easy', 'V1_02_medium', 'V1_03_difficult']
_MARG: dict[str, dict] = {}


def overrides(d: dict, kvs: list[str]) -> None:
    for kv in kvs:
        k, v = kv.split('=', 1)
        if k.startswith('extra.'):
            d.setdefault('extra', {})[k[6:]] = json.loads(v)
        else:
            d[k] = json.loads(v)


def marginal(seq: Seq, rows: np.ndarray, key: str = 'cov_gauge') -> np.ndarray:
    """Marginal covariance (gauge fixed at the first state) of export rows; NaN where none."""
    if seq.seq not in _MARG:
        z = np.load(E.okvis_dir(seq.seq) / 'covariance_marginal.npz')
        pos = {int(i): k for k, i in enumerate(z['ids'])}
        idx = np.array([pos.get(int(i), -1) for i in seq.ex['lm_id']])
        C = np.full((len(idx), 3, 3), np.nan)
        ok = (idx >= 0)
        C[ok] = z[key][idx[ok]]
        C[ok & ~z['valid'][np.maximum(idx, 0)]] = np.nan
        _MARG[seq.seq] = C
    return _MARG[seq.seq][rows]


def map_ranges(seq: Seq, rows: np.ndarray) -> np.ndarray:
    """Median distance of each map landmark (export rows) from the keyframe positions that observed it."""
    ex = seq.ex
    pos = E.interp_poses(ex['traj_t'], ex['traj_T'], ex['obs_t'])[:, :3, 3]
    d = np.linalg.norm(ex['lm_x'][ex['obs_lm']] - pos, axis=1)
    out = np.full(len(ex['lm_id']), np.nan)
    df = pd.DataFrame(dict(lm=ex['obs_lm'], d=d)).dropna()
    med = df.groupby('lm').d.median()
    out[med.index.values] = med.values
    return out[rows]


def landmark_cov(model: dict, seq: Seq, rows: np.ndarray, cov_export: np.ndarray, rng: np.ndarray) -> np.ndarray:
    """Covariance (n, 3, 3) of landmarks (export rows) in the frame of ``cov_export``; R rotates W into it."""
    kind, k, floor = model['cov'], float(model.get('k', 1.0)), float(model.get('floor', 0.0))
    I = np.eye(3)
    if kind == 'export':
        return k * k * cov_export + floor ** 2 * I
    if kind == 'iso':
        return np.broadcast_to(float(model['sigma']) ** 2 * I, cov_export.shape).copy()
    if kind == 'range':
        s = float(model['a']) + float(model['b']) * rng
        return s[:, None, None] ** 2 * I
    raise ValueError(kind)


def run(a, cfg_d, sd, model):
    limit_gpu_memory(a.gpu_gb)
    cfg_d = dict(cfg_d)
    cfg_d['accept_count'], cfg_d['accept_slope'] = 0.0, 0.0
    cfg_d.setdefault('extra', {})['keep_votes'] = True
    cfg = config_from_dict(cfg_d)
    names = sorted(set(a.maps + a.queries + a.absent))
    S = {s: Seq(s, 'okvis') for s in names}
    out = []
    for mp in a.maps + a.absent:
        in_map = mp in a.maps
        m = build_map(S[mp], sd)
        rows_m = m.meta['rows']
        if model['cov'] == 'marginal':
            cw = marginal(S[mp], rows_m)
            bad = ~np.isfinite(cw).all((1, 2))
            cw[bad] = m.cov[bad]                               # no marginal: conditional
            m.cov = float(model.get('k', 1.0)) ** 2 * cw + float(model.get('floor', 0.0)) ** 2 * np.eye(3)
        else:
            m.cov = landmark_cov(model, S[mp], rows_m, m.cov, map_ranges(S[mp], rows_m))
        t0 = time.perf_counter()
        eng = Engine(m, cfg)
        print(f'map {mp}: {len(m)} landmarks, {len(eng.map_tuples)} tuples, {time.perf_counter() - t0:.1f} s', flush=True)
        tree = cKDTree(m.x)
        for b in a.queries:
            if b == mp:
                continue
            ends = S[b].window_ends(float(sd.get('T', 3.0)), float(a.stride), sd.get('version', 'final'))[::a.every]
            for t_end in ends:
                q = build_query(S[b], t_end, sd, S[mp])
                if q is None or len(q.set) < 8 or (in_map and q.true_T is None):
                    continue
                Tt = q.true_T if in_map else np.full((4, 4), np.nan)
                if in_map:
                    dd, jj = tree.query(E.apply(Tt, q.set.x))
                else:
                    dd, jj = np.full(len(q.set), np.inf), np.full(len(q.set), -1)
                x, cov = q.set.x, q.set.cov
                if model['cov'] == 'marginal':
                    R = E.inv(q.T_WS)[:3, :3]
                    cw = marginal(S[b], q.lm_rows)
                    ok = np.isfinite(cw).all((1, 2))
                    cwb = np.where(ok[:, None, None], R @ np.nan_to_num(cw) @ R.T, cov)
                    cov = float(model.get('k', 1.0)) ** 2 * cwb + float(model.get('floor', 0.0)) ** 2 * np.eye(3)
                else:
                    cov = landmark_cov(model, S[b], q.lm_rows, cov, np.linalg.norm(x, axis=1))
                if a.keep < 1:
                    rng = np.random.default_rng([a.seed, int(t_end % (1 << 31))])
                    sub = np.sort(rng.choice(len(x), max(int(round(a.keep * len(x))), 0), replace=False))
                    x, cov, dd, jj = x[sub], cov[sub], dd[sub], jj[sub]
                    if len(x) < 8:
                        continue
                if cfg.vote_dof == 'gravity':
                    L = level(q.T_WS[:3, :3])
                    x, cov = x @ L.T, L @ cov @ L.T
                    TL = np.eye(4)
                    TL[:3, :3] = L.T
                    Tt = Tt @ TL
                if sd.get('center', True):
                    c = x.mean(0)
                    x = x - c
                    Tc = np.eye(4)
                    Tc[:3, 3] = c
                    Tt = Tt @ Tc
                res = eng.localize(LandmarkSet(x=x, cov=cov))
                v = res.votes or {}
                ncorr = ncand = 0
                if in_map and len(v.get('t', [])):
                    qt, mt = np.asarray(v['q_tuple']), np.asarray(v['m_tuple'])
                    corr = ((jj[qt] == mt) & (dd[qt] < 0.1)).all(1)
                    ncorr, ncand = int(corr.sum()), len(corr)
                g = res.groups or {}
                te, re = [], []
                for k in range(len(g.get('count', []))):
                    if in_map:
                        te.append(float(np.linalg.norm(np.asarray(g['t'][k]) - Tt[:3, 3])))
                        re.append(float(E.rot_angle_deg(Tt[:3, :3].T @ np.asarray(g['R'][k]))))
                    else:
                        te.append(float('inf'))
                        re.append(float('inf'))
                out.append(dict(query=f'{b}@{t_end}', map=mp, seq=b, in_map=in_map, n=len(x),
                                found_again=float((dd < 0.1).mean()),
                                candidates=int(res.stats.get('candidates', 0)), gated=int(res.stats.get('gated', -1)),
                                fits=int(res.stats.get('fits', 0)), correct=ncorr, cand_kept=ncand,
                                votes=[float(z) for z in g.get('votes', [])], count=[int(z) for z in g.get('count', [])],
                                pairs=[int(z) for z in g.get('pairs', [])], te=te, re=re,
                                score=float(res.score), accepted=bool(res.accepted),
                                time_ms=1e3 * sum(res.timing.values())))
    return out


def summary(rows, name):
    d = pd.DataFrame(rows)
    d = d[d.in_map]
    at = lambda te, re: [(t <= 0.25 and r <= 5) for t, r in zip(te, re)]
    any_ok = d.apply(lambda r: any(at(r.te, r.re)), axis=1)
    best_ok = d.apply(lambda r: len(r.te) > 0 and at(r.te[:1], r.re[:1])[0], axis=1)
    lost = d[any_ok & ~best_ok]
    why = []
    for r in lost.itertuples():
        k = [i for i, ok in enumerate(at(r.te, r.re)) if ok][0]
        why.append((r.count[k], r.count[0], r.votes[k] / max(r.votes[0], 1e-12), r.te[0], r.re[0]))
    w = np.array(why) if why else np.zeros((0, 5))
    print(f'[{name}] queries {len(d)}, n median {d.n.median():.0f}, candidates median {d.candidates.median():.0f}, '
          f'>=1 correct {np.mean(d.correct > 0):.2f}, any group at truth {any_ok.mean():.3f}, best group at truth '
          f'{best_ok.mean():.3f}, time median {d.time_ms.median():.0f} ms (under load)')
    if len(w):
        print(f'  lost with a true group: {len(w)}; true count median {np.median(w[:, 0]):.0f} vs chosen count '
              f'{np.median(w[:, 1]):.0f}; true/chosen votes median {np.median(w[:, 2]):.2f}; chosen group te median '
              f'{np.median(w[:, 3]):.2f} m, re median {np.median(w[:, 4]):.1f} deg')
    return dict(name=name, queries=len(d), any=float(any_ok.mean()), best=float(best_ok.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--cfg', default='configs/euroc/radius.toml')
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--sets', nargs='*', default=[])
    ap.add_argument('--cov', default='export', help='export | marginal | iso | range')
    ap.add_argument('--k', type=float, default=1.0)
    ap.add_argument('--floor', type=float, default=0.013)
    ap.add_argument('--sigma', type=float, default=0.02)
    ap.add_argument('--a', type=float, default=0.01)
    ap.add_argument('--b', type=float, default=0.01)
    ap.add_argument('--maps', nargs='*', default=['V1_01_easy'])
    ap.add_argument('--queries', nargs='*', default=['V1_02_medium', 'V1_03_difficult'])
    ap.add_argument('--absent', nargs='*', default=[], help='maps of another place (queries not in map)')
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--stride', type=float, default=2.0)
    ap.add_argument('--keep', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu-gb', type=float, default=2.4)
    a = ap.parse_args()
    d = tomllib.loads((REPO / a.cfg).read_text())
    cfg_d, sd = d['engine'], d.get('sets', {})
    overrides(cfg_d, a.set)
    overrides(sd, a.sets)
    model = dict(cov=a.cov, k=a.k, floor=a.floor, sigma=a.sigma, a=a.a, b=a.b)
    rows = run(a, cfg_d, sd, model)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(OUT / f'{a.name}.jsonl', orient='records', lines=True)
    (OUT / f'{a.name}.meta.json').write_text(json.dumps(dict(args=vars(a), engine=cfg_d, sets=sd, model=model), indent=1))
    summary(rows, a.name)


if __name__ == '__main__':
    main()
