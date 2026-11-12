"""Covariance calibration of OKVIS2-X landmarks on the EuRoC tune part (V1 maps and V1 queries only).

Sets, tuples and query windows of the agent vio (``configs/euroc/radius.toml``, ``scripts/vio/sets.py``); every
ordered pair of V1 sequences (map a, queries of b, window ends every ``--stride`` s). Ground truth only labels
true pairs:

1. landmarks: a query landmark at the true pose and its mutual nearest map landmark within 0.2 m; share of
   these pairs inside the 95% gate (3 dof) of R S_q R^T + S_m;
2. true tuple pairs: a query tuple ordering whose 4 partners form a map tuple in the same order; share inside
   the 95% gate (6 dof) of S_q + S_m, for each covariance model and inflation factor k;
3. candidates per probe at equal recall: for each model (at its calibrated k) the share of true tuple pairs
   inside the gate and the number of map tuples inside it; a fixed ball whose radius keeps the same share of
   true pairs, and its number of map tuples. The ratio answers whether the covariance SHAPE adds anything
   over a tuned radius.

Covariance models: 'export' (conditional, poses held fixed) + floor 1.3 cm (vio's value); 'export' x k;
'marginal' (cov_gauge: marginal with the gauge fixed at the first state) x k; 'iso' sigma; 'range' isotropic
sigma = a + b r (r: query: distance from the body at the window end; map: median distance from the observing
keyframes); 'ray' sigma_across = c r, sigma_along = f c r (along the viewing ray of the body at the window end
for queries, of the median observing keyframe direction for the map); each model with a fitted factor k.

Usage: env -u PYTHONPATH uv run python scripts/core/prob_euroc_calib.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'vio'))
sys.path.insert(0, str(REPO / 'scripts' / 'core'))
import euroc as E  # noqa: E402
from sets import Seq, build_map, build_query  # noqa: E402
from prob_euroc_probe import marginal  # noqa: E402
from ellipse_recog.core import uncertainty as U  # noqa: E402
from ellipse_recog.core.engine import config_from_dict, limit_gpu_memory  # noqa: E402
from ellipse_recog.core.tuples import map_tuples, query_descriptors, query_pool  # noqa: E402
from ellipse_recog.gpu.torch_ops import DEV, ORD  # noqa: E402

OUT = REPO / 'data/work/demos/prob/euroc'
V1 = ['V1_01_easy', 'V1_02_medium', 'V1_03_difficult']
Q6, Q3 = U.chi2_quantile(0.95, 6), U.chi2_quantile(0.95, 3)


def observer_geometry(seq: Seq, rows: np.ndarray):
    """Median range and mean unit viewing direction (W) of each landmark from the keyframes that observed it."""
    ex = seq.ex
    pos = E.interp_poses(ex['traj_t'], ex['traj_T'], ex['obs_t'])[:, :3, 3]
    ok = np.isfinite(pos).all(1)
    v = ex['lm_x'][ex['obs_lm'][ok]] - pos[ok]
    d = np.linalg.norm(v, axis=1)
    df = pd.DataFrame(dict(lm=ex['obs_lm'][ok], d=d, ux=v[:, 0] / d, uy=v[:, 1] / d, uz=v[:, 2] / d))
    g = df.groupby('lm')
    rng = np.full(len(ex['lm_id']), np.nan)
    u = np.full((len(ex['lm_id']), 3), np.nan)
    med = g.d.median()
    rng[med.index.values] = med.values
    mu = g[['ux', 'uy', 'uz']].mean()
    u[mu.index.values] = mu.values / np.linalg.norm(mu.values, axis=1, keepdims=True)
    return rng[rows], u[rows]


def model_cov(name, p, base, marg, rng, ray):
    """Per-landmark covariance (n, 3, 3) of a model (before the factor k)."""
    I = np.eye(3)
    if name == 'export+floor':
        return base + p['floor'] ** 2 * I
    if name == 'export':
        return base
    if name == 'marginal':
        return np.where(np.isfinite(marg).all((1, 2))[:, None, None], np.nan_to_num(marg), base)
    if name == 'marginal+floor':
        return model_cov('marginal', p, base, marg, rng, ray) + p['floor'] ** 2 * I
    if name == 'iso':
        return np.broadcast_to(p['sigma'] ** 2 * I, base.shape).copy()
    if name == 'range':
        s = p['a'] + p['b'] * rng
        return s[:, None, None] ** 2 * I
    if name == 'ray':
        rr = ray[:, :, None] * ray[:, None, :]
        sa = p['c'] * rng
        return (sa ** 2)[:, None, None] * (I - rr) + ((p['f'] * sa) ** 2)[:, None, None] * rr
    raise ValueError(name)


def collect(a):
    """True landmark pairs and true tuple pairs with everything needed to evaluate any covariance model."""
    d = tomllib.loads((REPO / a.cfg).read_text())
    cfg, sd = config_from_dict(d['engine']), d.get('sets', {})
    S = {s: Seq(s, 'okvis') for s in V1}
    geo = {}
    lm_rows, tp_rows, probes = [], [], []
    for ma, qb in itertools.permutations(V1, 2):
        m = build_map(S[ma], sd)
        rows_m = m.meta['rows']
        T, H = map_tuples(m.x, m.views, cfg)
        lut = {tuple(r): i for i, r in enumerate(T.tolist())}
        if ma not in geo:
            geo[ma] = observer_geometry(S[ma], np.arange(len(S[ma].ex['lm_id'])))
        rng_m, ray_m = geo[ma][0][rows_m], geo[ma][1][rows_m]
        marg_m = marginal(S[ma], rows_m)
        tree = cKDTree(m.x)
        Hm = torch.as_tensor(H, device=DEV, dtype=torch.float32)
        ends = S[qb].window_ends(float(sd.get('T', 3.0)), a.stride, sd.get('version', 'final'))
        for t_end in ends:
            q = build_query(S[qb], t_end, sd, S[ma])
            if q is None or q.true_T is None or len(q.set) < 8:
                continue
            Tt = q.true_T
            p = E.apply(Tt, q.set.x)
            dist, j = tree.query(p, distance_upper_bound=0.2)
            jj = np.minimum(j, len(m.x) - 1)
            back = cKDTree(p).query(m.x[jj])[1]
            corr = np.where(np.isfinite(dist) & (back == np.arange(len(p))), j, -1)
            R_bw = E.inv(q.T_WS)[:3, :3]                           # world of b -> body
            marg_q = marginal(S[qb], q.lm_rows)
            marg_q = np.where(np.isfinite(marg_q).all((1, 2))[:, None, None], R_bw @ np.nan_to_num(marg_q) @ R_bw.T, np.nan)
            rng_q = np.linalg.norm(q.set.x, axis=1)
            ray_q = q.set.x / rng_q[:, None]
            Rq = Tt[:3, :3]
            has = corr >= 0
            lm_rows.append(dict(e=p[has] - m.x[corr[has]], Rq=np.broadcast_to(Rq, (int(has.sum()), 3, 3)),
                                qi=np.flatnonzero(has), mi=corr[has], key=(ma, qb, int(t_end))))
            pool = query_pool(q.set.x, cfg)
            if not len(pool):
                continue
            xq = torch.as_tensor(q.set.x, device=DEV)
            pl = torch.as_tensor(pool, device=DEV)
            h, length, ti, oi = query_descriptors(xq[pl], cfg)
            qv = pl[ti].gather(1, ORD[oi]).cpu().numpy()
            mid = corr[qv]
            okv = (mid >= 0).all(1)
            rows = np.array([lut.get(tuple(t), -1) if o else -1 for t, o in zip(mid.tolist(), okv)])
            # map tuples within 0.4 m of each probe (brute force over the map tuples; candidates per probe)
            hq = h.float()
            near = []
            for c in range(0, len(hq), 256):
                dd = torch.cdist(hq[c:c + 256], Hm)
                pi, mj = torch.nonzero(dd <= a.rmax, as_tuple=True)
                near.append(torch.stack([pi + c, mj, ], 1).cpu().numpy())
            near = np.concatenate(near) if near else np.zeros((0, 2), int)
            probes.append(dict(key=(ma, qb, int(t_end)), qv=qv, h=h.cpu().numpy(), true_row=rows, near=near))
            geo_key = (ma, qb, int(t_end))
            lm_rows[-1].update(q_x=q.set.x, q_cov=q.set.cov, q_marg=marg_q, q_rng=rng_q, q_ray=ray_q)
        geo[(ma, 'map')] = dict(x=m.x, cov=m.cov, marg=marg_m, rng=rng_m, ray=ray_m, T=T, H=H)
        for pr in probes:
            if pr['key'][0] == ma and pr['key'][1] == qb:
                pr['map'] = (ma, 'map')
        print(f'{ma} <- {qb}: {sum(1 for pr in probes if pr["key"][:2] == (ma, qb))} windows', flush=True)
    return lm_rows, probes, geo


def evaluate(models, lm_rows, probes, geo, ks, out):
    say = lambda s='': (print(s), out.append(s))
    # covariance per landmark, per model (before k), query side by window and map side by map
    res = {}
    for name, p in models:
        # 1. landmark pairs
        d2s = []
        for L, pr in zip(lm_rows, probes):
            g = geo[pr['map']]
            Cm = model_cov(name, p, g['cov'], g['marg'], g['rng'], g['ray'])[L['mi']]
            Cq = model_cov(name, p, L['q_cov'], L['q_marg'], L['q_rng'], L['q_ray'])[L['qi']]
            Rq = L['Rq']
            S = Rq @ Cq @ np.transpose(Rq, (0, 2, 1)) + Cm
            d2s.append(np.einsum('na,nab,nb->n', L['e'], np.linalg.inv(S), L['e']))
        d2l = np.concatenate(d2s)
        # 2. true tuple pairs and 3. candidates
        d2t, et, cand = [], [], []
        for L, pr in zip(lm_rows, probes):
            g = geo[pr['map']]
            Cm = torch.as_tensor(model_cov(name, p, g['cov'], g['marg'], g['rng'], g['ray']), device=DEV)
            Cq = torch.as_tensor(model_cov(name, p, L['q_cov'], L['q_marg'], L['q_rng'], L['q_ray']), device=DEV)
            xq = torch.as_tensor(L['q_x'], device=DEV)
            xm = torch.as_tensor(g['x'], device=DEV)
            qv = torch.as_tensor(pr['qv'], device=DEV)
            Tm = torch.as_tensor(g['T'], device=DEV).long()
            Sq = U.tuple_covariance(xq[qv], Cq[qv], 0.0, 'frame')
            h = torch.as_tensor(pr['h'], device=DEV)
            Hm = torch.as_tensor(g['H'], device=DEV)
            tr = pr['true_row']
            tp = np.flatnonzero(tr >= 0)
            if len(tp):
                Sm = U.tuple_covariance(xm[Tm[tr[tp]]], Cm[Tm[tr[tp]]], 0.0, 'frame')
                diff = Hm[tr[tp]] - h[tp]
                dd, _ = U.mahalanobis(diff, Sq[tp] + Sm)
                d2t.append(dd.cpu().numpy())
                et.append(diff.norm(dim=1).cpu().numpy())
            nr = pr['near']
            if len(nr):
                pi = torch.as_tensor(nr[:, 0], device=DEV)
                mj = torch.as_tensor(nr[:, 1], device=DEV)
                Sm = U.tuple_covariance(xm[Tm[mj]], Cm[Tm[mj]], 0.0, 'frame')
                diff = Hm[mj] - h[pi]
                dd, _ = U.mahalanobis(diff, Sq[pi] + Sm)
                cand.append(dict(n=len(h), d2=dd.cpu().numpy(), e=diff.norm(dim=1).cpu().numpy()))
            else:
                cand.append(dict(n=len(h), d2=np.zeros(0), e=np.zeros(0)))
        d2t, et = np.concatenate(d2t), np.concatenate(et)
        res[name] = dict(d2l=d2l, d2t=d2t, et=et, cand=cand)
    n_probes = sum(c['n'] for c in res[models[0][0]]['cand'])
    say(f'true landmark pairs (mutual nearest within 0.2 m) {len(res[models[0][0]]["d2l"])}; true tuple pairs '
        f'{len(res[models[0][0]]["d2t"])}; probes {n_probes}')
    et = res[models[0][0]]['et']
    say(f'descriptor error of true tuple pairs |h_q - h_m|: median {np.median(et):.3f} m, 90% {np.quantile(et, .9):.3f}, '
        f'95% {np.quantile(et, .95):.3f}')
    say('\n## share inside the 95% gate (landmarks: 3 dof; true tuple pairs: 6 dof), covariance x k')
    say('| model | landmarks k=1 | tuple pairs: ' + ' / '.join(f'k={k:g}' for k in ks) + ' | k for 95% of tuple pairs | median d2 (chi2_6: 5.35) |')
    say('|---|---:|---|---:|---:|')
    for name, p in models:
        r = res[name]
        kk = float(np.sqrt(np.quantile(r['d2t'], 0.95) / Q6))
        say(f"| {name} {json.dumps(p) if p else ''} | {np.mean(r['d2l'] <= Q3):.3f} | " +
            ' / '.join(f"{np.mean(r['d2t'] / k ** 2 <= Q6):.3f}" for k in ks) + f' | {kk:.2f} | {np.median(r["d2t"]):.2f} |')
    say('\n## candidates per probe at equal recall of the true tuple pairs (gate at its own k for 95%; ball of the same recall)')
    say(f'(map tuples within {RMAX:.2f} m of a probe are evaluated; a ball radius above it is cut)')
    say('| model | recall | gate: candidates per probe | ball radius (m) | ball: candidates per probe | ball / gate |')
    say('|---|---:|---:|---:|---:|---:|')
    for name, p in models:
        r = res[name]
        kk = float(np.sqrt(np.quantile(r['d2t'], 0.95) / Q6))
        for target in (0.80, 0.90, 0.95):
            kt = float(np.sqrt(np.quantile(r['d2t'], target) / Q6))
            rad = float(np.quantile(r['et'], target))
            ng = sum(int((c['d2'] / kt ** 2 <= Q6).sum()) for c in r['cand']) / n_probes
            nb = sum(int((c['e'] <= rad).sum()) for c in r['cand']) / n_probes
            say(f'| {name} | {target:.2f} | {ng:.1f} | {rad:.3f} | {nb:.1f} | {nb / max(ng, 1e-9):.1f} |')
    return res


RMAX = 0.4


def main():
    global RMAX
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/euroc/radius.toml')
    ap.add_argument('--stride', type=float, default=3.0)
    ap.add_argument('--rmax', type=float, default=0.4)
    ap.add_argument('--name', default='calib')
    ap.add_argument('--gpu-gb', type=float, default=2.4)
    a = ap.parse_args()
    RMAX = a.rmax
    limit_gpu_memory(a.gpu_gb)
    lm_rows, probes, geo = collect(a)
    models = [('export', {}), ('export+floor', dict(floor=0.013)), ('marginal', {}),
              ('marginal+floor', dict(floor=0.013)), ('iso', dict(sigma=0.02)), ('range', dict(a=0.005, b=0.01)),
              ('ray', dict(c=0.01, f=3.0))]
    out = []
    evaluate(models, lm_rows, probes, geo, (1, 1.5, 2, 3), out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{a.name}.md').write_text('\n'.join(out) + '\n')
    print('wrote', OUT / f'{a.name}.md')


if __name__ == '__main__':
    main()
