"""Covariance calibration of OKVIS2-X landmarks on the EuRoC tune part (V1 maps and V1 queries only).

Sets, tuples and query windows of the agent vio (``configs/euroc/radius.toml``, ``scripts/vio/sets.py``); every
ordered pair of V1 sequences (map a, queries of b, window ends every ``--stride`` s). Ground truth only labels
true pairs:

1. landmarks: a query landmark at the true pose and its mutual nearest map landmark within 0.2 m; share inside
   the 95% gate (3 dof) of R S_q R^T + S_m;
2. true tuple pairs: a query tuple ordering whose 4 partners form a map tuple in the same order; share inside
   the 95% gate (6 dof) of S_q + S_m, per covariance model and inflation factor k;
3. candidates per probe at equal recall of the true tuple pairs: the gate of each model (at the k that gives the
   recall) against a fixed ball with the same recall. Counted on a random sample of ``--probes`` probes per
   window against all map tuples (GPU, in chunks), reduced to counts at once.

Memory (2026-11-12, after the host crashes): nothing grows with the number of windows except the true pairs and
the sampled probes; pairs (probe, map tuple) exist only per chunk on the GPU. Run under
``scripts/tools/mem_run.sh 10``.

Covariance models: 'export' (conditional, poses held fixed); 'export+floor' (+ 1.3 cm, vio's value); 'marginal'
(``cov_gauge``: marginal, gauge fixed at the first state); 'marginal+floor'; 'iso' sigma; 'range' isotropic
sigma = a + b r; 'ray' sigma_across = c r, sigma_along = f c r (r and the ray: query from the body at the window
end, map from the observing keyframes). Every model gets a fitted factor k.

Usage: scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/core/prob_euroc_calib.py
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
TARGETS = (0.80, 0.90, 0.95)
MODELS = [('export', {}), ('export+floor', dict(floor=0.013)), ('marginal', {}),
          ('marginal+floor', dict(floor=0.013)), ('iso', dict(sigma=0.02)), ('range', dict(a=0.005, b=0.01)),
          ('ray', dict(c=0.01, f=3.0)), ('range', dict(a=0.0, b=0.01)), ('range', dict(a=0.01, b=0.005)),
          ('ray', dict(c=0.01, f=1.5)), ('ray', dict(c=0.01, f=6.0))]


def observer_geometry(seq: Seq):
    """Median range and mean unit viewing direction (W) of every landmark from the frames that observed it."""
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
    return rng, u


def model_cov(name, p, base, marg, rng, ray):
    """Per-landmark covariance (n, 3, 3) of a model (before the factor k)."""
    I = np.eye(3)
    if name == 'export':
        return base
    if name == 'export+floor':
        return base + p['floor'] ** 2 * I
    if name == 'marginal':
        return np.where(np.isfinite(marg).all((1, 2))[:, None, None], np.nan_to_num(marg), base)
    if name == 'marginal+floor':
        return model_cov('marginal', p, base, marg, rng, ray) + p['floor'] ** 2 * I
    if name == 'iso':
        return np.broadcast_to(p['sigma'] ** 2 * I, base.shape).copy()
    if name == 'range':
        s = p['a'] + p['b'] * np.nan_to_num(rng, nan=3.0)
        return s[:, None, None] ** 2 * I
    if name == 'ray':
        u = np.nan_to_num(ray)
        rr = u[:, :, None] * u[:, None, :]
        sa = p['c'] * np.nan_to_num(rng, nan=3.0)
        return (sa ** 2)[:, None, None] * (I - rr) + ((p['f'] * sa) ** 2)[:, None, None] * rr
    raise ValueError(name)


def collect(a, cfg, sd):
    """Windows with their query landmarks, true pairs and a sample of probes (no candidate pairs kept)."""
    S = {s: Seq(s, 'okvis') for s in V1}
    geo_seq = {s: observer_geometry(S[s]) for s in V1}
    maps, wins = {}, []
    rs = np.random.default_rng(0)
    for ma, qb in itertools.permutations(V1, 2):
        if ma not in maps:
            m = build_map(S[ma], sd)
            rows_m = m.meta['rows']
            T, H = map_tuples(m.x, m.views, cfg)
            maps[ma] = dict(x=m.x, cov=m.cov, marg=marginal(S[ma], rows_m), rng=geo_seq[ma][0][rows_m],
                            ray=geo_seq[ma][1][rows_m], T=T, H=H, lut={tuple(r): i for i, r in enumerate(T.tolist())},
                            tree=cKDTree(m.x))
        M = maps[ma]
        ends = S[qb].window_ends(float(sd.get('T', 3.0)), a.stride, sd.get('version', 'final'))
        if a.windows:
            ends = ends[:a.windows]
        for t_end in ends:
            q = build_query(S[qb], t_end, sd, S[ma])
            if q is None or q.true_T is None or len(q.set) < 8:
                continue
            pool = query_pool(q.set.x, cfg)
            if not len(pool):
                continue
            Tt = q.true_T
            p = E.apply(Tt, q.set.x)
            dist, j = M['tree'].query(p, distance_upper_bound=0.2)
            jj = np.minimum(j, len(M['x']) - 1)
            back = cKDTree(p).query(M['x'][jj])[1]
            corr = np.where(np.isfinite(dist) & (back == np.arange(len(p))), j, -1)
            R_bw = E.inv(q.T_WS)[:3, :3]                               # world of b -> body
            mq = marginal(S[qb], q.lm_rows)
            mq = np.where(np.isfinite(mq).all((1, 2))[:, None, None], R_bw @ np.nan_to_num(mq) @ R_bw.T, np.nan)
            rng_q = np.linalg.norm(q.set.x, axis=1)
            with torch.no_grad():
                xq = torch.as_tensor(q.set.x, device=DEV)
                pl = torch.as_tensor(pool, device=DEV)
                h, _, ti, oi = query_descriptors(xq[pl], cfg)
                qv = pl[ti].gather(1, ORD[oi]).cpu().numpy()
                h = h.cpu().numpy()
            mid = corr[qv]
            okv = (mid >= 0).all(1)
            true_row = np.array([M['lut'].get(tuple(t), -1) if o else -1 for t, o in zip(mid.tolist(), okv)])
            tp = np.flatnonzero(true_row >= 0)
            sample = np.sort(rs.choice(len(h), min(a.probes, len(h)), replace=False))
            has = corr >= 0
            wins.append(dict(map=ma, qseq=qb, t_end=int(t_end), x=q.set.x, cov=q.set.cov, marg=mq, rng=rng_q,
                             ray=q.set.x / rng_q[:, None], Rq=Tt[:3, :3], e=p[has] - M['x'][corr[has]],
                             lq=np.flatnonzero(has), lm=corr[has], tq=qv[tp], th=h[tp], trow=true_row[tp],
                             sq=qv[sample], sh=h[sample], nprobes=len(h)))
        print(f'{ma} <- {qb}: {sum(1 for w in wins if (w["map"], w["qseq"]) == (ma, qb))} windows', flush=True)
    for M in maps.values():
        del M['lut'], M['tree']
    return maps, wins


def covs(name, p, W, M):
    Cq = model_cov(name, p, W['cov'], W['marg'], W['rng'], W['ray'])
    Cm = model_cov(name, p, M['cov'], M['marg'], M['rng'], M['ray'])
    return Cq, Cm


@torch.no_grad()
def true_pairs(name, p, maps, wins):
    """d2 of the true landmark pairs (3 dof) and of the true tuple pairs (6 dof); descriptor errors."""
    d2l, d2t, et = [], [], []
    for W in wins:
        M = maps[W['map']]
        Cq, Cm = covs(name, p, W, M)
        Rq = W['Rq']
        S = Rq @ Cq[W['lq']] @ Rq.T + Cm[W['lm']]
        d2l.append(np.einsum('na,nab,nb->n', W['e'], np.linalg.inv(S), W['e']))
        if not len(W['trow']):
            continue
        xq, xm = torch.as_tensor(W['x'], device=DEV), torch.as_tensor(M['x'], device=DEV)
        cq, cm = torch.as_tensor(Cq, device=DEV), torch.as_tensor(Cm, device=DEV)
        tq = torch.as_tensor(W['tq'], device=DEV)
        mt = torch.as_tensor(M['T'][W['trow']], device=DEV).long()
        Sq = U.tuple_covariance(xq[tq], cq[tq], 0.0, 'frame')
        Sm = U.tuple_covariance(xm[mt], cm[mt], 0.0, 'frame')
        diff = torch.as_tensor(M['H'][W['trow']] - W['th'], device=DEV)
        dd, _ = U.mahalanobis(diff, Sq + Sm)
        d2t.append(dd.cpu().numpy())
        et.append(diff.norm(dim=1).cpu().numpy())
    return np.concatenate(d2l), np.concatenate(d2t), np.concatenate(et)


@torch.no_grad()
def candidates(name, p, maps, wins, ks, radii, chunk=1 << 19):
    """Map tuples per sampled probe inside the gate (one count per k) and inside the ball (one per radius).
    Map tuple covariances once per map; per probe only the map tuples within the reach of its largest gate
    (``lookup_reach`` bound, exact) get a Mahalanobis test. Pairs exist only per chunk on the GPU."""
    ng, nb, n = np.zeros(len(ks)), np.zeros(len(radii)), 0
    k2 = torch.as_tensor(np.asarray(ks, float) ** 2, device=DEV)
    kmax = float(max(ks))
    rr = torch.as_tensor(np.asarray(radii, float), device=DEV)
    Sm_all, lam_m = {}, {}
    for ma, M in maps.items():
        Cm = torch.as_tensor(model_cov(name, p, M['cov'], M['marg'], M['rng'], M['ray']), device=DEV)
        xm = torch.as_tensor(M['x'], device=DEV)
        Tm = torch.as_tensor(M['T'], device=DEV).long()
        Sm_all[ma] = torch.cat([U.tuple_covariance(xm[Tm[c:c + 65536]], Cm[Tm[c:c + 65536]], 0.0, 'frame')
                                for c in range(0, len(Tm), 65536)])
        lam_m[ma] = float(U.max_eigenvalue(Sm_all[ma]).max())
    for W in wins:
        M = maps[W['map']]
        Cq, _ = covs(name, p, W, M)
        xq, cq = torch.as_tensor(W['x'], device=DEV), torch.as_tensor(Cq, device=DEV)
        sq = torch.as_tensor(W['sq'], device=DEV)
        Sq = U.tuple_covariance(xq[sq], cq[sq], 0.0, 'frame')
        reach = kmax * torch.sqrt(Q6 * (U.max_eigenvalue(Sq) + lam_m[W['map']]))
        h = torch.as_tensor(W['sh'], device=DEV)
        Hm = torch.as_tensor(M['H'], device=DEV)
        Sm = Sm_all[W['map']]
        n += len(h)
        step = max(1, chunk // len(Hm))
        for c in range(0, len(h), step):
            dd = torch.cdist(h[c:c + step], Hm)                      # (step, M) on the GPU
            nb += (dd[None] <= rr[:, None, None]).sum((1, 2)).cpu().numpy()
            pi, mj = torch.nonzero(dd <= reach[c:c + step, None], as_tuple=True)
            del dd
            for b in range(0, len(pi), chunk):
                pb, mb = pi[b:b + chunk] + c, mj[b:b + chunk]
                d2, _ = U.mahalanobis(Hm[mb] - h[pb], Sq[pb] + Sm[mb])
                ng += (d2[:, None] / k2[None] <= Q6).sum(0).cpu().numpy()
                del d2
    return ng / max(n, 1), nb / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/euroc/radius.toml')
    ap.add_argument('--stride', type=float, default=3.0)
    ap.add_argument('--windows', type=int, default=0, help='first windows per map/query pair only (test)')
    ap.add_argument('--probes', type=int, default=64, help='sampled probes per window for the candidate counts')
    ap.add_argument('--name', default='calib')
    ap.add_argument('--gpu-gb', type=float, default=2.4)
    a = ap.parse_args()
    limit_gpu_memory(a.gpu_gb)
    d = tomllib.loads((REPO / a.cfg).read_text())
    cfg, sd = config_from_dict(d['engine']), d.get('sets', {})
    maps, wins = collect(a, cfg, sd)
    out = []
    say = lambda s='': (print(s, flush=True), out.append(s))
    ks = (1, 1.5, 2, 3)
    res = {}
    key = lambda name, p: f"{name} {json.dumps(p) if p else ''}".strip()
    for name, p in MODELS:
        res[key(name, p)] = true_pairs(name, p, maps, wins)
    d2l, d2t, et = res[key(*MODELS[0])]
    say(f'# EuRoC tune (V1 maps x other V1 queries), {len(wins)} windows; true landmark pairs (mutual nearest within '
        f'0.2 m) {len(d2l)}; true tuple pairs {len(d2t)}; probes sampled {sum(len(w["sh"]) for w in wins)} of '
        f'{sum(w["nprobes"] for w in wins)}')
    say(f'descriptor error of true tuple pairs |h_q - h_m|: median {np.median(et):.3f} m, 80% {np.quantile(et, .8):.3f}, '
        f'90% {np.quantile(et, .9):.3f}, 95% {np.quantile(et, .95):.3f}')
    say('\n## Share inside the 95% gate (landmark pairs: 3 dof, k = 1; true tuple pairs: 6 dof, covariance x k^2)')
    say('| model | landmark pairs | tuple pairs ' + ' / '.join(f'k={k:g}' for k in ks) + ' | k for 95% | median d2 (chi2_6 5.35) |')
    say('|---|---:|---|---:|---:|')
    for name, p in MODELS:
        l, t, _ = res[key(name, p)]
        say(f"| {key(name, p)} | {np.mean(l <= Q3):.3f} | " +
            ' / '.join(f'{np.mean(t / k ** 2 <= Q6):.3f}' for k in ks) +
            f' | {np.sqrt(np.quantile(t, .95) / Q6):.2f} | {np.median(t):.2f} |')
    radii = [float(np.quantile(et, tg)) for tg in TARGETS]
    say('\n## Candidates per probe at equal recall of the true tuple pairs')
    say('| model | recall | gate: k | gate: candidates per probe | ball radius (m) | ball: candidates per probe | ball / gate |')
    say('|---|---:|---:|---:|---:|---:|---:|')
    for name, p in MODELS:
        _, t, _ = res[key(name, p)]
        kt = [float(np.sqrt(np.quantile(t, tg) / Q6)) for tg in TARGETS]
        ng, nb, n = candidates(name, p, maps, wins, kt, radii)
        for i, tg in enumerate(TARGETS):
            say(f'| {key(name, p)} | {tg:.2f} | {kt[i]:.2f} | {ng[i]:.1f} | {radii[i]:.3f} | {nb[i]:.1f} | {nb[i] / max(ng[i], 1e-9):.2f} |')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{a.name}.md').write_text('\n'.join(out) + '\n')
    print('wrote', OUT / f'{a.name}.md')


if __name__ == '__main__':
    main()
