"""Covariance gate, weighted votes and likelihood decision on the Boreas validation split (items L2-L4).

Offline copy of the stages of ``VoteFirst.run`` (methods/ours_vote.py) with three hooks, until the shared
engine (core/engine.py) exists:

- lookup: ``--gate radius`` (0.8 m ball, frozen) or ``covariance`` (map tuples inside the 95% gate of
  S_q + S_m; candidates from a hash grid of radius ``--grid``);
- vote weight: ``--weight count | agreement | likelihood`` (core/uncertainty.gate_and_weight); the density
  of map tuples near a probe is the count within ``--density-radius`` divided by the ball volume;
- per group, besides the frozen count (0.8 m), the matches at the pooled pose within 1.5 m with their
  Mahalanobis distance, log det(2 pi S) and the log density of map objects near the map object (for the
  likelihood decision of core/decision.py, evaluated offline by ``analyze``).

Covariances: query object sigma(range) and map object sigma from prob_sigma_range.py, both times
``--inflate``. Everything else is the frozen ``ours_vote`` (configs/boreas/vote.toml). ``--keep f`` keeps a
random share f of the query objects (subset fixed per query and seed, the same for every variant).

Ground truth is read only to score (pose errors of every group are stored for the analysis).

Usage:
  env -u PYTHONPATH uv run python scripts/core/prob_vote.py run --name p_count
  env -u PYTHONPATH uv run python scripts/core/prob_vote.py run --name p_cov_lik --gate covariance --weight likelihood
  env -u PYTHONPATH uv run python scripts/core/prob_vote.py analyze p_count p_cov_lik
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from prob_common import OUT, SETS, VF, load_method, load_queries, load_state, query_objects, sigma_model
from ellipse_recog.core import uncertainty as U
from ellipse_recog.core.types import EngineConfig
from ellipse_recog.gpu import vote_ops as V
from ellipse_recog.gpu.torch_ops import DEV, ORD, HashGrid, ObjectGrid, kabsch, variants

RUNS = OUT / 'runs'


class ProbVote:
    def __init__(self, m, gate='radius', weight='count', inflate=1.0, grid=1.6, density_radius=1.2, prior=0.05,
                 llr_radius=1.5, rho_radius=5.0, chunk=32):
        self.m, self.e = m, m.engine
        self.gate, self.weight, self.inflate, self.chunk = gate, weight, inflate, chunk
        self.sa, self.sb, sig_map = sigma_model()
        self.sig_map = torch.as_tensor(sig_map * inflate, device=DEV)
        self.hashes = torch.as_tensor(m.index.hashes, device=DEV, dtype=torch.float64)
        self.cfg = EngineConfig(gate=gate, vote_weight=weight, gate_quantile=0.95, extra={'prior_in_map': prior})
        self.q95 = U.chi2_quantile(0.95, 6)
        self.density_radius = density_radius
        need_cov = gate == 'covariance' or weight != 'count'
        self.Sm = None
        if need_cov:                                           # map tuple covariances, float32 (T, 6, 6)
            tup = self.e.tuples.long()
            xy = self.e.xy
            var = self.sig_map ** 2
            self.Sm = torch.empty((len(tup), 6, 6), dtype=torch.float32, device=DEV)
            lam = torch.empty(len(tup), dtype=torch.float64, device=DEV)
            for a in range(0, len(tup), 262_144):
                S = U.tuple_covariance(xy[tup[a:a + 262_144]], var[tup[a:a + 262_144]], 0.0, 'frame')
                self.Sm[a:a + 262_144] = S.float()
                lam[a:a + 262_144] = U.max_eigenvalue(S)
            self.cfg.extra['map_var_max'] = float(lam.quantile(0.999))
        self.gridG = HashGrid(m.index.hashes, grid) if (gate == 'covariance' or weight == 'likelihood') else None
        self.wide = ObjectGrid(m.index.xy, llr_radius)
        tree = cKDTree(m.index.xy)
        cnt = tree.query_ball_point(m.index.xy, rho_radius, return_length=True)
        self.logrho = torch.as_tensor(np.log(cnt / (4 / 3 * math.pi * rho_radius ** 3)), device=DEV)

    def lookup(self, h, Sq):
        """Candidate rows (probe, map tuple), their weights, and per-probe counts."""
        qrows, mrows, wts, n_ball = [], [], [], 0
        for a in range(0, len(h), self.chunk if self.gridG is not None else 512):
            hc = h[a:a + (self.chunk if self.gridG is not None else 512)]
            if self.gridG is not None:
                qr, mr = self.gridG.query(hc.float())
                diff = self.hashes[mr] - hc[qr]
                e = diff.norm(dim=1)
                dens = U.density_from_counts(torch.bincount(qr[e <= self.density_radius], minlength=len(hc)),
                                             self.density_radius, 6)
                if self.gate == 'radius':                       # same candidates as the 0.8 m grid
                    sel = e <= self.e.hash_radius
                    qr, mr, diff = qr[sel], mr[sel], diff[sel]
            else:
                qr, mr = self.e.grid.query(hc.float())
                diff = self.hashes[mr] - hc[qr]
                dens = None
            n_ball += len(qr)
            if self.Sm is not None and len(qr):
                keep, w = U.gate_and_weight(hc[qr], Sq[a + qr], self.hashes[mr], self.Sm[mr].double(),
                                            None if dens is None else dens[qr], self.cfg)
                qr, mr, w = qr[keep], mr[keep], w[keep]
            else:
                w = torch.ones(len(qr), dtype=torch.float64, device=DEV)
            qrows.append(qr + a)
            mrows.append(mr)
            wts.append(w)
        return torch.cat(qrows), torch.cat(mrows), torch.cat(wts), n_ball

    def run(self, x):
        e, m = self.e, self.m
        cfg = m.cfg
        G = e.groups
        N = len(x)
        out = dict(n=N, tuples=0, probes=0, candidates=0, fits=0, groups=0)
        pool = m.pool(x, None, m.desc, cfg, 'geometry')
        out['tuples'] = len(pool)
        if not len(pool):
            return out
        xq = torch.as_tensor(x, device=DEV)
        pl = torch.as_tensor(pool, device=DEV)
        h, ti, oi = variants(xq[pl], cfg.noise)
        if not len(h):
            return out
        qv_all = pl[ti].gather(1, ORD[oi])
        sq = torch.as_tensor(U.lidar_sigma(np.linalg.norm(x, axis=1), self.sa, self.sb) * self.inflate, device=DEV)
        Sq = U.tuple_covariance(xq[qv_all], (sq ** 2)[qv_all], 0.0, 'frame') if self.Sm is not None else None
        qrow, mrow, wt, n_ball = self.lookup(h, Sq)
        out.update(probes=int(len(h)), candidates=int(len(qrow)), ball=int(n_ball))
        if not len(qrow):
            return out
        if len(qrow) > e.max_candidates:
            qrow, mrow, wt = qrow[:e.max_candidates], mrow[:e.max_candidates], wt[:e.max_candidates]
        qv = qv_all[qrow]
        mv = e.tuples[mrow]
        R, tr, rms = kabsch(xq[qv], e.xy[mv])
        keep = rms <= cfg.fit_radius
        R, tr, qv, mv, wt = R[keep], tr[keep], qv[keep], mv[keep], wt[keep]
        pair = ti[qrow][keep] * len(e.tuples) + mrow[keep]
        out['fits'] = int(len(R))
        if not len(R):
            return out
        yaw = V.yaw_of(R)
        weight = None if self.weight == 'count' else wt
        grids = [V.distinct_votes(tr, yaw, pair, e.cell, e.yaw_step, s, weight) for s in (0.0, 0.5)]
        gid, votes = V.select_groups(grids, G, e.cell, e.yaw_step)
        G = len(votes)
        sel = gid >= 0
        g, q, mm, sup = V.pool_pairs(gid[sel], qv[sel], mv[sel], N, e.n_map)
        w = torch.ones_like(sup, dtype=torch.float64)
        src, dst = xq[q], e.xy[mm]
        Rg, tg, npair = V.fit_segments(src, dst, w, g, G)
        for radius in e.pool_radii:
            ok = V.residuals(Rg, tg, g, src, dst) <= radius
            Rg, tg, npair = V.fit_segments(src[ok], dst[ok], w[ok], g[ok], G)
        pose, qi, mi, _ = V.match_objects(e.objects, Rg, tg, xq)
        valid = npair >= 3
        count = torch.bincount(pose, minlength=G) * valid
        # matches for the likelihood decision (pooled pose, within the wide radius)
        wp, wq, wm, wd2 = V.match_objects(self.wide, Rg, tg, xq)
        s2 = sq[wq] ** 2 + self.sig_map[wm] ** 2
        okw = valid[wp]
        Rf, tf, _ = V.fit_segments(xq[qi], e.xy[mi], torch.ones(len(qi), dtype=torch.float64, device=DEV), pose, G)
        if e.final_radius:
            ok = V.residuals(Rf, tf, pose, xq[qi], e.xy[mi]) <= e.final_radius
            Rf2, tf2, n2 = V.fit_segments(xq[qi[ok]], e.xy[mi[ok]], torch.ones(int(ok.sum()), dtype=torch.float64,
                                                                                 device=DEV), pose[ok], G)
            Rf = torch.where((n2 >= 6)[:, None, None], Rf2, Rf)
            tf = torch.where((n2 >= 6)[:, None], tf2, tf)
        out.update(groups=G, votes=votes.double().cpu().numpy(), pairs=npair.cpu().numpy(), count=count.cpu().numpy(),
                   R_pool=Rg.cpu().numpy(), t_pool=tg.cpu().numpy(), R=Rf.cpu().numpy(), t=tf.cpu().numpy(),
                   m_group=wp[okw].cpu().numpy(), m_d2=(wd2[okw].double() / s2[okw]).cpu().numpy(),
                   m_logdet=(3 * torch.log(2 * math.pi * s2[okw])).cpu().numpy(), m_logrho=self.logrho[wm[okw]].cpu().numpy(),
                   m_dist=wd2[okw].sqrt().cpu().numpy())
        return out


def cmd_run(a):
    m = load_method(vote={'gpu_memory_gb': a.gpu_gb})
    pv = ProbVote(m, a.gate, a.weight, a.inflate, a.grid, a.density_radius, a.prior, chunk=a.chunk)
    ref = load_queries(a.sets, a.limit)
    rows, mrows = [], []
    print(f'{len(ref)} queries; {load_state()}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    for k, r in enumerate([next(ref.itertuples())] + list(ref.itertuples())):   # first query twice: warm-up
        x = query_objects(m, r.uid)
        if x is None:
            continue
        if a.keep < 1:
            rng = np.random.default_rng([a.seed, int(r.uid[:8], 16)])
            x = x[np.sort(rng.choice(len(x), int(round(a.keep * len(x))), replace=False))]
        gt = np.asarray(r.gt).reshape(4, 4)
        row = dict(uid=r.uid, set=r.set, label=r.label, objects=len(x), ref_ok=r.status == 'ok', ref_te=r.ref_te
                   if hasattr(r, 'ref_te') else r.te, ref_re=r.re, ref_backend_s=r.backend_s)
        if len(x) < m.desc.points + m.cfg.min_extra:
            if k:
                rows.append(row)
            continue
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = pv.run(x)
        torch.cuda.synchronize()
        row.update({c: res.get(c, 0) for c in ('tuples', 'probes', 'candidates', 'fits', 'groups', 'ball')},
                   backend_s=time.perf_counter() - t0)
        if res.get('groups'):
            te, re = VF.errors(res['R'], res['t'], gt)
            tp, rp = VF.errors(res['R_pool'], res['t_pool'], gt)
            row.update(votes=res['votes'].tolist(), pairs=res['pairs'].tolist(), count=res['count'].tolist(),
                       te=te.tolist(), re=re.tolist(), te_pool=tp.tolist(), re_pool=rp.tolist(),
                       tg=np.round(res['t'], 2).tolist())
            if k:
                mrows.append(dict(q=len(rows), g=res['m_group'], d2=res['m_d2'], ld=res['m_logdet'], lr=res['m_logrho'],
                                  dist=res['m_dist']))
        if k:
            rows.append(row)
        if k % 100 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(ref)}; {load_state()}', flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_json(RUNS / f'{a.name}.jsonl', orient='records', lines=True)
    cat = lambda key: np.concatenate([d[key] for d in mrows]) if mrows else np.zeros(0)
    np.savez_compressed(RUNS / f'{a.name}_matches.npz', q=np.concatenate([np.full(len(d['g']), d['q']) for d in mrows]),
                        g=cat('g'), d2=cat('d2').astype(np.float32), ld=cat('ld').astype(np.float32),
                        lr=cat('lr').astype(np.float32), dist=cat('dist').astype(np.float32))
    meta = dict(name=a.name, gate=a.gate, weight=a.weight, inflate=a.inflate, grid=a.grid, density_radius=a.density_radius,
                prior=a.prior, keep=a.keep, seed=a.seed, sigma=dict(a=pv.sa, b=pv.sb), map_var_max=pv.cfg.extra.get('map_var_max'),
                peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                machine=load_state(), vote=m.params['vote'])
    (RUNS / f'{a.name}.meta.json').write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--name', required=True)
    r.add_argument('--gate', default='radius', choices=['radius', 'covariance'])
    r.add_argument('--weight', default='count', choices=['count', 'agreement', 'likelihood'])
    r.add_argument('--inflate', type=float, default=1.15)
    r.add_argument('--grid', type=float, default=1.6)
    r.add_argument('--density-radius', type=float, default=1.2)
    r.add_argument('--prior', type=float, default=0.05)
    r.add_argument('--keep', type=float, default=1.0)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--sets', nargs='*', default=SETS)
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--chunk', type=int, default=32)
    r.add_argument('--gpu-gb', type=float, default=2.5, help='GPU memory limit of this process')
    a = ap.parse_args()
    {'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
