"""Unknown query scale on Boreas validation: scale term in the covariance against the normalised descriptor
(item L5, M5).

Every query's objects are multiplied by a factor s_q drawn per query (log-uniform in [--smin, --smax], fixed
by the seed and the query id); the method does not get it. Same stages as ``prob_vote.py`` (offline copy of
``ours_vote``), with similarity fits (``core/fits.py``) instead of rigid fits, and one of two lookups:

- ``--mode normalised``: descriptor divided by |AB| (5 numbers), hash grid over the normalised map
  descriptors, radius per probe = 0.8 m / |AB| of the probe (as the engine for ``scale = 'normalised'``);
- ``--mode term``: the same normalised grid only as the lookup (reach of the normalised covariance at the
  6-dof 95% level), then the gate on the METRIC 6-number descriptors with S_q + S_m, where S_q has the
  scale term ``scale_sigma^2 h h^T`` (core/uncertainty.tuple_covariance). The scale prior then still
  limits |AB| (a candidate at 2 x the length is rejected at scale_sigma 0.1).

Covariances: query sigma(range) and map object sigma of prob_sigma_range.py, both x ``--inflate``.
Votes in (x, y, heading), count, frozen acceptance line; ``prob_analyze.py`` reads the output.

Usage:
  env -u PYTHONPATH uv run python scripts/core/prob_scale.py --name s_norm --mode normalised
  env -u PYTHONPATH uv run python scripts/core/prob_scale.py --name s_term10 --mode term --scale-sigma 0.1
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from prob_common import OUT, SETS, VF, load_method, load_queries, load_state, query_objects
from prob_vote import ProbVote
from ellipse_recog.core import uncertainty as U
from ellipse_recog.core.fits import lift, segment_fit, tuple_fit
from ellipse_recog.core.lookup import ReachGrid
from ellipse_recog.gpu import vote_ops as V
from ellipse_recog.gpu.torch_ops import DEV, ORD, variants

RUNS = OUT / 'runs'


class ScaleVote(ProbVote):
    def __init__(self, m, mode, scale_sigma, inflate, chunk=128):
        super().__init__(m, gate='covariance' if mode == 'term' else 'radius', weight='count', inflate=inflate,
                         chunk=chunk)
        self.gridG = None
        self.mode, self.scale_sigma = mode, scale_sigma
        hs = m.index.hashes
        self.hn = torch.as_tensor(hs[:, 1:] / hs[:, :1], device=DEV, dtype=torch.float64)
        span = float(np.median(hs[:, 0]))
        self.ngrid = ReachGrid(self.hn.cpu().numpy(), 2 * self.e.hash_radius / span)
        self.q6 = U.chi2_quantile(0.95, 6)
        if mode == 'term':                                     # map term of the reach in the normalised space
            tup = self.e.tuples.long()
            var = self.sig_map ** 2
            lam = torch.cat([U.max_eigenvalue(U.tuple_covariance(self.e.xy[tup[a:a + 262_144]], var[tup[a:a + 262_144]],
                                                                 0.0, 'frame', normalised=True))
                             for a in range(0, len(tup), 262_144)])
            # normalised map variance scales with 1 / L^2: bound lambda_m * L_m^2 (99.9%), divided by the
            # probe's L (shrunk by 2 scale sigmas) at query time
            L_m = torch.as_tensor(hs[:, 0], device=DEV, dtype=torch.float64)
            self.map_var_n = float(torch.quantile((lam * L_m ** 2)[torch.randperm(len(lam), device=DEV)[:1_000_000]], 0.999))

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
        L = h[:, 0]
        hn = h[:, 1:] / L[:, None]
        qv_all = pl[ti].gather(1, ORD[oi])
        sq = torch.as_tensor(U.lidar_sigma(np.linalg.norm(x, axis=1), self.sa, self.sb) * self.inflate, device=DEV)
        if self.mode == 'term':
            P, var = xq[qv_all], (sq ** 2)[qv_all]
            Sq = U.tuple_covariance(P, var, self.scale_sigma, 'frame')
            Sn = U.tuple_covariance(P, var, 0.0, 'frame', normalised=True)
            Lmin = L / (1 + 2 * self.scale_sigma)
            reach = torch.sqrt(self.q6 * (U.max_eigenvalue(Sn) + self.map_var_n / Lmin ** 2))
        else:
            reach = e.hash_radius / L
        qrows, mrows, n_ball = [], [], 0
        for a in range(0, len(h), self.chunk):
            qr, mr = self.ngrid.query(hn[a:a + self.chunk].float(), reach[a:a + self.chunk])
            n_ball += len(qr)
            if self.mode == 'term' and len(qr):
                keep = torch.cat([U.gate_and_weight(h[a + qr[b:b + 131_072]], Sq[a + qr[b:b + 131_072]],
                                                    self.hashes[mr[b:b + 131_072]], self.Sm[mr[b:b + 131_072]].double(),
                                                    None, self.cfg)[0] for b in range(0, len(qr), 131_072)])
                qr, mr = qr[keep], mr[keep]
            qrows.append(qr + a)
            mrows.append(mr)
        qrow, mrow = torch.cat(qrows), torch.cat(mrows)
        out.update(probes=int(len(h)), candidates=int(len(qrow)), ball=int(n_ball), reach_med=float(reach.median()))
        if not len(qrow):
            return out
        if len(qrow) > e.max_candidates:
            qrow, mrow = qrow[:e.max_candidates], mrow[:e.max_candidates]
        parts = []
        for a in range(0, len(qrow), 262_144):
            qr, mr = qrow[a:a + 262_144], mrow[a:a + 262_144]
            qv, mv = qv_all[qr], e.tuples[mr]
            R, tr, s, rms = tuple_fit(xq[qv], e.xy[mv], True)
            keep = rms <= cfg.fit_radius
            parts.append((R[keep], tr[keep], qv[keep], mv[keep], ti[qr][keep] * len(e.tuples) + mr[keep]))
        R, tr, qv, mv, pair = (torch.cat(v) for v in zip(*parts))
        out['fits'] = int(len(R))
        if not len(R):
            return out
        grids = [V.distinct_votes(tr, V.yaw_of(R), pair, e.cell, e.yaw_step, sh, None) for sh in (0.0, 0.5)]
        gid, votes = V.select_groups(grids, G, e.cell, e.yaw_step)
        G = len(votes)
        sel = gid >= 0
        g, q, mm, _ = V.pool_pairs(gid[sel], qv[sel], mv[sel], N, e.n_map)
        w = torch.ones(len(g), dtype=torch.float64, device=DEV)
        src, dst = xq[q], e.xy[mm]
        Rg, tg, sg, npair = segment_fit(src, dst, w, g, G, True)
        for radius in e.pool_radii:
            A, b = lift(Rg, tg, sg)
            ok = V.residuals(A, b, g, src, dst) <= radius
            Rg, tg, sg, npair = segment_fit(src[ok], dst[ok], w[ok], g[ok], G, True)
        A, b = lift(Rg, tg, sg)
        pose, qi, mi, _ = V.match_objects(e.objects, A, b, xq)
        count = torch.bincount(pose, minlength=G) * (npair >= 3)
        one = torch.ones(len(qi), dtype=torch.float64, device=DEV)
        Rf, tf, sf, _ = segment_fit(xq[qi], e.xy[mi], one, pose, G, True)
        A, b = lift(Rf, tf, sf)
        ok = V.residuals(A, b, pose, xq[qi], e.xy[mi]) <= e.final_radius
        Rf2, tf2, sf2, n2 = segment_fit(xq[qi[ok]], e.xy[mi[ok]], one[ok], pose[ok], G, True)
        big = n2 >= 6
        Rf, tf, sf = (torch.where(big[:, None, None], Rf2, Rf), torch.where(big[:, None], tf2, tf), torch.where(big, sf2, sf))
        out.update(groups=G, votes=votes.double().cpu().numpy(), pairs=npair.cpu().numpy(), count=count.cpu().numpy(),
                   R_pool=Rg.cpu().numpy(), t_pool=tg.cpu().numpy(), R=Rf.cpu().numpy(), t=tf.cpu().numpy(),
                   s=sf.cpu().numpy())
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--mode', choices=['normalised', 'term'], required=True)
    ap.add_argument('--scale-sigma', type=float, default=0.1)
    ap.add_argument('--inflate', type=float, default=1.25)
    ap.add_argument('--smin', type=float, default=0.8)
    ap.add_argument('--smax', type=float, default=1.25)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sets', nargs='*', default=SETS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=128)
    ap.add_argument('--gpu-gb', type=float, default=2.5)
    a = ap.parse_args()
    m = load_method(vote={'gpu_memory_gb': a.gpu_gb})
    sv = ScaleVote(m, a.mode, a.scale_sigma, a.inflate, a.chunk)
    ref = load_queries(a.sets, a.limit)
    rows = []
    print(f'{len(ref)} queries; {load_state()}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    for k, r in enumerate([next(ref.itertuples())] + list(ref.itertuples())):
        x = query_objects(m, r.uid)
        if x is None:
            continue
        rng = np.random.default_rng([a.seed, int(r.uid[:8], 16)])
        s_q = float(np.exp(rng.uniform(math.log(a.smin), math.log(a.smax))))
        x = x * s_q
        gt = np.asarray(r.gt).reshape(4, 4)
        row = dict(uid=r.uid, set=r.set, label=r.label, objects=len(x), s_q=s_q)
        if len(x) < m.desc.points + m.cfg.min_extra:
            if k:
                rows.append(row)
            continue
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = sv.run(x)
        torch.cuda.synchronize()
        row.update({c: res.get(c, 0) for c in ('tuples', 'probes', 'candidates', 'fits', 'groups', 'ball', 'reach_med')},
                   backend_s=time.perf_counter() - t0)
        if res.get('groups'):
            te, re = VF.errors(res['R'], res['t'], gt)
            row.update(votes=res['votes'].tolist(), pairs=res['pairs'].tolist(), count=res['count'].tolist(),
                       te=te.tolist(), re=re.tolist(), s_err=(res['s'] * s_q - 1).tolist(),
                       tg=np.round(res['t'], 2).tolist())
        if k:
            rows.append(row)
        if k % 100 == 0:
            print(f'{time.strftime("%H:%M:%S")} query {k}/{len(ref)}; {load_state()}', flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(RUNS / f'{a.name}.jsonl', orient='records', lines=True)
    np.savez_compressed(RUNS / f'{a.name}_matches.npz', q=np.zeros(0, int), g=np.zeros(0, int), d2=np.zeros(0),
                        ld=np.zeros(0), lr=np.zeros(0), dist=np.zeros(0))
    meta = dict(name=a.name, mode=a.mode, gate='covariance' if a.mode == 'term' else 'normalised', weight='count',
                scale_sigma=a.scale_sigma, inflate=a.inflate, smin=a.smin, smax=a.smax, seed=a.seed,
                peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                machine=load_state())
    (RUNS / f'{a.name}.meta.json').write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta, default=str))


if __name__ == '__main__':
    main()
