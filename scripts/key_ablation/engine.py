"""The engine of the final design for any key (docs/key_ablation.md): the lookup with the sub-cell read cap and the
stages of ``core/engine.Engine._localize`` (the PyTorch reference of the CUDA kernels), then the count check (test2,
``core/lmrules``, ``gpu/lmrule_kernels``). One class per map: ``KeyEngine(xm, tuples, hashes32, key, ecfg, ...)``.

Lookup (``SubGrid``): the rule of ``gpu/lookup_inplace.cu`` with sub-cells (``inplace:fmt=f32,sub=1``) in D dimensions:
float32 descriptors; cells of 2 r from lo = min - 2 r (float32), sub-cell bit = value >= cell centre (float64); entries
of a sub-cell in map row order; a sub-cell with n0 > K entries is read at the K entries floor(i n0 / K) (K = cell_cap;
0 = no cap); a pair is a candidate when its float32 squared distance is <= float32(r^2) (the kernel's sum order for
D = 5). Above ``max_candidates`` the first ones in (probe, cell offset, map row) order are kept, as the kernels.
"""
from __future__ import annotations

import math
import time
from itertools import product

import numpy as np
import torch

from keys import PERM, variants

DEV = 'cuda'
MARGIN = 1e-3


class SubGrid:
    def __init__(self, h32: torch.Tensor, radius: float, cap: int, chunk: int = 1 << 22):
        """h32 (M, D) float32 on the GPU (map rows in their order). Keeps a sorted copy (sub-cell, row)."""
        M, D = h32.shape
        self.M, self.D, self.r, self.cap = M, D, float(radius), int(cap)
        host = isinstance(h32, np.ndarray)       # map keys on the host: the GPU holds the sorted copy only

        def piece(a):
            return torch.as_tensor(np.ascontiguousarray(h32[a:a + chunk]), device=DEV) if host else h32[a:a + chunk]
        c32 = torch.tensor(2 * self.r, dtype=torch.float32, device=DEV)
        if not M:
            self.lo = torch.zeros(D, dtype=torch.float32, device=DEV)
        elif host:                               # the same float32 minimum, then minus 2 r in float32
            mn = np.min(np.stack([h32[a:a + chunk].min(0) for a in range(0, M, chunk)]), axis=0)
            self.lo = torch.as_tensor(mn, device=DEV) - c32
        else:
            self.lo = h32.min(0).values - c32
        lo64 = self.lo.double()
        # sub-cell index per dimension and packed key, in chunks
        smax = torch.zeros(D, dtype=torch.long, device=DEV)
        for a in range(0, M, chunk):
            s = self._sub(piece(a), c32, lo64)
            smax = torch.maximum(smax, s.max(0).values)
        self.bits = [int(v + 3).bit_length() for v in smax.tolist()]
        assert sum(self.bits) <= 62, self.bits
        key = torch.empty(M, dtype=torch.long, device=DEV)
        for a in range(0, M, chunk):
            key[a:a + chunk] = self._pack(self._sub(piece(a), c32, lo64))
        key, order = torch.sort(key, stable=True)
        self.rows = order.to(torch.int32)
        del order
        self.h = torch.empty((M, D), dtype=torch.float32, device=DEV)
        for a in range(0, M, chunk):
            if host:                             # gather on the host, then upload (same values, same order)
                idx = self.rows[a:a + chunk].cpu().numpy()
                self.h[a:a + chunk] = torch.as_tensor(h32[idx], device=DEV)
            else:
                self.h[a:a + chunk] = h32[self.rows[a:a + chunk].long()]
        self.ukeys, cnt = torch.unique_consecutive(key, return_counts=True)
        del key
        self.start = torch.cumsum(cnt, 0) - cnt
        self.count = cnt
        # sub-cells per probe: up to D = 5 the buckets of the CUDA kernel (base cell in float32 as bucket_cell, its 2^D
        # cells, each cell and sub-cell kept if its box is within radius + 1 mm), above that the 3^D sub-cells around
        # the probe (the kernel's 4^D would be too many; same set up to the rounding at the margin)
        self.kernel_cells = D <= 5
        self.offs = torch.as_tensor(list(product((0, 1, 2, 3) if self.kernel_cells else (0, 1, 2), repeat=D)),
                                    dtype=torch.long, device=DEV)
        self.r32 = torch.tensor(self.r, dtype=torch.float32, device=DEV)
        self.cinv32 = torch.tensor(np.float32(1.0) / np.float32(2 * self.r), dtype=torch.float32, device=DEV)
        self.r2 = torch.tensor(self.r * self.r, dtype=torch.float32, device=DEV)
        self.reach2 = (self.r + MARGIN) ** 2
        self.nsub = len(self.ukeys)

    def _sub(self, h, c32, lo64):
        cidx = torch.floor((h - self.lo) / c32).long()
        mid = lo64 + (2 * cidx + 1).double() * self.r
        return 2 * cidx + (h.double() >= mid).long()

    def _pack(self, s):
        k = torch.zeros(s.shape[:-1], dtype=torch.long, device=DEV)
        for d in range(self.D):
            k = (k << self.bits[d]) | s[..., d]
        return k

    def bytes(self):
        return int(self.h.numel() * 4 + self.rows.numel() * 4 + self.ukeys.numel() * 8 + self.start.numel() * 16)

    def _dist2(self, a, b):
        df = a - b
        s = df * df
        if self.D == 5:
            return ((s[:, 0] + s[:, 4]) + s[:, 2]) + (s[:, 1] + s[:, 3])
        acc = s[:, 0]
        for d in range(1, self.D):
            acc = acc + s[:, d]
        return acc

    def query(self, q64: torch.Tensor, budget: int = 1 << 23, limit: int | None = None):
        """Probes q64 (P, D) float64 -> (probe row, map row, cell-offset code) of every candidate. Probes in pieces
        so that at most about ``budget`` entries are tested at once. ``limit``: stop once the probes that are complete
        hold at least ``limit`` candidates (the reference keeps the first ones in probe order, so the kept set does
        not change; the candidate count is then a lower bound)."""
        q = q64.float()
        P = len(q)
        out_p, out_m, out_o = [], [], []
        step = max(1, min(P, budget // max(1, 16 * self.D * len(self.offs))))
        r = self.r
        lo64 = self.lo.double()
        got = 0
        for a in range(0, P, step):
            if limit is not None and got >= limit:
                break
            qa = q[a:a + step]
            qd = qa.double()
            if self.kernel_cells:
                cb = torch.floor(((qa - self.r32) - self.lo) * self.cinv32).long()   # base cell (float32, as the kernel)
                sub = 2 * cb[:, None, :] + self.offs[None]                        # (p, 4^D, D)
                cell = cb[:, None, :] + self.offs[None] // 2
                ok = (cell >= 0).all(-1)
                c0 = lo64 + cell.double() * (2 * r)
                t = torch.clamp(torch.maximum(c0 - qd[:, None, :], qd[:, None, :] - (c0 + 2 * r)), min=0.0)
                ok &= (t * t).sum(-1) <= self.reach2
                del cell, c0
            else:
                s0 = torch.floor((qd - r - lo64) / r).long()                  # lowest sub-cell per dimension
                s1 = torch.floor((qd + r - lo64) / r).long()
                sub = s0[:, None, :] + self.offs[None]                        # (p, 3^D, D)
                ok = (sub <= s1[:, None, :]).all(-1) & (sub >= 0).all(-1)
            b0 = lo64 + sub.double() * r
            t = torch.clamp(torch.maximum(b0 - qd[:, None, :], qd[:, None, :] - (b0 + r)), min=0.0)
            ok &= (t * t).sum(-1) <= self.reach2
            pi, si = torch.nonzero(ok, as_tuple=True)
            if not len(pi):
                continue
            sv = sub[pi, si]
            del sub, b0, t, ok
            key = self._pack(sv)
            pos = torch.searchsorted(self.ukeys, key).clamp_max(len(self.ukeys) - 1)
            hit = self.ukeys[pos] == key
            pi, sv, pos = pi[hit], sv[hit], pos[hit]
            n0 = self.count[pos]
            n = torch.clamp(n0, max=self.cap) if self.cap > 0 else n0
            # cell-offset code of the reference order: cell of the sub-cell minus the probe's base cell
            base = torch.floor(((qa[pi] - self.r32) - self.lo) * self.cinv32).long()
            off = (sv // 2) - base
            code = torch.zeros(len(pi), dtype=torch.long, device=DEV)
            for d in range(self.D):
                code = (code << 2) | off[:, d].clamp(0, 3)
            cum = torch.cumsum(n, 0)
            tot = int(cum[-1]) if len(cum) else 0
            if not tot:
                continue
            st = self.start[pos]
            # rows (probe, sub-cell) in pieces of about `budget` entries
            cuts = torch.searchsorted(cum, torch.arange(budget, tot + budget, budget, device=DEV), right=True)
            b0 = 0
            for b1 in [int(v) for v in cuts.tolist()] + [len(n)]:
                b1 = max(b1, b0 + 1) if b0 < len(n) else b0
                if b1 <= b0:
                    continue
                nn, nn0 = n[b0:b1], n0[b0:b1]
                tt = int(nn.sum())
                if tt:
                    rep = torch.repeat_interleave(torch.arange(b1 - b0, device=DEV), nn)
                    first = torch.cumsum(nn, 0) - nn
                    i = torch.arange(tt, device=DEV) - first[rep]
                    e = st[b0:b1][rep] + torch.where(nn[rep] == nn0[rep], i, (i * nn0[rep]) // nn[rep])
                    pr = pi[b0:b1][rep]
                    keep = self._dist2(self.h[e], qa[pr]) <= self.r2
                    out_p.append(pr[keep] + a)
                    out_m.append(self.rows[e[keep]].long())
                    out_o.append(code[b0:b1][rep][keep])
                    got += len(out_p[-1])
                    del rep, first, i, e, pr, keep
                b0 = b1
                if limit is not None and got >= limit and b1 < len(n):
                    nxt = int(pi[b1]) + a                          # first probe not yet complete
                    if got - sum(int((o == nxt).sum()) for o in out_p) >= limit:
                        break
            if limit is not None and got >= limit:
                break
        if not out_p:
            z = torch.zeros(0, dtype=torch.long, device=DEV)
            return z, z, z
        return torch.cat(out_p), torch.cat(out_m), torch.cat(out_o)


def match_objects(objects, R, t, q):
    """``gpu/vote_ops.match_objects`` with 40 bits for the grid entry instead of 20: the reference packs the entry
    index in 20 bits, so on maps of more than 1,048,576 objects (the 100 km maps hold 2.4 and 3.1 million) it returns
    wrong map objects (the counts stay right, the final fits do not). The CUDA kernels of the final design have no
    such limit. Same result as the reference below 2^20 objects (same distance code, same ties). The reference has
    40 bits as well since 2026-12-24 (docs/boreas_log.md); this copy stays as the code of the stored runs."""
    from ellipse_recog.gpu.torch_ops import expand
    r = objects.r
    P, N = len(R), len(q)
    p = (q[None] @ R.transpose(1, 2) + (t - objects.center)[:, None]).float().reshape(-1, 3)
    base = torch.floor((p[:, :2] - objects.r - objects.lo) / objects.c).long()
    cells = base[:, None, :] + objects.offsets[None]
    ok = (cells[..., 0] >= 0) & (cells[..., 0] < objects.nx) & (cells[..., 1] >= 0) & (cells[..., 1] < objects.ny)
    cid = (cells[..., 0] * objects.ny + cells[..., 1]).clamp(0, objects.nx * objects.ny - 1)
    cnt = torch.where(ok, objects.count[cid], torch.zeros_like(cid)).reshape(-1)
    entry, rep = expand(objects.start[cid].reshape(-1), cnt)
    pidx = rep // 4
    d2 = ((objects.x[entry] - p[pidx]) ** 2).sum(-1)
    keep = d2 <= r * r
    big = torch.iinfo(torch.long).max
    EB = 40
    packed = ((d2[keep] / (objects.r * objects.r) * 1048575).long() << EB) | entry[keep]
    best = torch.full((P * N,), big, dtype=torch.long, device=DEV)
    best.scatter_reduce_(0, pidx[keep], packed, 'amin')
    has = best != big
    flat = torch.nonzero(has).squeeze(1)
    entry = best[flat] & ((1 << EB) - 1)
    mid = objects.ids[entry]
    dq = ((objects.x[entry] - p[flat]) ** 2).sum(-1)
    pose, qi = flat // N, flat % N
    key = pose * objects.n + mid
    ukey, kinv = torch.unique(key, return_inverse=True)
    packed = ((dq / (objects.r * objects.r) * 1048575).long().clamp_max(1048575) << 20) | qi
    win = torch.full((len(ukey),), big, dtype=torch.long, device=DEV)
    win.scatter_reduce_(0, kinv, packed, 'amin')
    sel = packed == win[kinv]
    return pose[sel], qi[sel], mid[sel], dq[sel]


class KeyEngine:
    """Map structures and the query pipeline of the final design with key ``key``."""

    def __init__(self, xm: np.ndarray, tuples: torch.Tensor, h32: torch.Tensor, key: str, ecfg, radius: float,
                 cap: int, take: int, max_candidates: int = 4_000_000):
        from ellipse_recog.core.fits import pad3
        from ellipse_recog.core.lookup import object_grid
        self.key, self.cfg, self.take = key, ecfg, int(take)
        self.n = tuples.shape[1]
        self.radius, self.cap, self.max_candidates = float(radius), int(cap), int(max_candidates)
        if isinstance(tuples, np.ndarray):                  # host table: upload in chunks (int32, 4 B per index)
            self.tuples = torch.empty(tuples.shape, dtype=torch.int32, device=DEV)
            for a in range(0, len(tuples), 1 << 22):
                self.tuples[a:a + (1 << 22)] = torch.as_tensor(np.ascontiguousarray(tuples[a:a + (1 << 22)]), device=DEV)
        else:
            self.tuples = tuples.int() if tuples.dtype != torch.int32 else tuples   # int32 on the GPU (4 B per index)
        self.T = len(self.tuples)
        t0 = time.perf_counter()
        self.grid = SubGrid(h32, radius, cap)
        self.grid_s = time.perf_counter() - t0
        self.x = torch.as_tensor(np.asarray(xm, np.float64), device=DEV)
        self.x3 = pad3(self.x)
        self.objects = object_grid(self.x3.cpu().numpy(), ecfg.count_radius)
        self.n_map = len(xm)
        self.ord = torch.as_tensor(PERM[self.n], device=DEV)
        self.keep_last = False
        self.last = None

    def table_bytes(self):
        return self.grid.bytes() + int(self.tuples.numel() * 4)

    def pool(self, x):
        """Query tuples: the map rule, largest span first, at most query_cap. Triples: the CUDA kernel of the final
        design (``kernels_tri.pool``; it differs from the processor rule only in ties of the neighbour search);
        pairs and quads: the processor rule of ``methods/ours._map_rule_pool``."""
        if self.n == 3 and self.take <= 8 and not getattr(self, "cpu_pool", False):
            from ellipse_recog.gpu import kernels_tri as KT
            xg = torch.as_tensor(np.asarray(x, np.float64), device=DEV)
            p, nv = KT.pool(xg, self.cfg, int(self.cfg.query_cap), self.take)
            return p[:min(int(nv.item()), int(self.cfg.query_cap))].long().cpu().numpy()
        from types import SimpleNamespace
        from ellipse_recog.core.tuples import spatial_config
        from ellipse_recog.methods.ours import _map_rule_pool
        return _map_rule_pool(int(self.cfg.query_cap), self.take)(np.asarray(x, np.float64), None,
                                                                   SimpleNamespace(points=self.n),
                                                                   spatial_config(self.cfg), 'geometry')

    def run(self, x_np: np.ndarray) -> dict:
        """Hypotheses of one query (result keys of ``TripleBackend.run_compact``)."""
        from ellipse_recog.core.fits import lift, pad3, segment_fit, tuple_fit
        from ellipse_recog.core.votes import distinct_count, regroup, vote_groups
        from ellipse_recog.gpu import vote_ops as V
        cfg = self.cfg
        N = len(x_np)
        res = dict(n=N, tuples=0, probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int))
        self.last = None
        if N < 8:
            return res
        pool = np.asarray(self.pool(x_np), np.int64)
        res['tuples'] = len(pool)
        if not len(pool):
            return res
        xq = torch.as_tensor(np.asarray(x_np, np.float64), device=DEV)
        pl = torch.as_tensor(pool, device=DEV)
        h, length, ti, oi = variants(self.key, xq[pl], float(cfg.order_slack))
        res['probes'] = int(len(h))
        if not len(h):
            return res
        # lookup in pieces of 512 probes (rows ordered by query tuple, largest span first); stop at the cap
        qrows, mrows, codes, n = [], [], [], 0
        for a in range(0, len(h), 512):
            qr, mr, cd = self.grid.query(h[a:a + 512], limit=self.max_candidates - n)
            qrows.append(qr + a)
            mrows.append(mr)
            codes.append(cd)
            n += len(qr)
            if n >= self.max_candidates:
                break
        qrow, mrow, code = torch.cat(qrows), torch.cat(mrows), torch.cat(codes)
        res['candidates'] = int(len(qrow))
        if len(qrow) > self.max_candidates:                 # reference order (probe, cell offset, map row)
            o = torch.argsort(mrow, stable=True)
            o = o[torch.argsort(code[o], stable=True)]
            o = o[torch.argsort(qrow[o], stable=True)]
            o = o[:self.max_candidates]
            qrow, mrow = qrow[o], mrow[o]
            res['capped'] = 1
        if not len(qrow):
            return res
        parts = []
        keepl = self.keep_last
        for a in range(0, len(qrow), 262_144):
            qr, mr = qrow[a:a + 262_144], mrow[a:a + 262_144]
            qv = pl[ti[qr]].gather(1, self.ord[oi[qr]])
            mv = self.tuples[mr].long()
            R, tr, s, rms = tuple_fit(xq[qv], self.x[mv], False, True)
            keep = rms <= cfg.fit_radius
            parts.append((R[keep], tr[keep], s[keep], qv[keep], mv[keep], ti[qr][keep] * self.T + mr[keep],
                          (torch.atan2(R[:, 1, 0], R[:, 0, 0]).float(), tr.float(), keep) if keepl else None))
        R, tr, s, qv, mv, pair = (torch.cat([p[i] for p in parts]) for i in range(6))
        if keepl:                                          # every candidate's pose (evaluation after the call)
            self.last = dict(yaw=torch.cat([p[6][0] for p in parts]), t=torch.cat([p[6][1] for p in parts]),
                             gate=torch.cat([p[6][2] for p in parts]), qtuple=ti[qrow])
        del parts
        res['fits'] = int(len(R))
        if not len(R):
            return res
        gid, votes = vote_groups(R, tr, s, pair, None, cfg, None, P=None)
        G = len(votes)
        if not G:
            return res
        xq3 = pad3(xq)

        def pooled_fit(gid):
            sel = gid >= 0
            g, q, m, _ = V.pool_pairs(gid[sel], qv[sel], mv[sel], N, self.n_map)
            w = torch.ones(len(g), dtype=torch.float64, device=DEV)
            src, dst = xq[q], self.x[m]
            Rg, tg, sg, npair = segment_fit(src, dst, w, g, G, False, False)
            for radius in cfg.pool_radii:
                A, b = lift(Rg, tg, sg)
                ok = V.residuals(A, b, g, pad3(src), pad3(dst)) <= radius
                Rg, tg, sg, npair = segment_fit(src[ok], dst[ok], w[ok], g[ok], G, False, False)
            return Rg, tg, sg, npair

        Rg, tg, sg, npair = pooled_fit(gid)
        A, b = lift(Rg, tg, sg)
        gid = regroup(A, b, npair >= 3, qv, mv, xq3, self.x3, float(cfg.extra['regroup']))
        votes = distinct_count(gid, pair, G, None)
        Rg, tg, sg, npair = pooled_fit(gid)
        A, b = lift(Rg, tg, sg)
        pose, qi, mi, _ = match_objects(self.objects, A, b, xq3)
        count = torch.bincount(pose, minlength=G) * (npair >= 3)
        one = torch.ones(len(qi), dtype=torch.float64, device=DEV)
        Rf, tf, sf, _ = segment_fit(xq[qi], self.x[mi], one, pose, G, False, False)
        if cfg.final_radius:
            A, b = lift(Rf, tf, sf)
            ok = V.residuals(A, b, pose, xq3[qi], self.x3[mi]) <= cfg.final_radius
            Rf2, tf2, sf2, n2 = segment_fit(xq[qi[ok]], self.x[mi[ok]], one[ok], pose[ok], G, False, False)
            big = n2 >= 6
            Rf = torch.where(big[:, None, None], Rf2, Rf)
            tf = torch.where(big[:, None], tf2, tf)
        res.update(groups=G, votes=votes.cpu().numpy().astype(np.int64), count=count.cpu().numpy().astype(np.int64),
                   pairs=npair.cpu().numpy().astype(np.int64), R_pool=Rg.cpu().numpy(), t_pool=tg.cpu().numpy(),
                   R=Rf.cpu().numpy(), t=tf.cpu().numpy(), match_pose=pose.cpu().numpy(), match_q=qi.cpu().numpy(),
                   match_m=mi.cpu().numpy())
        return res


class KeyMethod:
    """Engine + count check (test2 on the first 5 hypotheses; the map-null rule is applied offline)."""

    def __init__(self, engine: KeyEngine, lmap, lmrule: dict):
        from ellipse_recog.core.lmrules import parse, reach
        from ellipse_recog.gpu.lmrule_kernels import LmGrid
        self.e = engine
        self.lmap = lmap
        self.o = parse(dict(lmrule))
        self.lmgrid = LmGrid(lmap.xyz, lmap.tag, reach(self.o), self.o['density_radius'])

    def scores(self, res, x, qt, top, with_obj=False):
        """test2 excess counts of the first ``top`` hypotheses in decision order; with_obj: also the object count o
        of each (the same count over the query objects, type 0: ``core/lmrules.object_excess``, the third test F of
        docs/map_null.md section 17)."""
        from ellipse_recog.core import lmrules as LR
        order = np.lexsort((-res['votes'], -res['count']))[:top]
        R, t = res['R'][order], res['t'][order]
        dat = self.lmgrid.assign(LR.poses(R, t, True), x, qt, two_d=LR.needs_2d(self.o))
        data = [{k: v[p] for k, v in dat.items()} for p in range(len(dat['d3']))]
        c = np.array([float(np.count_nonzero(dt['d3'] <= self.o['radius'])) for dt in data]).reshape(len(t), -1)
        if not with_obj:
            return order, c[:, 0] - c[:, 1:].mean(1)
        return order, c[:, 0] - c[:, 1:].mean(1), LR.object_excess(data, qt, len(t), self.o['radius'])

    def localize(self, x, tag, all_scores: bool = False) -> dict:
        """One query: hypotheses, count check, pick and lead (rule of core/lmrules.decide, test2, pick b)."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.e.run(x)
        qt = np.zeros(len(x), np.int32) if tag is None else np.asarray(tag, np.int32)
        out = dict(res=res)
        if res.get('groups'):
            order, s, so = self.scores(res, x, qt, self.o['top'], with_obj=True)
            t = res['t'][order]
            i = int(np.argmax(s))
            far = np.hypot(*(t[:, :2] - t[i, :2]).T) > self.o['other_m']
            far[i] = False
            g = float(s[i] - (s[far].max() if far.any() else 0.0))
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = res['R'][order[i]], res['t'][order[i]]
            out.update(lm_score=s.tolist(), lm_pick=i, lm_margin=g, lm_order=order.tolist(), est=T, lm_obj=so.tolist())
        torch.cuda.synchronize()
        out['wall_s'] = time.perf_counter() - t0
        if all_scores and res.get('groups'):              # every hypothesis scored (stored rows; not timed)
            order, s, so = self.scores(res, x, qt, len(res['votes']), with_obj=True)
            out['all_order'], out['all_score'], out['all_obj'] = order, s, so
        return out
