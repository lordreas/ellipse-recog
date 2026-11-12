"""Back-end of the triples with a known vertical in custom CUDA kernels (``extra['tuple'] = 'triple_gravity'``).

``TripleBackend.run`` is the query pipeline of the shared engine (``core/engine.py``, ``Engine.localize``) for
the frozen triple variant (``ours_engine_tri`` in ``configs/boreas/engine.toml``), with the result keys of
``Backend.run_vote`` (decide with ``methods/ours_vote.decide``):

1. query triples (``kernels_tri.pool``: each object with every 2 of its ``take`` nearest, span and
   neighbourhood limits, largest span first, ``query_cap``);
2. the 6 orderings of every triple and the 5-number descriptor with the slack rule (``core/triples.variants``);
3. lookup of all map triples within ``hash_radius`` in the grid of ``torch_ops.HashGrid`` (the engine's float32
   test, same pairs in the same order, so ``max_candidates`` keeps the same candidates);
4. 4-DoF fit (heading about z, 3D translation) of every candidate and the residual gate ``fit_radius``;
5. votes in (x, y, z, heading) cells on two grids, distinct (query triple, map triple) pairs, ``groups``
   largest bins (``core/votes.vote_groups`` with ``vote_dof = 'gravity'``);
6. pooled pairs by mutual best support and the pooled 6-DoF fit with the fixed passes (``group_pool``);
7. with ``extra['regroup']``: every candidate whose 3 pairs fit a group pose within the radius joins the first
   such group (``core/votes.regroup``), group votes = distinct pairs of the members, pooled fit again;
8. one match count per group (float32, ``vote_ops.match_objects``) and the final fits (the steps of
   ``group_solve`` of the quads; ``group_solve3`` sums all numbers of a fit in one reduction round, each in the
   order of ``block_sum``, and keeps the pooled pairs and matches in key order, so its result is deterministic).

Host waits per query: the number of pairs after the lookup, the number of vote bins, the final transfer.
Sorts: the lookup keys only above ``max_candidates`` (the cap keeps the first ones in the reference's order;
below it every later stage is independent of the candidate order), and the vote bins (the votes tensor is in
the reference's order of sorted bins, so ``torch.topk`` sees the same tensor). Distinct-pair votes, pooled
pairs (support = count of a (group, query object, map object) key) and group votes after regroup use GPU hash
tables; the tables of the members have room for ``member_cap`` members (a query whose groups have more members
is repeated with room for all candidates, so the result does not depend on the table size). Pooled pairs are
fitted in query-object order (the order of the sorted keys), so every result is deterministic.
Supported configuration: the frozen one (``gate = 'radius'``, ``vote_weight = 'count'``, ``scale = 'none'``,
``decision = 'line'``, ``vote_dof = 'gravity'``, ``extra['fit'] = 'full'``); other values raise.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import kernels as K
from . import kernels_tri as KT
from . import torch_ops as TO
from .backend import _Clock


def check_config(cfg) -> dict:
    """The engine options of ``cfg`` (``EngineConfig``) that the kernels implement; anything else raises."""
    from ..core.engine import EXTRA
    opt = {**EXTRA, **cfg.extra}
    need = dict(dim=3, scale='none', vote_scale=False, gate='radius', vote_weight='count', decision='line',
                vote_dof='gravity')
    bad = {k: getattr(cfg, k) for k, v in need.items() if getattr(cfg, k) != v}
    if opt['tuple'] != 'triple_gravity':
        bad['extra.tuple'] = opt['tuple']
    if opt['fit'] != 'full':
        bad['extra.fit'] = opt['fit']
    for k in ('vote_max_error', 'soft', 'scale_gate', 'min_ratio'):
        if opt[k]:
            bad[f'extra.{k}'] = opt[k]
    if opt['kind_match']:
        bad['extra.kind_match'] = True
    if not 0 < int(cfg.groups) <= 64:
        bad['groups'] = cfg.groups
    if bad:
        raise NotImplementedError(f'triple kernels: unsupported engine values {bad}')
    return opt


def _expand(t) -> torch.Tensor:
    """Sorted pooled-pair keys (group << 56 | query object << 36 | map object), each as often as it was counted
    (the sorted member keys of the quads' path; for the comparison with the engine)."""
    used = t.keys != -1
    return torch.sort(torch.repeat_interleave(t.keys[used], t.count[used].long())).values


class TripleBackend:
    """Map structures on the GPU (map objects, map triples, lookup grid, object grid) and the query pipeline."""

    def __init__(self, xm: np.ndarray, tuples: np.ndarray, hashes: np.ndarray, cfg, device: str = 'cuda'):
        self.cfg, self.opt = cfg, check_config(cfg)
        self.device = device
        xm = np.asarray(xm, np.float64)
        assert len(xm) < 1 << 23, 'pooled-pair keys pack 23 bits per map object'
        self.xm = torch.as_tensor(xm, device=device).contiguous()
        self.mtup = torch.as_tensor(np.asarray(tuples, np.int32), device=device).contiguous()
        self.T = len(tuples)
        self.cap = int(cfg.query_cap)
        self.grid = KT.TripleGrid(hashes, cfg.hash_radius)
        self.objects = K.ObjectGridT(TO.ObjectGrid(xm, cfg.count_radius))
        self.radii = torch.as_tensor(np.asarray(cfg.pool_radii, np.float64), device=device)
        self.n_ang = int(round(2 * math.pi / math.radians(cfg.vote_angle_deg)))
        self.ang_step = 2 * math.pi / self.n_ang
        self.sh = int(self.cap * self.T).bit_length()
        assert self.sh + 21 <= 62
        self._pinned = torch.empty((0, 3), dtype=torch.float64).pin_memory()
        self.member_cap = 2048                  # members of all groups per query before the repeat (validation: < 1k)
        self.repeats = 0                        # queries repeated because the member buffers were too small

    def upload(self, x_np: np.ndarray) -> torch.Tensor:
        n = len(x_np)
        if len(self._pinned) < n:
            self._pinned = torch.empty((max(n, 2 * len(self._pinned)), 3), dtype=torch.float64).pin_memory()
        buf = self._pinned[:n]
        buf.numpy()[:] = x_np
        return buf.to(self.device, non_blocking=True)

    # ---- stages (exposed for the stage-by-stage comparison) --------------------------------------
    def pool(self, x):
        return KT.pool(x, self.cfg, self.cap, int(self.cfg.take))

    def descriptors(self, x, pool, ntup):
        return KT.descriptors(x, pool, ntup, float(self.cfg.order_slack))

    def rows_of(self, keys):
        """(slot, map tuple row) of sorted lookup keys."""
        eb = self.grid.ebits
        return keys >> (eb + 5), self.grid.rows[(keys & ((1 << eb) - 1))].long()

    # ---- whole query ---------------------------------------------------------------------------------
    def run(self, x_np: np.ndarray, timed: bool = False, keep: bool = False, member_cap: int | None = None) -> dict:
        """Pose groups of one query (result keys of ``Backend.run_vote``). ``keep``: also return the GPU
        tensors of the stages (comparison with the engine; the candidates are then always sorted).
        ``member_cap``: size of the member buffers (default ``self.member_cap``)."""
        cfg, opt = self.cfg, self.opt
        G = int(cfg.groups)
        clock = _Clock(timed)
        N = len(x_np)
        res = dict(n=N, tuples=0, probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int))
        if N < max(int(opt['min_landmarks']), 4):
            res['timing'] = clock.times()
            return res
        x = self.upload(np.asarray(x_np, np.float64))
        pool, ntup = self.pool(x)
        clock.mark('pool_s')
        h, good = self.descriptors(x, pool, ntup)
        clock.mark('desc_s')
        cap = int(opt['max_candidates'])
        keys = self.grid.keys(h, good, sort_above=0 if keep else cap)     # waits for the number of pairs
        n_all = len(keys)
        keys = keys[:cap]
        n = len(keys)
        clock.mark('lookup_s')
        scal = torch.stack([torch.clamp(ntup[0].long(), max=self.cap), good.long().sum()])
        res['candidates'] = n_all
        if keep:
            res['_t'] = dict(x=x, pool=pool, ntup=ntup, h=h, good=good, keys=keys)
        if not n:
            s = scal.cpu().numpy()
            res.update(tuples=int(s[0]), probes=int(s[1]), timing=clock.times())
            return res
        cand, tq, ok = KT.fit(keys, self.grid.ebits, self.grid.rows, pool, x, self.mtup, self.xm, cfg.fit_radius)
        clock.mark('fit_s')
        bins, pair, nfits = KT.vote_bins(tq, ok, cand, self.T, float(cfg.vote_cell), self.ang_step, self.n_ang)
        sb, order = torch.sort(bins)
        rank = torch.cumsum(K.run_starts(sb), 0) - 1
        inv, ub, k2, nb = K.bin_scatter(sb, order, rank, n, pair, self.sh)
        votes = KT.vote_distinct(k2, self.sh)
        u0, u = (int(v) for v in nb.cpu().numpy())        # waits for the number of bins
        if keep:
            res['_t'].update(cand=cand, tq=tq, ok=ok, pair=pair, inv=inv, ub=ub, bin_votes=votes, u0=u0, u=u)
        if not u:                                          # no candidate passed the residual gate
            s = scal.cpu().numpy()
            res.update(tuples=int(s[0]), probes=int(s[1]), fits=0, timing=clock.times())
            return res
        top0 = torch.topk(votes[:u0], min(4 * G, u0))
        top1 = torch.topk(votes[u0:u], min(4 * G, u - u0))
        table, gvotes, ng = KT.vote_choose(top0, top1, ub, u0, G, float(cfg.vote_cell), self.ang_step, 2 * n)
        clock.mark('vote_s')
        mcap = min(n, member_cap or self.member_cap)
        pairs, cnt1 = KT.members(inv[:n], inv[n:], table, cand, pool, self.mtup, mcap)
        bestq, bestm = KT.best(pairs, G, N, len(self.xm))
        clock.mark('pool_pairs_s')
        if keep:
            res['_t'].update(table=table, gvotes=gvotes, ng=ng, skey_vote=_expand(pairs))
        if opt['regroup']:
            gpose = KT.group_pool(pairs, bestq, bestm, ng, G, x, self.xm, self.radii)
            clock.mark('pooled_fit_s')
            pairs, gvotes, cnt2 = KT.regroup(cand, ok, pool, x, self.mtup, self.xm, gpose, ng, float(opt['regroup']),
                                             self.T, G, mcap)
            cnt1 = torch.cat([cnt1, 3 * cnt2])
            bestq, bestm = KT.best(pairs, G, N, len(self.xm))
            clock.mark('regroup_s')
            if keep:
                res['_t'].update(gpose=gpose, skey_regroup=_expand(pairs))
        gout, matches = KT.group_solve(pairs, bestq, bestm, ng, G, x, self.xm, self.objects, self.radii,
                                       float(cfg.final_radius or 0.0))
        clock.mark('group_s')
        tr = torch.cat([cnt1.max().double().reshape(1), scal.double(), nfits.double(), ng.double(), gvotes.double(),
                        gout.reshape(-1), matches.double().reshape(-1)]).cpu().numpy()
        clock.mark('transfer_s', sync=False)
        if tr[0] > 3 * mcap:                               # member tables too small: once more with room for all
            self.repeats += 1
            out = self.run(x_np, timed, keep, member_cap=n)
            out['repeated'] = 1
            return out
        res.update(tuples=int(tr[1]), probes=int(tr[2]), fits=int(tr[3]), members=int(tr[0]) // 3)
        tr = tr[4:]
        g_n = int(tr[0])
        gv = tr[1:1 + G].astype(np.int64)
        go = tr[1 + G:1 + G + 27 * G].reshape(G, 27)
        mt = tr[1 + G + 27 * G:].reshape(G, N, 2).astype(np.int64)
        nmatch = go[:, 2].astype(np.int64)
        pose = np.concatenate([np.full(nmatch[g], g) for g in range(g_n)]) if g_n else np.zeros(0, np.int64)
        mq = np.concatenate([mt[g, :nmatch[g], 0] for g in range(g_n)]) if g_n else np.zeros(0, np.int64)
        mm = np.concatenate([mt[g, :nmatch[g], 1] for g in range(g_n)]) if g_n else np.zeros(0, np.int64)
        res.update(groups=g_n, votes=gv[:g_n], pairs=go[:g_n, 0].astype(np.int64), count=go[:g_n, 1].astype(np.int64),
                   R_pool=go[:g_n, 3:12].reshape(-1, 3, 3), t_pool=go[:g_n, 12:15].copy(),
                   R=go[:g_n, 15:24].reshape(-1, 3, 3), t=go[:g_n, 24:27].copy(),
                   match_pose=pose, match_q=mq, match_m=mm, timing=clock.times())
        return res

    def warmup(self) -> None:
        """One query on map objects around the first one (kernel compilation, allocator)."""
        xm = self.xm.cpu().numpy()
        local = xm[np.linalg.norm(xm[:, :2] - xm[0, :2], axis=1) < 50] - xm[0]
        self.run(local)
