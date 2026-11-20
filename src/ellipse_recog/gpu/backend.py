"""Batch back-end of the tuple hash on the GPU: query object positions in, ranked candidates out.

``Backend`` is built once per map. ``run`` evaluates every candidate of a query in one batch:

1. query tuple selection (map rule of ``_map_rule_pool``: 5 nearest neighbours, largest span first, cap);
2. the 24 orderings and the descriptor of every tuple (rule of ``Descriptor.variants``);
3. descriptor lookup (exchangeable, see below), pairs sorted by (probe, map tuple row);
4. 4-point rigid fit of every pair with the residual gate ``fit_radius``;
5. match count of every pose against the map objects (rule of ``ExtraVerifier``);
6. optional pose votes in (x, y, yaw) bins.

``impl='kernels'`` runs the custom kernels of ``kernels.py`` (stages 4 and 5 as two kernels; ``fused``
runs one kernel, slower: one warp per 32 pairs gives too few warps for the latency-bound count);
``impl='torch'`` runs the PyTorch operations of ``torch_ops.py`` (stage 1 on the processor). Both give
the candidates in the same canonical order: probe = 24 x tuple + ordering (index into ``PERM``),
then map tuple row. Ties in the count are broken by this order.

The lookup is any object with ``query(q (Q, 6)) -> (query row, map tuple row)``; an object that also
has ``pairs(h, good)`` (``kernels.HashGridK``) gets the uncompacted probes directly. ``make_lookup``
builds the lookups of ``lookup_grid.py`` / ``lookup_kdtree.py`` (float32 distance tests) with the radius
plus a margin inside ``ExactLookup``, which keeps the pairs whose float64 distance is within the radius;
the candidate pairs then equal those of the processor code with every lookup.

``run_vote`` is the vote-first decision of ``ours_vote`` (same result keys as ``VoteFirst.run``): votes on
two grids in custom kernels (both grids in one array: one sort for the bins, one for the distinct
(bin, pair) keys, one wait for the bin counts), ``torch.topk`` on the same vote tensors as the reference
(its tie order is not by index), one kernel for the stable merge of the two top lists and the greedy
group selection, pooled pairs by mutual best support, and one kernel with one block per group for the
pooled fit, the fixed passes, the match count (float32 in the reference's operation order) and the final
fits. Host waits per query: the pair count, the kept fits, the bin counts, the final transfer.
``fused_votes = False`` runs the earlier vote stage with torch operations (same result). With ``lookup=torch_ops.HashGrid`` plugged in, every output equals the reference on the
validation split; the built-in float64 grid differs from its float32 test by single pairs at the radius.

The ``processor_*`` functions are the processor code of every stage (``tuplehash`` and ``ours``), the
reference for the tests and the benchmark.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from . import kernels as K
from . import torch_ops as TO

PERM_T = None   # (24, 4) int64 on the GPU, set on first use


def _perm(device):
    global PERM_T
    if PERM_T is None or PERM_T.device != torch.device(device):
        PERM_T = torch.as_tensor(K.PERM, dtype=torch.int64, device=device)
    return PERM_T


@dataclass
class BatchResult:
    """All candidates of one query. GPU tensors: ``keys`` (K,) pair keys (slot << 32 | map row) in canonical
    order, ``Rt`` (K, 12) pose (R row-major, t), ``count`` (K,) int32 (-1 = fails the residual gate),
    ``pool`` (T, 4). Numpy: the ``top`` best candidates by count (descending, ties in canonical order)."""
    n_objects: int
    n_tuples: int = 0
    n_probes: int = 0
    n_pairs: int = 0
    n_fits: int = 0
    keys: torch.Tensor | None = None
    Rt: torch.Tensor | None = None
    count: torch.Tensor | None = None
    pool: torch.Tensor | None = None
    top_index: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    top_count: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    top_R: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    top_t: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    top_qv: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), int))
    top_mv: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), int))
    votes: dict | None = None
    times: dict = field(default_factory=dict)

    @property
    def max_count(self) -> int:
        return int(self.top_count[0]) if len(self.top_count) else 0

    def counters(self) -> dict:
        return dict(objects=self.n_objects, tuples=self.n_tuples, probes=self.n_probes, candidates=self.n_pairs,
                    fits=self.n_fits, max_count=self.max_count)


class Backend:
    def __init__(self, index, cfg, *, cap: int = 1024, take: int | None = None, impl: str = 'kernels',
                 lookup=None, fused: bool = False, lookup_chunk: int | None = None, device: str = 'cuda',
                 count_local: bool = False, count_center=None):
        if take is not None and not 3 <= take <= 5:
            raise NotImplementedError('query tuples: the map rule of tuple_pool or wide_pool with 3 to 5 neighbours')
        d = index.descriptor
        if (d.kind, d.dimension, d.points, d.scale_invariant) != ('frame', 3, 4, False):
            raise NotImplementedError('only the metric 3D frame descriptor of four points is implemented')
        if impl not in ('kernels', 'torch'):
            raise ValueError(f'unknown impl {impl!r}')
        self.index, self.cfg, self.cap, self.impl, self.fused, self.device = index, cfg, cap, impl, fused, device
        self.take, self.lookup_chunk = take, lookup_chunk
        # match count of the vote decision (docs/scale_limits.md): count_local (option, off by default) takes the
        # differences to the map objects in float64; count_center (a precision test of the reference count) replaces
        # the map centre of its float32 positions
        self.count_local, self.count_center = bool(count_local), count_center
        self._cap_order = None
        self.fused_votes = True
        self.no_kept_wait = True             # all candidates in the vote kernels: no wait for the kept fits
        self._vote_grid = None
        self._pinned = torch.empty((0, 3), dtype=torch.float64).pin_memory()
        # the in-place lookup (lookup_inplace.InplaceGrid) holds the map tuples in its layout order (a candidate's row
        # indexes them) and, without stored descriptors, the map objects: no second copy of either
        lk_xm = getattr(lookup, 'xm', None)
        self.xm = lk_xm if lk_xm is not None else \
            torch.as_tensor(index.xy, dtype=torch.float64, device=device).contiguous()
        if hasattr(lookup, 'tup'):          # plain (mtup) or 8-byte map quads (mtup None: compact pipeline only)
            self.mtuples, self.n_tuples = lookup.mtup, int(lookup.M)
            self.tup = lookup.tup
        else:
            self.mtuples = torch.as_tensor(np.asarray(index.tuples, dtype=np.int32), device=device).contiguous()
            self.n_tuples = len(self.mtuples)
            self.tup = (self.mtuples, None, None, None, None, np.int32(0))
        self.member_cap = 16384             # members of all groups per query before the repeat (compact pipeline)
        self.repeats = 0
        # tag weight of the query cap (docs/spires_e2e.md; off by default): set per query by the method
        self.query_tag, self.tag_weight = None, 1.0
        if impl == 'kernels':
            self.lookup = lookup if lookup is not None else K.HashGridK(index.hashes, cfg.hash_radius, device)
            self._objects = None             # dense grid of the top-count decision, built on first use
            if not hasattr(self.lookup, 'pairs') and not hasattr(self.lookup, 'candidates'):
                self.prepare_cap_order()     # ahead of the first query above the candidate cap
        else:
            self.lookup = lookup if lookup is not None else TO.HashGrid(index.hashes, cfg.hash_radius)
            self.objects = TO.ObjectGrid(index.xy, cfg.verification_radius)
            self._pool_cpu = None

    @property
    def objects(self):
        if self.impl == 'kernels' and self._objects is None:
            self._objects = K.ObjectGridK(self.index.xy, self.cfg.verification_radius, device=self.device)
        return self._objects

    @objects.setter
    def objects(self, v):
        self._objects = v

    def upload(self, x_np: np.ndarray) -> torch.Tensor:
        """Query objects to the GPU through a pinned buffer (a pageable copy waits for the device)."""
        n = len(x_np)
        if len(self._pinned) < n:
            self._pinned = torch.empty((max(n, 2 * len(self._pinned)), 3), dtype=torch.float64).pin_memory()
        buf = self._pinned[:n]
        buf.numpy()[:] = x_np
        return buf.to(self.device, non_blocking=True)

    # ---- stages (kernels) ----------------------------------------------------------------------
    def pool(self, x: torch.Tensor):
        """x (N, 3) float64 -> (pool (cap, 4) int32, number of tuples (1,) int32). With ``query_tag`` (N,) bool and
        ``tag_weight`` != 1 the cap keeps tuples with a tagged landmark preferentially (``kernels.tag_cap``)."""
        return K.pool(x, self.cfg, self.cap, self.take, self.query_tag, self.tag_weight)

    def descriptors(self, x, pool, ntuples):
        """-> (h (24 cap, 6) float64, good (24 cap,) uint8), slot = 24 x tuple + ordering."""
        return K.descriptors(x, pool, ntuples, self.cfg.noise)

    def pairs(self, h, good) -> torch.Tensor:
        """Lookup of the good probes; sorted pair keys (slot << 32 | map tuple row)."""
        if hasattr(self.lookup, 'pairs'):
            return self.lookup.pairs(h, good)
        return torch.sort(self._external_pairs(h, good)).values

    def _external_pairs(self, h, good):
        """Pair keys from an external lookup, in the lookup's order (probes in chunks of ``lookup_chunk``)."""
        slot = torch.nonzero(good).squeeze(1)
        dtype = getattr(self.lookup, 'dtype', torch.float32)
        q = h[slot].to(dtype).contiguous()
        step = self.lookup_chunk or max(len(q), 1)
        parts = []
        for a in range(0, len(q), step):
            qrow, mrow = self.lookup.query(q[a:a + step])
            parts.append((slot[qrow.long() + a] << 32) | mrow.long())
        return torch.cat(parts) if parts else slot[:0]

    def fit(self, x, pool, keys):
        """-> (Rt (K, 12), rms (K,), count (K,) int32 with 0 = passes the residual gate, -1 = not)."""
        return K.fit_pairs(keys, pool, x, self.mtuples, self.xm, self.cfg.fit_radius)

    def counts(self, x, pool, keys, Rt, count):
        """Match counts of the pairs that pass the gate (in place in ``count``)."""
        return K.count_pairs(keys, pool, self.mtuples, Rt, x, self.objects, count)

    def fit_count(self, x, pool, keys):
        """Fused fit and count. -> (Rt, rms, count with -1 = fails the gate)."""
        return K.fit_count(keys, pool, x, self.mtuples, self.xm, self.cfg.fit_radius, self.objects)

    def votes(self, Rt, count, cell=3.0, yaw_step=math.radians(10), shift=0.0, top=5):
        """Pose votes of the pairs with a pose: bin per pair (-1 without pose), bin sizes, and the
        ``top`` largest bins with the indices of their pairs."""
        key = K.vote_keys(Rt, count, cell, yaw_step, shift)
        return _bins(key, top)

    def vertices(self, keys, pool):
        """Ordered query tuple and map tuple of every pair key (GPU, int64)."""
        slot, row = keys >> 32, keys & 0xffffffff
        qv = pool.long()[slot // 24].gather(1, _perm(keys.device)[slot % 24])
        return qv, self.mtuples.long()[row]

    # ---- whole back-end ------------------------------------------------------------------------
    def run(self, x_np: np.ndarray, top: int = 8, votes: bool = False, timed: bool = False) -> BatchResult:
        """Every candidate of one query.

        Stage times: with ``timed`` the host waits for the GPU after every stage (wall times, used by the
        benchmark); without, the only waits are the pair count after the lookup and the final transfer,
        and the stage times are GPU times between CUDA events (``batch_s`` is always the wall time)."""
        if self.impl == 'torch':
            return self._run_torch(x_np, top, votes, timed)
        clock = _Clock(timed)
        out = BatchResult(len(x_np))
        x = self.upload(x_np)
        pool, ntup = self.pool(x)
        clock.mark('pool_s')
        h, good = self.descriptors(x, pool, ntup)
        clock.mark('desc_s')
        keys = self.pairs(h, good)
        clock.mark('lookup_s')
        if self.fused:
            Rt, rms, count = self.fit_count(x, pool, keys)
            clock.mark('fit_count_s')
        else:
            Rt, rms, count = self.fit(x, pool, keys)
            clock.mark('fit_s')
            self.counts(x, pool, keys, Rt, count)
            clock.mark('count_s')
        self._finish(out, pool, ntup, good, keys, Rt, count, top)
        clock.mark('rank_s', sync=False)
        if votes:
            out.votes = self.votes(Rt, count)
            clock.mark('vote_s', sync=True)
        out.times = clock.times()
        return out

    # ---- vote-first decision (rules of methods/ours_vote.py) -------------------------------------
    def run_vote(self, x_np: np.ndarray, vote: dict, timed: bool = False) -> dict:
        """Candidates, votes, groups, pooled fits, counts and final fits of one query, with the result keys of
        ``ours_vote.VoteFirst.run`` (decide with ``ours_vote.decide``). One transfer at the end; the host
        waits for the pair count, the number of kept fits and the bin counts (``torch.unique``)."""
        if self.impl != 'kernels':
            raise NotImplementedError('the vote decision runs with the kernels; the torch reference is ours_vote')
        if self.mtuples is None:
            raise ValueError('8-byte map quads need the compact pipeline (gpu.compact)')
        self._ensure_vote_grid()
        G = int(vote['groups'])
        assert 0 < G < 127
        clock = _Clock(timed)
        N = len(x_np)
        res = dict(n=N, tuples=0, probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int))
        x = self.upload(x_np)
        pool, ntup = self.pool(x)
        clock.mark('pool_s')
        h, good = self.descriptors(x, pool, ntup)
        clock.mark('desc_s')
        keys, n = self._vote_pairs(h, good, int(vote['max_candidates']))
        clock.mark('lookup_s')
        Rt, rms, count = self.fit(x, pool, keys)
        clock.mark('fit_s')
        scal = torch.stack([torch.clamp(ntup[0].long(), max=len(pool)), good.long().sum()]).double()
        res['candidates'] = int(n)
        nfits = None
        if self.no_kept_wait and len(keys):
            # every candidate enters the vote kernels; those that failed the gate carry a sentinel bin key
            kept, nfits = None, None
        else:
            kept = torch.nonzero(count >= 0).squeeze(1)
            res['fits'] = int(len(kept))
            if not len(kept):
                res.update(tuples=int(scal[0]), probes=int(scal[1]), timing=clock.times())
                return res
        ny = int(round(2 * math.pi / math.radians(vote['yaw_step_deg'])))
        ystep, cell = 2 * math.pi / ny, float(vote['cell'])
        sh = int(self.cap * self.n_tuples).bit_length()
        if kept is None:
            inv0, inv1, t0, t1, ng, gvotes, nfits = self._votes_fused(Rt, keys, None, G, cell, ystep, ny, sh, count)
            kept = torch.arange(len(keys), device=keys.device)
        elif self.fused_votes:
            inv0, inv1, t0, t1, ng, gvotes, _ = self._votes_fused(Rt, keys, kept, G, cell, ystep, ny, sh)
        else:
            inv0, inv1, t0, t1, ng, gvotes, _ = self._votes_torch(Rt, keys, kept, G, cell, ystep, ny, sh)
        clock.mark('vote_s')
        gid, pkey = K.vote_members(inv0, inv1, t0, t1, keys, kept, pool, self.mtuples)
        skey = torch.sort(pkey).values
        packed, bestq, bestm = K.pool_runs(skey, G, N, len(self.index.xy))
        clock.mark('pool_pairs_s')
        radii = torch.as_tensor(np.asarray(vote['pool_radii'], dtype=np.float64), device=self.device)
        gout, matches = K.group_solve(skey, packed, bestq, bestm, ng, G, x, self.xm, self._vote_grid, radii,
                                      float(vote['final_radius'] or 0.0))
        clock.mark('group_s')
        if nfits is not None:
            scal = torch.cat([scal, nfits.double()])
        tr = torch.cat([scal, ng.double(), gvotes.double(), gout.reshape(-1), matches.double().reshape(-1)]).cpu().numpy()
        clock.mark('transfer_s', sync=False)
        res.update(tuples=int(tr[0]), probes=int(tr[1]))
        if nfits is not None:
            res['fits'] = int(tr[2])
        tr = tr[len(scal):]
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

    def _ensure_vote_grid(self):
        if self._vote_grid is None:              # the engine's rule: dense cells, occupied cells only for wide maps
            self._vote_grid = K.count_grid(np.asarray(self.index.xy, np.float64), self.cfg.verification_radius,
                                           self.xm, self.count_local, self.count_center)
            K.check_key_limits(n_map=len(self.index.xy))

    def run_vote_compact(self, x_np: np.ndarray, vote: dict, timed: bool = False, member_cap: int | None = None) -> dict:
        """``run_vote`` with 8 bytes per candidate (docs/scale_quads.md, item S2 of the scale plan for the quads; needs
        the in-place lookup). The lookup writes the candidate keys (slot << 32 | layout row) and an int32 twin mask per
        candidate (earlier orderings of the same query tuple that hit the same map quad). Per grid, one kernel fits every
        candidate again (the code of ``fit_pairs``) and writes its bin key, or a sentinel when it fails the gate or when
        a twin with the same bin passes the gate (the reference counts distinct (query tuple, map quad) pairs per bin);
        sorted keys and their run lengths are the reference's vote tensor of that grid, so ``torch.topk`` sees the same
        tensor. The chosen bins by key; the members write their pooled-pair keys (fit recomputed); ``pool_runs`` and
        ``group_solve`` with the per-map-object maxima in a hash table (no array over the map objects). Same answers as
        ``run_vote`` at the same cap; ``vote['max_candidates'] = 0`` lifts the cap.

        Glue in libraries: allocation, ``torch.sort`` (bin keys, member keys), ``torch.cumsum`` (run starts),
        ``torch.topk`` (the reference's operation and tie order), ``torch.cat`` and one copy to the host. Host waits:
        the number of pairs, the number of bins of each grid, the final transfer."""
        from . import kernels_scale as KS
        if not hasattr(self.lookup, 'candidates'):
            raise ValueError('the compact pipeline needs the in-place lookup')
        self._ensure_vote_grid()
        G = int(vote['groups'])
        assert 0 < G < 127
        clock = _Clock(timed)
        N = len(x_np)
        res = dict(n=N, tuples=0, probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int))
        x = self.upload(x_np)
        pool, ntup = self.pool(x)
        clock.mark('pool_s')
        h, good = self.descriptors(x, pool, ntup)
        clock.mark('desc_s')
        cap = vote['max_candidates']
        cap = None if cap is None or int(cap) <= 0 else int(cap)          # 0 or None: no cap
        cand, n_all, twin = self.lookup.candidates(h, good, cap, nper=24, aux=True)
        del h
        n = len(cand)
        clock.mark('lookup_s')
        scal = torch.stack([torch.clamp(ntup[0].long(), max=len(pool)), good.long().sum()]).double()
        res['candidates'] = int(n_all)
        ny = int(round(2 * math.pi / math.radians(vote['yaw_step_deg'])))
        ystep, cell = 2 * math.pi / ny, float(vote['cell'])
        fr = float(self.cfg.fit_radius)
        nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
        grids = []
        for g in (0, 1):                                   # waits twice for the number of bins
            keys = K.q2_bins(cand, twin, pool, x, self.tup, self.xm, fr, cell, ystep, ny, g, nfits)
            grids.append(KS.key_runs(keys))
            del keys
        del twin
        clock.mark('fit_vote_s')
        (ub0, v0), (ub1, v1) = grids
        if not len(ub0):                                   # no candidate passed the residual gate
            s_ = scal.cpu().numpy()
            res.update(tuples=int(s_[0]), probes=int(s_[1]), fits=0, timing=clock.times())
            return res
        top0 = torch.topk(v0, min(4 * G, len(v0)))
        top1 = torch.topk(v1, min(4 * G, len(v1)))
        gkey, gvotes, ng = K.q2_choose(top0, top1, ub0, ub1, G, cell, ystep)
        res['bins'] = len(ub0) + len(ub1)
        del grids, ub0, ub1, v0, v1, top0, top1
        clock.mark('vote_s')
        mcap = member_cap or self.member_cap
        mkey, cnt = K.q2_members(cand, pool, x, self.tup, self.xm, fr, cell, ystep, ny, gkey, ng, 4 * mcap)
        skey = torch.sort(mkey).values
        del mkey
        packed, bestq, hk, hv, tbits = K.q2_pool_runs(skey, G, N)
        clock.mark('pool_pairs_s')
        radii = torch.as_tensor(np.asarray(vote['pool_radii'], dtype=np.float64), device=self.device)
        gout, matches = K.q2_group_solve(skey, packed, bestq, hk, hv, tbits, ng, G, x, self.xm, self._vote_grid, radii,
                                         float(vote['final_radius'] or 0.0))
        clock.mark('group_s')
        tr = torch.cat([cnt.double(), scal, nfits.double(), ng.double(), gvotes.double(), gout.reshape(-1),
                        matches.double().reshape(-1)]).cpu().numpy()
        clock.mark('transfer_s', sync=False)
        if tr[0] > 4 * mcap:                               # member keys did not fit: once more with room for all
            self.repeats += 1
            out = self.run_vote_compact(x_np, vote, timed, member_cap=int(tr[0]) // 4 + 1)
            out['repeated'] = 1
            return out
        res.update(tuples=int(tr[1]), probes=int(tr[2]), fits=int(tr[3]), members=int(tr[0]) // 4)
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

    def _votes_torch(self, Rt, keys, kept, G, cell, ystep, ny, sh):
        """Vote stage with torch operations (bins, distinct-pair votes, torch.topk, greedy selection)."""
        b0, b1, pair = K.vote_bins(Rt, keys, kept, self.n_tuples, cell, ystep, ny)
        # vote_ops.distinct_votes with sorts and prefix sums (one wait for both bin counts): bins in sorted key
        # order and their distinct-pair votes, the same tensor as the reference's torch.unique + bincount
        parts, nbins = [], []
        for b in (b0, b1):
            sb, order = torch.sort(b)
            first = torch.ones(len(sb), dtype=torch.int64, device=sb.device)
            first[1:] = (sb[1:] != sb[:-1]).long()
            rank = torch.cumsum(first, 0) - 1
            inv = torch.empty_like(rank)
            inv[order] = rank
            ub = torch.empty_like(sb)
            ub[rank] = sb
            s2 = torch.sort((inv << sh) | pair).values
            new2 = torch.ones(len(s2), dtype=torch.int64, device=s2.device)
            new2[1:] = (s2[1:] != s2[:-1]).long()
            votes = torch.zeros(len(s2), dtype=torch.int64, device=s2.device).index_add_(0, s2 >> sh, new2)
            parts.append((inv, ub, votes))
            nbins.append(rank[-1:] + 1)
        nb = torch.cat(nbins).cpu().numpy()
        grids = []
        for (inv, ub, votes), shift, u in zip(parts, (0.0, 0.5), nb):
            ub, votes = ub[:u], votes[:u]
            kx, ky, ka = (ub >> 32) - (1 << 22), ((ub >> 8) & 0xffffff) - (1 << 22), ub & 0xff
            center = torch.stack([(kx.double() - shift + 0.5) * cell, (ky.double() - shift + 0.5) * cell,
                                  (ka.double() - shift + 0.5) * ystep], 1)
            grids.append((inv, votes, center))
        cand = []                                          # vote_ops.select_groups, same torch.topk input
        for g, (_, votes, center) in enumerate(grids):
            top = torch.topk(votes, min(4 * G, len(votes)))
            cand.append((torch.full_like(top.indices, g), top.indices, top.values, center[top.indices]))
        grid_id, bin_id, cvotes, ccenter = (torch.cat(v) for v in zip(*cand))
        order = torch.argsort(cvotes, descending=True, stable=True)
        grid_id, bin_id, cvotes = grid_id[order], bin_id[order], cvotes[order]
        ccenter = ccenter[order].contiguous()
        keep, ng, t0, t1 = K.vote_select(ccenter, grid_id.contiguous(), bin_id.contiguous(), G, cell, ystep,
                                         len(grids[0][1]), len(grids[1][1]))
        gvotes = cvotes[keep.long()]
        return grids[0][0], grids[1][0], t0, t1, ng, gvotes, None

    def _votes_fused(self, Rt, keys, kept, G, cell, ystep, ny, sh, count=None):
        """Vote stage in custom kernels: both grids in one array, one sort for the bins and one for the
        distinct (bin, pair) keys, one wait for the two bin counts, torch.topk on the same vote tensors as
        the reference, then one kernel for the merge of the two top lists and the greedy selection."""
        nfits = None
        if kept is None:                     # all candidates, sentinel keys for those that failed the gate
            n = len(keys)
            bins, pair, nfits = K.vote_bins3(Rt, keys, count, self.n_tuples, cell, ystep, ny)
        else:
            n = len(kept)
            bins, pair = K.vote_bins2(Rt, keys, kept, self.n_tuples, cell, ystep, ny)
        sb, order = torch.sort(bins)
        rank = torch.cumsum(K.run_starts(sb), 0) - 1
        inv, ub, k2, nb = K.bin_scatter(sb, order, rank, n, pair, sh)
        s2 = torch.sort(k2).values
        votes = K.bin_votes(s2, sh)
        u0, u = (int(v) for v in nb.cpu().numpy())
        u1 = u - u0
        top0 = torch.topk(votes[:u0], min(4 * G, u0))
        top1 = torch.topk(votes[u0:u], min(4 * G, u1))
        table, gvotes, ng = K.vote_choose(top0, top1, ub, u0, G, cell, ystep, 2 * n)
        return inv[:n], inv[n:], table, table, ng, gvotes, nfits

    def prepare_cap_order(self):
        """Data of the cap order for an external lookup (map descriptors in float64, 2 x radius grid origin)."""
        hm = getattr(self.lookup, 'h64', None)
        if hm is None:
            hm = torch.as_tensor(np.asarray(self.index.hashes, np.float64), device=self.device)
        c = 2.0 * float(self.cfg.hash_radius)
        lo = torch.as_tensor(np.asarray(self.index.hashes).min(0) - c, dtype=torch.float64, device=self.device)
        self._cap_order = (hm, lo, c, max(26, int(len(self.index.hashes) - 1).bit_length()))

    def _vote_pairs(self, h, good, cap: int):
        """Candidate keys (slot << 32 | map row) and their number before the cap. Above ``cap`` the first
        ``cap`` are kept in the order of ``torch_ops.HashGrid.query`` (probe, cell offset, map row), as in
        ``ours_vote``."""
        if hasattr(self.lookup, 'candidates'):   # lookup_inplace.InplaceGrid: the same candidates, tested in place
            return self.lookup.candidates(h, good, cap)
        if hasattr(self.lookup, 'pairs'):
            keys = self.lookup.pairs(h, good, with_cell=True)
            n = len(keys)
            keys = keys[:cap]
            rb = self.lookup.rowbits
            return ((keys >> (rb + 6)) << 32) | (keys & ((1 << rb) - 1)), n
        keys = self._external_pairs(h, good)
        n = len(keys)
        if n > cap:                          # the reference's order decides which candidates the cap keeps
            if self._cap_order is None:
                self.prepare_cap_order()
            hm, lo, c, rb = self._cap_order
            ok = torch.sort(K.cap_order_keys(keys, h, hm, lo, c, float(self.cfg.hash_radius), rb)).values[:cap]
            keys = ((ok >> (rb + 6)) << 32) | (ok & ((1 << rb) - 1))
        return keys[:cap], n

    def _finish(self, out, pool, ntup, good, keys, Rt, count, top):
        """Ranking, then one transfer of the counters and of the best candidates to the processor."""
        Kn, dev = len(keys), keys.device
        idx = torch.arange(Kn, device=dev)
        rank = torch.where(count >= 0, (count.long() << 32) | (0xffffffff - idx), torch.full_like(idx, -1))
        best = torch.topk(rank, min(top, Kn)).indices if Kn else idx[:0]
        qv, mv = self.vertices(keys[best], pool)
        T = torch.clamp(ntup.long(), max=len(pool)).reshape(1) if ntup is not None \
            else torch.full((1,), len(pool), dtype=torch.long, device=dev)
        scal = torch.cat([T, good.long().sum().reshape(1), (count >= 0).long().sum().reshape(1)]).double()
        k = len(best)
        packed = torch.cat([scal, best.double(), count[best].double(), Rt[best].reshape(-1), qv.double().reshape(-1),
                            mv.double().reshape(-1)]).cpu().numpy()
        out.n_tuples, out.n_probes, out.n_fits = (int(v) for v in packed[:3])
        out.n_pairs = Kn
        o = 3
        ti, c = packed[o:o + k].astype(np.int64), packed[o + k:o + 2 * k].astype(np.int64)
        o += 2 * k
        rt = packed[o:o + 12 * k].reshape(k, 12)
        o += 12 * k
        q4, m4 = packed[o:o + 4 * k].reshape(k, 4).astype(np.int64), packed[o + 4 * k:o + 8 * k].reshape(k, 4).astype(np.int64)
        keep = c >= 0
        out.top_index, out.top_count, out.top_qv, out.top_mv = ti[keep], c[keep], q4[keep], m4[keep]
        out.top_R, out.top_t = rt[keep, :9].reshape(-1, 3, 3), rt[keep, 9:].copy()
        out.keys, out.Rt, out.count, out.pool = keys, Rt, count, pool[:out.n_tuples]

    def _run_torch(self, x_np, top, votes, timed):
        """The same back-end with the PyTorch operations of ``torch_ops`` (tuple selection on the processor)."""
        from ..methods.ours import _map_rule_pool
        out = BatchResult(len(x_np))
        cfg = self.cfg
        clock = _Clock(timed)
        if self._pool_cpu is None:
            self._pool_cpu = _map_rule_pool(self.cap, self.take)
        pool_np = self._pool_cpu(x_np, np.zeros((len(x_np), 1)), self.index.descriptor, cfg, 'geometry')
        x = self.upload(x_np)
        pool = torch.as_tensor(pool_np.astype(np.int32), device=self.device).reshape(-1, 4)
        clock.mark('pool_s')
        h, ti, oi = TO.variants(x[pool.long()], cfg.noise)
        slot = ti * 24 + oi
        clock.mark('desc_s')
        qrow, mrow = self.lookup.query(h.float())
        keys = torch.sort((slot[qrow] << 32) | mrow).values
        clock.mark('lookup_s')
        qv, mv = self.vertices(keys, pool)
        R, shift, rms = TO.kabsch(x[qv], self.xm[mv], 'horn')
        keep = rms <= cfg.fit_radius
        clock.mark('fit_s')
        Rt = torch.cat([R.reshape(-1, 9), shift], 1)
        count = torch.full((len(keys),), -1, dtype=torch.int32, device=self.device)
        if len(keys):
            count[keep] = self.objects.counts(R[keep], shift[keep], x, qv[keep], mv[keep]).int()
        clock.mark('count_s')
        good = torch.ones(len(h), dtype=torch.uint8, device=self.device)
        self._finish(out, pool, None, good, keys, Rt, count, top)
        clock.mark('rank_s', sync=False)
        if votes:
            ok = count >= 0
            yaw = torch.atan2(Rt[:, 3], Rt[:, 0])
            inv, cnt = TO.vote_bins(Rt[ok, 9:], yaw[ok], 3.0, math.radians(10), 0.0)
            order = torch.argsort(cnt, descending=True, stable=True)[:5]
            out.votes = {'sizes': cnt, 'top_sizes': cnt[order]}
            clock.mark('vote_s', sync=True)
        out.times = clock.times()
        return out


class _Clock:
    """Stage times: host wall time after a synchronisation (``timed``) or GPU time between CUDA events."""

    def __init__(self, timed: bool):
        self.timed, self.names, self.host = timed, [], [time.perf_counter()]
        self.events = []
        if not timed:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.events.append(e)

    def mark(self, name: str, sync: bool | None = None):
        """``sync=False``: the stage ended with a transfer to the processor, the GPU is already idle."""
        self.names.append(name)
        if self.timed:
            if sync is not False:
                torch.cuda.synchronize()
        else:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.events.append(e)
            if sync:
                e.synchronize()
        self.host.append(time.perf_counter())

    def times(self) -> dict:
        if self.timed:
            t = {k: b - a for k, a, b in zip(self.names, self.host[:-1], self.host[1:])}
        else:
            self.events[-1].synchronize()
            t = {k: a.elapsed_time(b) / 1e3 for k, a, b in zip(self.names, self.events[:-1], self.events[1:])}
        t['batch_s'] = self.host[-1] - self.host[0]
        return t


class ExactLookup:
    """Wrapper of a float32 lookup built with radius ``radius + margin``: the pairs it returns are kept when
    their float64 distance is within ``radius`` (the test of ``cKDTree.query_ball_point``)."""
    dtype = torch.float64

    def __init__(self, inner, hashes: np.ndarray, radius: float, device: str = 'cuda'):
        self.inner, self.r2 = inner, float(radius) * float(radius)
        self.h64 = torch.as_tensor(np.asarray(hashes, dtype=np.float64), device=device)

    def query(self, q: torch.Tensor):
        q64 = q.to(torch.float64)
        qrow, mrow = self.inner.query(q64.float())
        keep = ((self.h64[mrow] - q64[qrow]) ** 2).sum(1) <= self.r2
        return qrow[keep], mrow[keep]


def make_lookup(spec: str, hashes: np.ndarray, radius: float, margin: float = 1e-3, device: str = 'cuda'):
    """``grid`` (built-in kernel, exact), or ``grid_sorted`` / ``grid_hash`` / ``kdtree`` of the lookup
    modules, with keyword arguments after a colon (``grid_hash:cell=1``), wrapped in ``ExactLookup``."""
    name, _, rest = spec.partition(':')
    kw = {k: float(v) if '.' in v else int(v) for k, v in (a.split('=') for a in rest.split(',') if a)}
    if name == 'grid':
        return K.HashGridK(hashes, radius, device)
    if name in ('grid_sorted', 'grid_hash'):
        from . import lookup_grid as L
        inner = (L.GridSorted if name == 'grid_sorted' else L.GridHash)(hashes, radius + margin, **kw)
    elif name == 'kdtree':
        from .lookup_kdtree import KDTree
        inner = KDTree(hashes, radius + margin, **kw)
    else:
        raise ValueError(f'unknown lookup {spec!r}')
    return ExactLookup(inner, hashes, radius, device)


def _bins(key: torch.Tensor, top: int) -> dict:
    ok = key >= 0
    idx = torch.nonzero(ok).squeeze(1)
    if not len(idx):
        return {'bin': torch.full_like(key, -1), 'sizes': key[:0], 'top_bins': [], 'top_sizes': [], 'top_members': []}
    uk, inv, cnt = torch.unique(key[idx], return_inverse=True, return_counts=True)
    b = torch.full_like(key, -1)
    b[idx] = inv
    order = torch.argsort(cnt, descending=True, stable=True)[:top]
    members = [idx[inv == j] for j in order]
    return {'bin': b, 'sizes': cnt, 'top_bins': order, 'top_sizes': cnt[order], 'top_members': members}


# ---- decision (exchangeable) ---------------------------------------------------------------------
def acceptance_gate(n_objects: int, cfg) -> int:
    """Minimum count of the acceptance test of ``ours`` (``min_extra`` or ``min_fraction`` of the trials)."""
    return max(cfg.min_extra, math.ceil(cfg.min_fraction * (n_objects - 4)))


def decide_top_count(batch: BatchResult, verifier, cfg, top: int = 8):
    """Decision of the batch benchmark: the unchanged acceptance test of ``ours`` (refit, score, polish) on the
    ``top`` candidates with the highest counts that reach the gate, in that order; the first accepted wins.
    Returns (prediction or None, number tried)."""
    from ..tuplehash.budget import ComputeBudget
    gate = acceptance_gate(batch.n_objects, cfg)
    tried = 0
    for i in range(min(top, len(batch.top_count))):
        if batch.top_count[i] < gate:
            break
        tried += 1
        pred = verifier.check(batch.top_R[i:i + 1], batch.top_t[i:i + 1], batch.top_qv[i:i + 1],
                              batch.top_mv[i:i + 1], ComputeBudget(None))
        if pred is not None:
            return pred, tried
    return None, tried


DECISIONS: dict[str, Callable] = {'top_count': decide_top_count}


# ---- processor code of every stage (reference) ---------------------------------------------------
_PERM_CODE = np.full(256, -1, dtype=np.int64)
_PERM_CODE[K.PERM @ np.array([64, 16, 4, 1])] = np.arange(24)


def processor_pool(x, desc, cfg, cap, take=None):
    from ..methods.ours import _map_rule_pool
    return _map_rule_pool(cap, take)(x, np.zeros((len(x), 1)), desc, cfg, 'geometry')


def processor_descriptors(x, pool, desc, noise):
    """``Descriptor.variants`` per tuple, as the sequential search calls it. -> (h (P, 6), slot (P,))."""
    hs, slots = [], []
    for t, quad in enumerate(pool):
        h, order = desc.variants(x[quad], noise)
        hs.append(h)
        slots.append(24 * t + _PERM_CODE[order @ np.array([64, 16, 4, 1])])
    if not hs:
        return np.zeros((0, 6)), np.zeros(0, np.int64)
    return np.concatenate(hs), np.concatenate(slots)


def processor_pairs(tree, h, slot, radius):
    """``cKDTree.query_ball_point`` of every probe. -> sorted keys (slot << 32 | map tuple row)."""
    if not len(h):
        return np.zeros(0, np.int64)
    hits = tree.query_ball_point(h, radius)
    n = np.array([len(v) for v in hits])
    rows = np.concatenate([np.asarray(v, np.int64) for v in hits]) if n.sum() else np.zeros(0, np.int64)
    return np.sort((np.repeat(slot, n) << 32) | rows)


def processor_vertices(keys, pool, tuples):
    slot, row = keys >> 32, keys & 0xffffffff
    qv = np.take_along_axis(pool[slot // 24], K.PERM[slot % 24].astype(np.int64), 1)
    return qv, tuples[row]


def processor_fit(x, xy, qv, mv, chunk=65536):
    """``fit_rigid`` (batched singular value decomposition) of every pair. -> R, t, rms."""
    from ..tuplehash.index import fit_rigid
    parts = [fit_rigid(x[qv[s:s + chunk]], xy[mv[s:s + chunk]]) for s in range(0, len(qv), chunk)]
    if not parts:
        return np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0)
    return tuple(np.concatenate(p) for p in zip(*parts))


def processor_counts(map_tree, n_map, q, R, t, qv, mv, radius, chunk=256):
    """Count rule of ``ExtraVerifier.check``: nearest map object of every query object within the radius,
    tuple objects excluded on both sides, every map object once."""
    out = np.zeros(len(R), dtype=np.int64)
    for s in range(0, len(R), chunk):
        rr, tt, qq, mm = R[s:s + chunk], t[s:s + chunk], qv[s:s + chunk], mv[s:s + chunk]
        transformed = np.einsum('nij,kj->nki', rr, q) + tt[:, None]
        distances, nearest = map_tree.query(transformed)
        allowed = distances <= radius
        allowed[np.arange(len(rr))[:, None], qq] = False
        allowed &= ~np.any(nearest[:, :, None] == mm[:, None, :], axis=2)
        targets = np.sort(np.where(allowed, nearest, n_map), axis=1)
        unique = targets != n_map
        unique[:, 1:] &= targets[:, 1:] != targets[:, :-1]
        out[s:s + chunk] = unique.sum(1)
    return out


def processor_vote_keys(t, R, cell=3.0, yaw_step=math.radians(10), shift=0.0):
    ny = int(round(2 * math.pi / yaw_step))
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    kx = np.floor(t[:, 0] / cell + shift).astype(np.int64)
    ky = np.floor(t[:, 1] / cell + shift).astype(np.int64)
    ka = np.floor(yaw / yaw_step + shift).astype(np.int64) % ny
    return ((kx + (1 << 22)) << 32) | ((ky + (1 << 22)) << 8) | ka
