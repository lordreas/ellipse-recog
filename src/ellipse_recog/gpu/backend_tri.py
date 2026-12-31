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


def set_fit_gravity(on: bool) -> None:
    """Option ``extra.fit = 'gravity'`` (ablation, docs/proof/ablations_final.md): the pooled and final fits of the
    group kernels turn about z only. A flag of the kernel module (``g_fit_gravity`` of triples.cu); 0 = the design."""
    import cupy as cp
    from . import kernels_tri as KT
    mod = KT._module(False)
    cp.ndarray((1,), cp.int32, memptr=mod.get_global('g_fit_gravity'))[...] = int(bool(on))
from . import kernels_tri as KT
from . import torch_ops as TO
from .backend import _Clock
from .tri_config import check_config  # noqa: F401  (re-exported; torch-free module, used by the CPU method)


def _expand(t) -> torch.Tensor:
    """Sorted pooled-pair keys (group << 56 | query object << 36 | map object), each as often as it was counted
    (the sorted member keys of the quads' path; for the comparison with the engine)."""
    used = t.keys != -1
    return torch.sort(torch.repeat_interleave(t.keys[used], t.count[used].long())).values


# statistics of the options of docs/scale_lookup.md (with engine.extra.scale_stats or any of the options)
SCALE_STATS = ('examined', 'examined_all', 'kept_tuples', 'examined_obj', 'examined_cor', 'examined_mix', 'tuples_obj',
               'tuples_cor', 'tuples_mix', 'cand_obj', 'cand_cor', 'cand_mix')

LOOKUP_DEFAULTS = dict(kind='grid', sub=False, fmt='f32', proj=None, step=None, idx=32, objorder=None, cache=None,
                       quota=None, qmode='even', order=None)
# Map entries that no query reads are not stored (2026-12-30, docs/boreas_log.md): with the read cap ``cell_cap`` = c
# a sub-cell of n > c entries is read at the entries floor(i n / c), i < c, the same for every query, so the sub-cell
# layout loaded from the engine cache keeps only these (``layout_cache.build_layout_quota``, mode 'even'); the lookup
# then reads every stored entry, the same entries in the same order. The full tuple cache stays on disk, so a map that
# grows or is joined is laid out again from it. Not with the options that read past the cap (cell_skip,
# bucket_budget, directions, attribute keys) or change it per query: those raise. False: the full layout (checks).
PRUNE_UNREAD = True


class TripleBackend:
    """Map structures on the GPU (map objects, map triples, lookup grid, object grid) and the query pipeline.

    ``lookup`` (all off by default, see ``LOOKUP_DEFAULTS``): ``kind = 'inplace'`` replaces the lookup by the one
    that tests in place (``lookup_inplace.InplaceGrid``, item S1: same candidates at the cap, working memory
    independent of the examined tuples); ``sub`` (cells of 1 x radius), ``fmt`` (storage of the map descriptors),
    ``proj`` (4-number descriptors) and ``step`` are its options. The map triples are then stored in the layout
    order of the lookup (no row array). The object grid of the count follows the engine's rule
    (``core.lookup.object_grid``: dense cells, occupied cells only for wide maps)."""

    def __init__(self, xm: np.ndarray, tuples: np.ndarray, hashes: np.ndarray, cfg, device: str = 'cuda',
                 lookup: dict | None = None, count_local: bool = False, count_center=None):
        self.cfg, self.opt = cfg, check_config(cfg)
        self.device = device
        set_fit_gravity(self.opt['fit'] == 'gravity')
        unknown = set(lookup or {}) - set(LOOKUP_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown lookup options {sorted(unknown)}')
        self.lk = {**LOOKUP_DEFAULTS, **(lookup or {})}
        self.pruned_cap = None                         # read cap of a layout without the unread entries (PRUNE_UNREAD)
        xm = np.asarray(xm, np.float64)
        K.check_key_limits(n_map=len(xm))
        self.xm = torch.as_tensor(xm, device=device).contiguous()
        self.T = len(tuples)
        self.cap = int(cfg.query_cap)
        self.inplace = self.lk['kind'] == 'inplace'
        if self.inplace and self.lk['cache'] is not None and self.lk['sub'] and self.lk['fmt'] in ('none', 'f32', 'f16', 'x16', 'x16c', 'x8', 'x8c') \
                and self.lk['proj'] is None and int(self.lk['idx']) == 32:
            # sub-cell order from its layout file (docs/scale_lookup.md section 11; option lookup 'inplace:sub=1')
            from .lookup_inplace import InplaceGrid
            quota, qmode = self.lk['quota'], self.lk['qmode']
            ccap = int(self.opt['cell_cap'] or 0)
            if PRUNE_UNREAD and quota is None and self.lk['order'] is None and ccap > 0 and \
                    not self.opt['cell_skip'] and self.opt['bucket_budget'] is None:
                quota, qmode = ccap, 'even'           # only the entries that the read cap reads
                self.pruned_cap = ccap
            self.grid = InplaceGrid.from_cache_sub(self.lk['cache'], cfg.hash_radius, xm=self.xm,
                                                   store=self.lk['fmt'] if self.lk['fmt'] != 'none' else False,
                                                   device=device, quota=quota, qmode=qmode, order=self.lk['order'])
            self.mtup = self.grid.mtup
            self.T = max(self.T, int(self.grid.M))    # a cache without its tuples (joint maps built from parts)
        elif self.inplace and self.lk['cache'] is not None and self.lk['fmt'] == 'none' and not self.lk['sub'] \
                and self.lk['proj'] is None and int(self.lk['idx']) == 32:
            # the layout file of the engine cache ``cache`` (gpu/layout_cache.py): the load is an upload
            from .lookup_inplace import InplaceGrid
            self.grid = InplaceGrid.from_cache(self.lk['cache'], cfg.hash_radius, xm=self.xm, device=device)
            self.mtup = self.grid.mtup
        elif self.inplace:
            from .lookup_inplace import InplaceGrid
            self.grid = InplaceGrid(hashes, cfg.hash_radius, tuples=tuples, xm=self.xm, sub=bool(self.lk['sub']),
                                    fmt=self.lk['fmt'], proj=self.lk['proj'], step=self.lk['step'], device=device)
            if int(self.lk['idx']) == 16:              # 8-byte map triples (compact pipeline only)
                if self.lk['objorder'] is None:
                    raise ValueError('idx=16 needs an order of the map objects (objorder)')
                self.grid.pack(self.lk['objorder'])
            elif int(self.lk['idx']) != 32:
                raise ValueError('idx must be 32 or 16')
            self.mtup = self.grid.mtup
        elif self.lk['kind'] == 'grid':
            self.mtup = torch.as_tensor(np.asarray(tuples, np.int32), device=device).contiguous()
            self.grid = KT.TripleGrid(hashes, cfg.hash_radius)
        else:
            raise ValueError(f"unknown lookup kind {self.lk['kind']!r}")
        # count grid: the reference, or the option count_local / the test count_center (docs/scale_limits.md)
        self.objects = K.count_grid(xm, cfg.count_radius, self.xm, count_local, count_center)
        self.radii = torch.as_tensor(np.asarray(cfg.pool_radii, np.float64), device=device)
        self.n_ang = int(round(2 * math.pi / math.radians(cfg.vote_angle_deg)))
        self.ang_step = 2 * math.pi / self.n_ang
        self.sh = int(self.cap * self.T).bit_length()
        assert self.sh + 21 <= 62
        self._pinned = torch.empty((0, 3), dtype=torch.float64).pin_memory()
        self.member_cap = 2048                  # members of all groups per query before the repeat (validation: < 1k)
        self.repeats = 0                        # queries repeated because the member buffers were too small
        # tag weight of the query cap (docs/spires_e2e.md; off by default): set per query by the method
        self.query_tag, self.tag_weight = None, 1.0
        # direction test of the candidates (option of 2026-11-23, off by default): one direction per object, radians
        # modulo dir_period (NaN = none); set_directions gives the map's, the method sets qdir per query
        self.mdir = self.qdir = None
        self.dir_tol, self.dir_period = 0.0, math.pi
        self.dir_chunk = 128                    # query triples per piece of the lookup with the direction test
        # attribute key of the lookup (option of 2026-11-24, off by default; gpu/attr_key.py, docs/sat_key.md):
        # set_attr_key / set_dir_key; the query attributes go to self.qattr (or self.qdir for the direction key)
        self.akey = self.qattr = None
        self.akey_dir = False
        # landmark attributes tested on the candidates (gpu/attr_filter.py, docs/tuple_selectivity.md; off by default):
        # ``attr`` = AttrFilter of the map (set_attr), ``query_attr`` = (types, codes) of the query, set per query
        self.attr, self.query_attr, self._mtup32 = None, None, None
        # landmark type per query landmark (0 objects, > 0 top-view corners) for the type options of docs/scale_lookup.md
        # (probe_keep); set per query by the method, None = all objects
        self.lm_tag = None

    def set_directions(self, mdir: np.ndarray, tol_deg: float, period_deg: float = 180.0) -> None:
        """Switch on the direction test of the candidates (``run_compact`` only): after the lookup, before the
        cap and the fit, a candidate is kept only if its three (query, map) direction pairs agree within ``tol_deg``
        under the heading of its triple fit. The query directions go to ``self.qdir`` before each query."""
        self.mdir = torch.as_tensor(np.asarray(mdir, np.float32), device=self.device).contiguous()
        self.dir_tol, self.dir_period = math.radians(float(tol_deg)), math.radians(float(period_deg))

    def set_attr_key(self, key, map_attrs) -> None:
        """Option (off by default): the attribute key of the lookup (``attr_key.AttrKey``; in-place lookup, plain map
        triples; with sub-cells the keyed sub-cells, which sort the map triples inside each sub-cell). ``map_attrs``
        (M objects, J) attributes of the map objects (NaN = none); the query's go to ``self.qattr`` (N, J) before each
        query."""
        from .attr_key import KeyLookup
        if not self.inplace or self.mtup is None:
            raise ValueError('the attribute key needs the in-place lookup with plain map triples')
        a = torch.as_tensor(np.asarray(map_attrs, np.float32), device=self.device).reshape(len(self.xm), -1)
        self.akey = KeyLookup(self.grid, key, key.map_codes(self.xm, self.mtup, a))
        self.mtup = self.grid.mtup                      # with sub-cells the key sorts the map triples of each sub-cell
        self.akey_dir = False

    def set_dir_key(self, mode: str, tol_deg: float = 0.0) -> None:
        """Option (off by default): the directions of ``set_directions`` in the lookup key, numbers relative to the
        side AB (``mode`` 'bound': the test's tolerance plus the bound of the AB angle against the fitted heading, the
        same candidates as the test after the lookup; 'fixed': tolerance ``tol_deg``) or the differences to member A
        ('diff': twice the test's tolerance, also lossless). The exact direction test still runs after the lookup."""
        from .attr_key import AttrKey, AttrSpec
        if self.mdir is None or self.dir_tol <= 0:
            raise ValueError('the direction key needs set_directions first')
        P = self.dir_period
        if mode == 'bound':
            spec = AttrSpec('ab', P, self.dir_tol, bound=True)
        elif mode == 'fixed':
            spec = AttrSpec('ab', P, math.radians(float(tol_deg)))
        elif mode == 'diff':
            spec = AttrSpec('diff', P, 2 * self.dir_tol + 1e-6, members=(1, 2))
        else:
            raise ValueError(f'unknown direction key {mode!r}')
        self.set_attr_key(AttrKey([spec], float(self.cfg.hash_radius)), self.mdir.cpu().numpy()[:, None])
        self.akey_dir = True

    def lookup(self, h, good, pool, x, cap, nper: int = 6, a0: int = 0):
        """The lookup of probes ``h``, ``good`` (rows ``a0`` onward of the query's probes): with the attribute key
        when it is set (option), else ``InplaceGrid.candidates``. Returns (candidate keys, number of all pairs)."""
        if self.akey is None:
            return self.grid.candidates(h, good, cap, nper=nper)
        qa = self.qdir.reshape(-1, 1) if self.akey_dir else self.qattr
        if qa is None:
            raise ValueError('the attribute key needs the query attributes (qattr, or qdir for the direction key)')
        if a0 % 6:
            raise ValueError('probe pieces start at a triple')
        p0 = a0 // 6
        r = self.akey.key.probe_ranges(x, pool[p0:p0 + (len(good) + 5) // 6], qa)[:len(good)]
        return self.akey.candidates(h, good, r, cap, nper=nper)

    def set_attr(self, mtag, mcode, opts: dict) -> None:
        """Map attributes of the option ``attr_filter`` (compact pipeline with the in-place lookup only)."""
        from .attr_filter import AttrFilter
        if not self.inplace or self.mtup is None:
            raise ValueError('attr_filter needs the in-place lookup with 32-bit map triples')
        self.attr = AttrFilter(mtag, mcode, opts, device=self.device)
        self._mtup32 = self.mtup if self.mtup.dtype == torch.int32 else self.mtup.to(torch.int32)

    def upload(self, x_np: np.ndarray) -> torch.Tensor:
        n = len(x_np)
        if len(self._pinned) < n:
            self._pinned = torch.empty((max(n, 2 * len(self._pinned)), 3), dtype=torch.float64).pin_memory()
        buf = self._pinned[:n]
        buf.numpy()[:] = x_np
        return buf.to(self.device, non_blocking=True)

    # ---- stages (exposed for the stage-by-stage comparison) --------------------------------------
    def pool(self, x):
        qsel = self.opt.get('query_select')
        if qsel:                    # option (off by default; docs/selector.md): the query triples chosen by a score
            from .select_tri import select
            return select(self, x, qsel)
        qt = int(self.cfg.extra.get('query_take', 0) or 0)
        if (qt and qt != int(self.cfg.take)) or int(self.cfg.take) > 8:      # the kernel holds at most 8 neighbours
            return self._host_pool(x, qt or int(self.cfg.take))
        return KT.pool(x, self.cfg, self.cap, int(self.cfg.take), self.query_tag, self.tag_weight)

    def _host_pool(self, x, take: int):
        """Option (off by default; agent key, 2026-11-24): ``extra['query_take']``, the query triples with another
        number of neighbours than the map's ``take`` (the kernel holds at most 8): ``core.tuples.query_pool`` (the
        reference rule of ``kernels_tri.pool``, largest span first, at most ``query_cap``) on the host."""
        import dataclasses
        from ..core.tuples import query_pool
        P = np.asarray(query_pool(x.cpu().numpy(), dataclasses.replace(self.cfg, take=int(take))), np.int64)
        P = P[:self.cap]
        out = torch.zeros((self.cap, 3), dtype=torch.int32, device=x.device)
        if len(P):
            out[:len(P)] = torch.as_tensor(P.astype(np.int32), device=x.device)
        return out, torch.tensor([len(P)], dtype=torch.int32, device=x.device)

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
        cap = opt['max_candidates']
        cap = None if cap is None else int(cap)
        if self.inplace:
            if self.pruned_cap:
                raise ValueError('run reads every entry of a sub-cell; a map stored without the unread entries '
                                 '(PRUNE_UNREAD) needs run_compact with its read cap')
            cand, n_all = self.grid.candidates(h, good, cap)                # waits for the number of pairs
            keys = cand
        else:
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
        if self.inplace:
            from .kernels_scale import tri_fit_c
            if self.mtup is None:
                raise ValueError('8-byte map triples need the compact pipeline (gpu.compact)')
            tq, ok = tri_fit_c(cand, pool, x, self.grid.tup, self.xm, cfg.fit_radius)
        else:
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

    # ---- item S2: compact candidates and a sparse vote table ------------------------------------------------------
    def _pool_views(self, x, views):
        """Rolling-window vote (docs/spires_tls_bench.md section 15; off by default): the query is the union of the
        landmarks of several views, moved into the frame of one view by the caller. The triples are formed inside each
        view (``views``: (start, end) rows of ``x``), each view with its own cap; the pools are joined, so all later
        stages (lookup, fits, one vote table, groups, count with all landmarks) see one query."""
        rows, total = [], 0
        one = getattr(self, 'views_one_wait', False)        # option (docs/runtime_cuda.md 10): one wait for all counts
        if one:
            pools = [self.pool(x[s:e]) for s, e in views]
            nvs = torch.cat([nv.reshape(-1)[:1] for _, nv in pools]).cpu().numpy()
            for (s, e), (p, _), nv in zip(views, pools, nvs):
                k = min(int(nv), self.cap)
                rows.append(p[:k] + s)
                total += k
        for s, e in (() if one else views):
            p, nv = self.pool(x[s:e])
            k = min(int(nv.item()), self.cap)              # the count is taken before the cap
            rows.append(p[:k] + s)
            total += k
        cap = max(self.cap * len(views), 1)
        out = torch.zeros((cap, 3), dtype=torch.int32, device=x.device)
        if total:
            out[:total] = torch.cat(rows)
        return out, torch.tensor([total], dtype=torch.int32, device=x.device), cap

    def run_compact(self, x_np: np.ndarray, timed: bool = False, member_cap: int | None = None,
                    keep: bool = False, views=None) -> dict:
        """``run`` with 8 bytes per candidate (needs the in-place lookup): (slot << 32 | layout row) and a twin
        mask from the lookup; per grid, the bin keys of all candidates (fit recomputed), sorted, run lengths =
        distinct-pair votes over the unique bins (the reference's vote tensor, so ``torch.topk`` sees the same
        tensor); the chosen bins by key; members, pooled pairs and regroup recomputed from the candidate keys.
        Same answers as ``run`` at the same cap; ``max_candidates = None`` lifts the cap.

        Glue in libraries: tensor allocation, ``torch.sort`` (bin keys), ``torch.cumsum`` (run starts),
        ``torch.topk`` (the reference's operation and tie order), ``torch.cat`` and one copy to the host.
        ``keep``: also return the GPU tensors x, pool, cand (twin masks cleared) and the chosen bin keys (analysis)."""
        from . import kernels_scale as KS
        if not self.inplace:
            raise ValueError('the compact pipeline needs the in-place lookup')
        cfg, opt = self.cfg, self.opt
        G = int(cfg.groups)
        clock = _Clock(timed)
        N = len(x_np)
        res = dict(n=N, tuples=0, probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int))
        if N < max(int(opt['min_landmarks']), 4):
            res['timing'] = clock.times()
            return res
        x = self.upload(np.asarray(x_np, np.float64))
        if views is None:
            pool, ntup = self.pool(x)
            qcap = self.cap
        else:
            pool, ntup, qcap = self._pool_views(x, views)
        clock.mark('pool_s')
        h, good = self.descriptors(x, pool, ntup)
        clock.mark('desc_s')
        good, sstat, cskip = self._scale_select(x, h, good, pool, ntup)
        if sstat is not None:
            clock.mark('select_s')
        cap = opt['max_candidates']
        cap = None if cap is None or int(cap) <= 0 else int(cap)          # 0 or None: no cap
        ccap = int(opt['cell_cap'] or 0)
        directions = self.dir_tol > 0 and self.mdir is not None and self.qdir is not None
        keyed = self.akey is not None and (self.qdir if self.akey_dir else self.qattr) is not None
        if self.pruned_cap and (ccap != self.pruned_cap or cskip or directions or keyed):
            raise ValueError(f'the map holds only the {self.pruned_cap} entries per sub-cell that the read cap reads '
                             f'(PRUNE_UNREAD); this query reads others (cell_cap {ccap}, cell_skip {cskip}, directions '
                             f'{directions}, attribute keys {keyed}): load the map with PRUNE_UNREAD = False')
        if directions or keyed:                # options of the satellite work, as on its branch
            if not directions:
                if self.akey is None or (self.qdir if self.akey_dir else self.qattr) is None:    # (warm-up: no query
                    cand, n_all = self.grid.candidates(h, good, cap, nper=6)                      # attributes, no key)
                else:                                          # option: the attribute key (agent key, 2026-11-24)
                    cand, n_all = self.lookup(h, good, pool, x, cap)
            else:                                              # option: direction test before the cap (and the fit)
                # the probes in pieces of dir_chunk query triples (6 orderings each, so the twins stay together): all
                # candidates of a piece, the test, then the next piece; the slots get the offset of the piece. The kept
                # list is the one of a single pass, in the same order, with the working memory of one piece.
                step = 6 * self.dir_chunk
                parts, n_all = [], 0
                for a0 in range(0, len(good), step):
                    if self.akey is None:
                        c, nn = self.grid.candidates(h[a0:a0 + step], good[a0:a0 + step], None, nper=6)
                    else:                                      # option: the attribute key (agent key, 2026-11-24)
                        c, nn = self.lookup(h[a0:a0 + step], good[a0:a0 + step], pool, x, None, a0=a0)
                    n_all += nn
                    if len(c):
                        if a0:
                            c = c + (a0 << 32)
                        parts.append(KS.dir_filter(c, pool, x, self.grid.tup, self.xm, self.qdir, self.mdir,
                                                   self.dir_period, self.dir_tol))
                    del c
                cand = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=x.device)
                del parts
                res['candidates_dir'] = len(cand)
                if cap is not None and len(cand) > cap:
                    cand = cand[:cap]
        else:
            # options of the lookup, passed only when set: the grid wrappers of the hash levels and of the aerial
            # engine keep the plain call (h, good, cap, nper)
            lkw = {k: v for k, v in (('ccap', ccap), ('radius', opt['test_radius']), ('cskip', cskip)) if v}
            if self.attr is not None and self.query_attr is not None:
                # option attr_filter: all pairs of the lookup, the attribute test, then the cap on the kept ones
                cand, n_all = self.grid.candidates(h, good, None, nper=6, **lkw)
                clock.mark('lookup_s')
                qtag, qcode = self.query_attr
                cand = self.attr.keep(cand, pool, self._mtup32, x, self.xm, qtag, qcode)
                res['candidates_kept'] = len(cand)
                if cap is not None and len(cand) > cap:
                    cand = cand[:cap]
                clock.mark('attr_s')
            else:
                cand, n_all = self.grid.candidates(h, good, cap, nper=6, **lkw)
        n = len(cand)
        if self.attr is None or self.query_attr is None:
            clock.mark('lookup_s')
        scal = KS.scal(ntup, qcap, good)
        res['candidates'] = n_all
        if not n:
            s = scal.cpu().numpy()
            res.update(tuples=int(s[0]), probes=int(s[1]), timing=clock.times())
            if sstat is not None:
                res.update({k: int(v) for k, v in zip(SCALE_STATS, sstat.cpu().numpy())})
            return res
        ok = torch.empty(n, dtype=torch.int32, device=x.device)
        nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
        inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / self.ang_step
        raw = None
        if getattr(self, 'fit_once', False):            # option (docs/runtime_cuda.md 10): one fit for both grids
            raw = torch.empty(2 * n, dtype=torch.int64, device=x.device)   # its keys, read again by members (E4)
            grids = KS.grid_votes2(cand, ok, nfits, pool, x, self.grid.tup, self.xm, float(cfg.fit_radius), inv_cell,
                                   inv_ang, self.n_ang, raw)
        else:
            grids = [KS.grid_votes(cand, ok, nfits, g, g == 1, pool, x, self.grid.tup, self.xm, float(cfg.fit_radius),
                                   inv_cell, inv_ang, self.n_ang) for g in (0, 1)]   # waits twice for the number of bins
        clock.mark('fit_vote_s')
        (ub0, v0), (ub1, v1) = grids
        if not len(ub0):                                   # no candidate passed the residual gate
            s = scal.cpu().numpy()
            res.update(tuples=int(s[0]), probes=int(s[1]), fits=0, timing=clock.times())
            return res
        top0 = torch.topk(v0, min(4 * G, len(v0)))
        top1 = torch.topk(v1, 0 if opt['one_grid'] else min(4 * G, len(v1)))   # option one_grid (ablation): grid 0
        gkey, gvotes, ng = KS.choose(top0, top1, ub0, ub1, G, float(cfg.vote_cell), self.ang_step)
        res['bins'] = len(ub0) + len(ub1)
        if keep:
            res['_t'] = dict(x=x, pool=pool, cand=cand, ok=ok, gkey=gkey, ng=ng)
        del grids, ub0, ub1, v0, v1, top0, top1
        clock.mark('vote_s')
        mcap = min(n, member_cap or self.member_cap)
        pairs, cnt1 = KS.members(cand, ok, pool, x, self.grid.tup, self.xm, inv_cell, inv_ang, self.n_ang, gkey, ng,
                                 mcap, raw)
        del raw
        bestq, bestm = KT.best(pairs, G, N, len(self.xm))
        clock.mark('pool_pairs_s')
        cnt2 = torch.zeros(1, dtype=torch.int32, device=x.device)
        if opt['regroup']:
            gpose = KT.group_pool(pairs, bestq, bestm, ng, G, x, self.xm, self.radii)
            clock.mark('pooled_fit_s')
            fb = None
            if getattr(self, 'regroup_f32', False):   # option (docs/runtime_cuda.md 10): float32 test first, same members
                if getattr(self, '_xm_absmax', None) is None:
                    self._xm_absmax = float(self.xm.abs().max())
                fb = (float(np.abs(x_np).max()) if N else 0.0, self._xm_absmax)
            pairs, gvotes, cnt2 = KS.regroup(cand, ok, pool, x, self.grid.tup, self.xm, gpose, ng,
                                             float(opt['regroup']), self.T, G, mcap, f32_bound=fb)
            bestq, bestm = KT.best(pairs, G, N, len(self.xm))
            clock.mark('regroup_s')
        gout, matches = KT.group_solve(pairs, bestq, bestm, ng, G, x, self.xm, self.objects, self.radii,
                                       float(cfg.final_radius or 0.0))
        clock.mark('group_s')
        if sstat is not None:
            sstat = torch.cat([sstat, self._cand_types(cand)])
        nst = 0 if sstat is None else len(sstat)
        tr = torch.cat([cnt1.double(), cnt2.double(), scal.double(), nfits.double(), ng.double(), gvotes.double(),
                        gout.reshape(-1), matches.double().reshape(-1)]
                       + ([] if sstat is None else [sstat.double()])).cpu().numpy()
        clock.mark('transfer_s', sync=False)
        if nst:
            res.update({k: int(v) for k, v in zip(SCALE_STATS, tr[-nst:])})
            tr = tr[:-nst]
        members = max(int(tr[0]), 3 * int(tr[1]))
        if members > 3 * mcap:                             # member tables too small: once more with room for all
            self.repeats += 1                              # (the counters count beyond the room: exact size)
            out = self.run_compact(x_np, timed, member_cap=members // 3 + 1, keep=keep, views=views)
            out['repeated'] = 1
            return out
        res.update(tuples=int(tr[2]), probes=int(tr[3]), fits=int(tr[4]), members=members // 3)
        tr = tr[5:]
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
        if not opt['final_refit']:                         # option (ablation): the pose of the pooled fit is the answer
            res['R'], res['t'] = res['R_pool'].copy(), res['t_pool'].copy()
        return res

    # ---- options of docs/scale_lookup.md (all off by default; the path without them is unchanged) ----------------
    def _scale_select(self, x, h, good, pool, ntup):
        """Query triples kept for the lookup (compact pipeline). ``probe_keep`` = [objects, corners, mixed]: the share
        of the query triples of each landmark type kept (a fixed low-discrepancy draw per triple slot; lever b).
        ``probe_budget`` (map tuples read by the lookup per query): the triples in the order ``probe_order`` ('rare':
        smallest number of map tuples in their lookup cells first; 'span': the pool order, largest span first;
        'random': the fixed draw) until the budget is spent (lever a; triples that read nothing are always kept).
        ``cell_skip`` (lever c, stop-list form): cells with more map tuples are not read; ``bucket_budget``: the
        (probe, cell) buckets in the order of their map tuples, smallest first, until the budget (a skip threshold per
        query; with ``cell_skip`` the smaller one). ``scale_stats``: the counts only. Returns (good, stats or None, skip
        threshold); stats on the GPU = [map tuples read by the kept triples, by all triples, kept triples, read per type
        (objects, corners, mixed), kept triples per type]."""
        opt = self.opt
        budget, keep_frac = opt['probe_budget'], opt['probe_keep']
        cskip = int(opt['cell_skip'] or 0)
        bbudget = opt['bucket_budget']
        dtag = opt.get('drop_tag')
        if budget is None and keep_frac is None and bbudget is None and not opt['scale_stats'] and dtag is None:
            return good, None, cskip
        T = len(pool)
        dev = good.device
        live = torch.arange(T, device=dev) < ntup[0].long()
        u = torch.remainder((torch.arange(T, device=dev, dtype=torch.float64) + 1) * 0.6180339887498949, 1.0)
        keep = live.clone()
        tag = self.lm_tag
        if tag is None:
            nc = torch.zeros(T, dtype=torch.int64, device=dev)
        else:
            nc = (tag[pool.long().clamp(0, len(tag) - 1)] > 0).sum(1)
        typ = torch.where(nc == 0, 0, torch.where(nc == 3, 1, 2))          # objects, corners, mixed
        self._typ = typ
        if keep_frac is not None:
            frac = torch.as_tensor([float(v) for v in keep_frac], dtype=torch.float64, device=dev)[typ]
            keep &= u < frac
        if dtag is not None and tag is not None:     # docs/wall_landmarks.md: no triple made of tag ``dtag`` only
            keep &= ~(tag[pool.long().clamp(0, len(tag) - 1)] == int(dtag)).all(1)
        good = good * keep.repeat_interleave(6).to(good.dtype)
        ccap = int(opt['cell_cap'] or 0)
        if bbudget is not None:
            # buckets (probe, cell) in the order of their map tuples, smallest first, until the budget: the largest
            # occupancy read = the skip threshold of this query (one wait for the host)
            occ = self.grid.occupancy(h, good, ccap, opt['test_radius'], cskip).reshape(-1)
            o = torch.sort(occ[occ > 0]).values.long()
            if len(o):
                cum = torch.cumsum(o, 0)
                k = int(torch.searchsorted(cum, torch.tensor([int(bbudget)], device=dev), right=True).item())
                thr = int(o[k - 1].item()) if k > 0 else 1
                if k < len(o):
                    cskip = thr if cskip <= 0 else min(cskip, thr)
        occ = self.grid.occupancy(h, good, ccap, opt['test_radius'], cskip)
        e_t = occ.sum(1, dtype=torch.int64).view(T, 6).sum(1)
        e_all = e_t.sum()
        if budget is not None:
            order = opt['probe_order'] or 'rare'
            if order == 'rare':
                key = torch.where(keep, e_t, torch.iinfo(torch.int64).max)
            elif order == 'span':
                key = torch.where(keep, torch.arange(T, device=dev), T)
            elif order == 'random':
                key = torch.where(keep, u, 2.0)
            else:
                raise ValueError(f'unknown probe_order {order!r}')
            idx = torch.sort(key, stable=True).indices
            cum = torch.cumsum(e_t[idx] * keep[idx], 0)
            chosen = torch.zeros(T, dtype=torch.bool, device=dev)
            chosen[idx] = (cum <= int(budget)) & keep[idx]
            keep = chosen
            good = good * keep.repeat_interleave(6).to(good.dtype)
        e_kept = (e_t * keep).sum()
        e_typ = torch.zeros(3, dtype=torch.int64, device=dev).index_add_(0, typ, e_t * keep)
        n_typ = torch.zeros(3, dtype=torch.int64, device=dev).index_add_(0, typ, keep.long())
        return good, torch.cat([torch.stack([e_kept, e_all, keep.sum()]), e_typ, n_typ]), cskip

    def _cand_types(self, cand):
        """Candidates per query triple type (objects, corners, mixed) (3,) int64 (statistics of docs/scale_lookup.md)."""
        t = ((cand >> 32) & 0xffff) // 6
        return torch.bincount(self._typ[t], minlength=3)[:3]

    def warmup(self, compact: bool = False) -> None:
        """One query on map objects around the first one (kernel compilation, allocator)."""
        from ..methods.ours_gpu import warmup_objects
        # at most the objects that group_solve3 holds (the warm-up of a dense forest map exceeded it; Boreas maps hold
        # at most 2,043 objects within 50 m of the first one, so their warm-up does not change)
        local = warmup_objects(self.xm.cpu().numpy(), min(KT.GROUP_SOLVE3_MAX, 2300))
        if compact or self.mtup is None:
            # the compact warm-up at most 4 M candidates (agent key, 2026-11-24: on a dense 100 km2 map it otherwise
            # sorts about 1 GB of keys; the result is not used)
            mc = self.opt['max_candidates']
            self.opt['max_candidates'] = 4_000_000 if mc is None or int(mc) <= 0 else min(int(mc), 4_000_000)
            try:
                self.run_compact(local)
            finally:
                self.opt['max_candidates'] = mc
        else:
            self.run(local)
