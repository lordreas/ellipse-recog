"""The shared matching engine: ``Engine(map, cfg).localize(query) -> Result``.

One pipeline for every demo (the vote-first decision of ``methods/ours_vote.py``, independent of Boreas,
in 3D and 2D); only the values of :class:`~ellipse_recog.core.types.EngineConfig` differ.

1. Map tuples (once, :func:`core.tuples.map_tuples`): every landmark with every 3 of its ``take`` nearest
   inside one view; descriptor ``frame`` (3D) or ``astrometry`` quad (2D) of ``tuplehash``.
2. Query tuples by the same rule, largest span first, at most ``query_cap``; all valid orderings and their
   descriptors on the GPU.
3. Lookup of all map tuples within ``hash_radius`` of every probe (``gpu/torch_ops.HashGrid``); a radius per
   probe for the normalised descriptor (``hash_radius / |AB|``) or the covariance gate
   (``uncertainty.lookup_reach``) in :class:`core.lookup.ReachGrid`; optional gate and weight per candidate
   (``uncertainty.gate_and_weight``).
4. A pose from the 4 pairs of every candidate (rigid; similarity when a scale option is on); candidates
   with a residual above ``fit_radius`` are dropped.
5. Votes and groups (:mod:`core.votes`): ``vote_dof`` planar / gravity / full, optional scale dimension.
6. Per group: pooled pairs (one-to-one by mutual best support), one least-squares fit on all of them and
   fixed refit passes (``pool_radii``); one count of query landmarks that land on distinct map landmarks
   within ``count_radius``; output pose refitted on the counted matches, then once on those within
   ``final_radius``.
7. Decision: ``'line'`` accepts the group with the highest count (ties: votes) if
   ``count >= accept_count + accept_slope * N``; ``'likelihood'`` calls ``decision.decide``; ``'nfa'`` is the
   decision without a line (``decision.decide_nfa``: the count is at least ``nfa_ratio`` (3) times the best
   count more than ``nfa_dist`` (5 m) away, and the a-contrario bound is below ``nfa_eps`` (0.01); the chance
   of a match at a wrong pose comes from a table measured on the map, ``decision.chance_table``; the number
   of tested poses is the number of candidates, with ``nfa_tests = 'views'`` at least the number of map views).

The stage operations are those of ``gpu/torch_ops.py`` and ``gpu/vote_ops.py``; 2D poses and similarity
poses go through them as 3D maps (:func:`core.fits.lift`). With the default ``EngineConfig`` the answers
equal those of ``ours_vote`` (Boreas validation, ``scripts/core/engine_compare.py``).

Options in ``cfg.extra`` (defaults in ``EXTRA``): ``max_candidates`` (cap, candidates ordered by query
tuple, largest span first), ``lookup_chunk``, ``fit_chunk`` (GPU memory), ``min_landmarks`` (fewer query
landmarks: no answer), ``min_votes``, ``keep_votes`` (copy every candidate's vote into ``Result.votes``),
``seed_members``, ``full_cells`` (``'full'``), ``scale_step`` (``vote_scale``), ``quad_unit`` (2D metric quad: the 4 quad
coordinates times this length in the lookup), ``lookup_cell`` (cell of the per-probe-radius grid),
``timed`` (synchronise the GPU at every stage for exact stage times), ``map_tuple_cov`` (covariance of
the map tuples for the covariance gate), ``oom_attempts``, ``regroup`` (radius: after the pooled fit,
every candidate whose 4 pairs fit a group pose within this radius joins that group, then the pooled fit
is repeated; :func:`core.votes.regroup`), ``vote_max_error`` (only candidates whose predicted origin
error, :func:`core.votes.origin_error` with ``sigma``, is at most this value vote; with ``regroup`` the
others can still join a group), ``soft`` ('full' only: each candidate also votes along its worst-determined
direction, this many standard deviations; :func:`core.votes.soft_samples`).

Known vertical, scale prior, kinds, ratio (requests of the demos; all off by default):
``max_tilt_deg`` (3D: drop candidates whose rotation tilts the z axis by more than this angle),
``fit = 'gravity'`` (3D: candidate and pooled fits with heading only about z and 3D translation),
``scale_gate`` (with a scale option: drop candidates and groups with ``|log s| > scale_gate *
query.scale_sigma``; needs ``scale_sigma > 0``), ``kind_match`` (``LandmarkSet.kind``: a candidate's 4 pairs
must agree in kind and the count matches only within a kind; kind -1 matches any), ``min_ratio`` (accept
only if the count is at least this times ``stats['count_other']``, the best count of a group more than
``ratio_dist`` m or ``ratio_angle`` deg from the top group; ``count_other`` is always reported),
``feat_min_cos`` (``LandmarkSet.feat`` of map and query: a candidate's pairs must all have an appearance cosine
of at least this value, and the count keeps only matches above it; the nearest map landmark is taken first,
then tested).

``tuple = 'triple_2d'`` (2D, option of 2026-11-20, off by default; :func:`core.triples.canonical_2d`): tuples of 3
landmarks in the plane (each with every 2 of its ``take`` nearest); ``scale = 'none'``: 3 numbers (|AB| and C in the
frame of AB), rigid candidate fits; ``scale = 'normalised'``: the 2 numbers of the triangle's shape, similarity
candidate fits, the scale from the fits and the votes (``vote_scale``). Same lookup, votes, groups, count and decision.

``tuple = 'triple_gravity'`` (3D, both sets levelled, z up; :mod:`core.triples`): tuples of 3 landmarks
(each with every 2 of its ``take`` nearest), 5-number descriptor invariant to heading and 3D translation,
4-DoF candidate fits; the pooled and final fits follow ``fit`` ('full': 6 DoF, 'gravity': 4 DoF). Not for
triples: the scale options and the covariance hooks (no descriptor covariance yet).
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np

from .types import EngineConfig, LandmarkSet, Result
from .tuples import (coordinate_scale, descriptor, map_tuples, normalise, query_descriptors, query_pool, similarity,
                     triple, width)

EXTRA = dict(max_candidates=400_000, lookup_chunk=512, fit_chunk=262_144, min_landmarks=8, min_votes=1,
             keep_votes=True, seed_members=64, full_cells=8, scale_step=0.05, quad_unit=None, lookup_cell=None, timed=False,
             map_tuple_cov=True, oom_attempts=6, regroup=None, vote_max_error=None, soft=None,
             max_tilt_deg=None, fit='full', scale_gate=None, kind_match=False, min_ratio=None, ratio_dist=5.0,
             ratio_angle=15.0, tuple='quad', feat_min_cos=None, nfa_eps=None, nfa_ratio=None, nfa_dist=None,
             nfa_tests='views', nfa_local=False,
             # options of docs/scale_lookup.md (triple kernels, compact pipeline; all off by default)
             probe_budget=None, probe_order=None, probe_keep=None, cell_cap=None, test_radius=None, scale_stats=False,
             cell_skip=None, bucket_budget=None,
             # option of docs/wall_landmarks.md (variant W+; off by default): query triples whose three landmarks all
             # carry this tag (Landmarks.tag) are not looked up
             drop_tag=None,
             # option of docs/selector.md (triple kernels; off by default): the query triples chosen by a score,
             # dict(rule='span' | 'rare' | 'model', model=<npz file>)
             query_select=None,
             # options of docs/proof/ablations_final.md (triple kernels, compact pipeline; ablations only, off by
             # default): one vote grid (grid 0) in place of two; the answer pose = the pooled fit (no final refit)
             one_grid=False, final_refit=True)
PROB_EXTRA = ('map_var_max', 'map_var_l2', 'reach_max', 'prior_in_map', 'tuple_density', 'density_radius', 'log_odds_slope',
              'p_found')                                     # read by core/uncertainty.py and core/decision.py
MAP_FIELDS = ('dim', 'take', 'neighborhood_radius', 'min_span', 'max_span')   # the map tuples depend on these
VOTE_DOF = ('planar', 'full', 'gravity')


def limit_gpu_memory(gb: float) -> None:
    """Keep the caching allocator of this process below ``gb`` (shared GPU)."""
    import torch
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb / total))


def config_from_dict(d: dict | None) -> EngineConfig:
    """``EngineConfig`` from a plain dictionary (TOML, JSON); unknown keys are an error."""
    d = dict(d or {})
    names = {f.name for f in dataclasses.fields(EngineConfig)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f'unknown engine parameters {sorted(unknown)}')
    if 'pool_radii' in d:
        d['pool_radii'] = tuple(float(v) for v in d['pool_radii'])
    return EngineConfig(**d)


def config_to_dict(cfg: EngineConfig) -> dict:
    d = dataclasses.asdict(cfg)
    d['pool_radii'] = list(d['pool_radii'])
    return d


def map_key(cfg: EngineConfig) -> dict:
    """The part of the configuration the map tuples depend on."""
    key = {**{k: getattr(cfg, k) for k in MAP_FIELDS}, 'normalised': cfg.scale == 'normalised'}
    if cfg.extra.get('tuple', 'quad') != 'quad':         # only then, so that the keys of quad maps stay the same
        key['tuple'] = cfg.extra['tuple']
    return key


def _check(cfg: EngineConfig, map_: LandmarkSet) -> None:
    if cfg.dim != map_.dim:
        raise ValueError(f'cfg.dim = {cfg.dim} but the map has {map_.dim}D landmarks')
    if cfg.vote_dof not in VOTE_DOF:
        raise ValueError(f'vote_dof must be one of {VOTE_DOF}')
    if cfg.scale not in ('none', 'normalised', 'term'):
        raise ValueError("scale must be 'none', 'normalised' or 'term'")
    if cfg.gate not in ('radius', 'covariance') or cfg.decision not in ('line', 'likelihood', 'nfa'):
        raise ValueError('unknown gate or decision')
    if cfg.vote_weight not in ('count', 'agreement', 'likelihood'):
        raise ValueError('unknown vote_weight')
    if cfg.extra.get('tuple', 'quad') not in ('quad', 'triple_gravity', 'triple_std', 'triple_2d'):
        raise ValueError("extra['tuple'] must be 'quad', 'triple_gravity', 'triple_std' or 'triple_2d'")
    if cfg.extra.get('tuple', 'quad') == 'triple_2d':
        if cfg.dim != 2 or cfg.scale not in ('none', 'normalised'):
            raise ValueError("2D triples: dim = 2 and scale = 'none' (metric) or 'normalised' (shape) only")
        if cfg.gate != 'radius' or cfg.vote_weight != 'count':
            raise NotImplementedError('2D triples: no descriptor covariance (gate radius, vote_weight count)')
    if cfg.extra.get('tuple', 'quad') in ('triple_gravity', 'triple_std'):
        if cfg.dim != 3 or cfg.scale != 'none':
            raise ValueError('triples with the known vertical: dim = 3 and scale = none only')
        if cfg.gate != 'radius' or cfg.vote_weight != 'count':
            raise NotImplementedError('triples: no descriptor covariance yet (gate radius, vote_weight count)')
    unknown = set(cfg.extra) - set(EXTRA) - set(PROB_EXTRA)
    if unknown:
        import warnings
        warnings.warn(f'engine: extra options not used by the engine: {sorted(unknown)}')


def _prob(name: str):
    """Lazy import of the modules of the agent ``prob`` (``core/uncertainty.py``, ``core/decision.py``)."""
    import importlib
    try:
        return importlib.import_module(f'{__package__}.{name}')
    except ModuleNotFoundError as e:
        raise NotImplementedError(f'core/{name}.py is not there yet (agent prob)') from e


class Engine:
    """Map structures on the GPU and the query pipeline. Ground truth never enters."""

    def __init__(self, map: LandmarkSet, cfg: EngineConfig | None = None, *, tuples: np.ndarray | None = None,
                 hashes: np.ndarray | None = None):
        cfg = EngineConfig() if cfg is None else cfg
        _check(cfg, map)
        self.map, self.cfg = map, cfg
        self.opt = {**EXTRA, **cfg.extra}
        t0 = time.perf_counter()
        if tuples is None:
            tuples, hashes = map_tuples(map.x, map.views, cfg)
        self.map_tuples = np.asarray(tuples, np.int64)
        self.map_hashes = np.asarray(hashes, np.float64)
        self.build_s = time.perf_counter() - t0
        self._setup()

    # ---- map structures on the GPU ----------------------------------------------------------------------
    def _setup(self) -> None:
        import torch
        from ..gpu.torch_ops import DEV, HashGrid
        from .fits import pad3
        from .lookup import ReachGrid, object_grid
        cfg, opt = self.cfg, self.opt
        self.desc = descriptor(cfg)
        self.width = width(cfg)
        if self.map_hashes.shape[1] != self.width:
            raise ValueError('map descriptors do not match the configured descriptor')
        self.similar = similarity(cfg)
        self.coord_scale = coordinate_scale(cfg, self.width)
        # triples (known vertical): orderings of 3 points, 4-DoF candidate fits
        self.triple = triple(cfg)
        self.std = cfg.extra.get('tuple', 'quad') == 'triple_std'     # ablation: STD descriptor, 6-DoF fits
        if self.triple:
            from .triples import PERM3
            self.ord = torch.as_tensor(PERM3, device=DEV)
        else:
            from ..gpu.torch_ops import ORD
            self.ord = ORD
        h = self.map_hashes if self.coord_scale is None else self.map_hashes * self.coord_scale
        self.per_probe = cfg.scale in ('normalised', 'term') or cfg.gate == 'covariance'
        # scale = 'term': the lookup runs on the normalised descriptor (scale-free), the gate on the metric one
        self.term = cfg.scale == 'term'
        hl = normalise(self.map_hashes, cfg.dim) if self.term else h
        x = self.map.x
        if len(self.map_tuples):
            span = np.linalg.norm(x[self.map_tuples[:, 1]] - x[self.map_tuples[:, 0]], axis=1)
            self.median_span = float(np.median(span))
        else:
            self.median_span = 1.0
        if not len(self.map_tuples):
            self.grid = None
        elif self.per_probe:
            cell = opt['lookup_cell'] or (2 * cfg.hash_radius / self.median_span if cfg.scale != 'none'
                                          else 2 * cfg.hash_radius)
            self.grid = ReachGrid(hl, cell)
        else:
            self.grid = HashGrid(h, cfg.hash_radius)
        self.tuples = torch.as_tensor(self.map_tuples, device=DEV)
        self.x = torch.as_tensor(x, dtype=torch.float64, device=DEV)
        self.x3 = pad3(self.x)
        self.objects = object_grid(self.x3.cpu().numpy(), cfg.count_radius)   # sparse cells for wide maps
        self.gravity_fit = opt['fit'] == 'gravity' and cfg.dim == 3
        if opt['fit'] not in ('full', 'gravity'):
            raise ValueError("extra['fit'] must be 'full' or 'gravity'")
        # kinds (option kind_match): map kind per landmark, and one count grid per kind (that kind or -1)
        self.kind_m, self.kind_grids = None, {}
        if opt['kind_match'] and self.map.kind is not None:
            km = np.asarray(self.map.kind, np.int64)
            self.kind_m = torch.as_tensor(km, device=DEV)
            x3 = self.x3.cpu().numpy()
            for c in np.unique(km[km >= 0]):
                ids = np.flatnonzero((km == c) | (km < 0))
                self.kind_grids[int(c)] = (object_grid(x3[ids], cfg.count_radius), torch.as_tensor(ids, device=DEV))
        self.n_map = len(x)
        # appearance vectors (option feat_min_cos): verification of pairs only
        self.feat_m = None
        if opt['feat_min_cos'] is not None and self.map.feat is not None:
            self.feat_m = torch.as_tensor(np.asarray(self.map.feat, np.float32), device=DEV)
        self.hm = torch.as_tensor(h, dtype=torch.float32, device=DEV)
        self.Sm = None                                       # map tuple covariances (covariance gate only)
        if (cfg.gate == 'covariance' or cfg.vote_weight != 'count') and self.map.cov is not None and opt['map_tuple_cov']:
            self.Sm = self._tuple_cov(self.x, torch.as_tensor(self.map.cov, device=DEV), self.tuples,
                                      self.map.scale_sigma).float()
            if cfg.gate == 'covariance' and 'map_var_max' not in cfg.extra:   # map term of lookup_reach
                Sl = self.Sm.double() if not self.term else self._tuple_cov(
                    self.x, torch.as_tensor(self.map.cov, device=DEV), self.tuples, 0.0, normalised=True, unit=False)
                cfg.extra['map_var_max'] = float(_prob('uncertainty').max_eigenvalue(Sl).max())
                if self.term and 'map_var_l2' not in cfg.extra:
                    # the normalised map covariance scales with 1 / |AB|^2: bound lambda * |AB|^2 instead of
                    # lambda, divided by the probe's |AB| at query time (prob, lookup_reach(length=))
                    Lm = torch.as_tensor(self.map_hashes[:, 0], dtype=torch.float64, device=DEV)
                    cfg.extra['map_var_l2'] = _prob('uncertainty').map_var_l2(Sl, Lm)
                del Sl
        self.Cm = None if self.map.cov is None else torch.as_tensor(self.map.cov, dtype=torch.float64, device=DEV)
        self.logrho = None
        if cfg.decision == 'likelihood':                     # log density of map landmarks (likelihood decision)
            D = _prob('decision')
            self.logrho = torch.as_tensor(D.map_log_density(x, float(cfg.extra.get('density_radius', 5.0))),
                                          dtype=torch.float64, device=DEV)
        self.chance = None
        if cfg.decision == 'nfa':                            # chance of a match at a wrong pose, per map cell
            self.chance = _prob('decision').chance_table(x, float(cfg.count_radius))

    def _tuple_cov(self, X, C, idx, scale_sigma, chunk: int = 1 << 18, normalised: bool | None = None,
                   unit: bool = True):
        """Descriptor covariances of the ordered tuples ``idx`` (T, 4) from the landmark covariances
        (``normalised`` default: the configured descriptor; ``unit``: apply ``quad_unit``)."""
        import torch
        U = _prob('uncertainty')
        kind = 'frame' if self.cfg.dim == 3 else 'astrometry'
        normalised = self.cfg.scale == 'normalised' if normalised is None else normalised
        out = [U.tuple_covariance(X[idx[a:a + chunk]], C[idx[a:a + chunk]], scale_sigma, kind,
                                  normalised=normalised)
               for a in range(0, len(idx), chunk)]
        w = U.WIDTH[(kind, normalised)]
        S = torch.cat(out) if out else torch.zeros((0, w, w), dtype=torch.float64, device=X.device)
        if unit and not normalised and self.coord_scale is not None:                     # the descriptor is scaled per dimension
            cs = torch.as_tensor(self.coord_scale, dtype=S.dtype, device=S.device)
            S = S * cs[:, None] * cs[None, :]
        return S

    def _kind_matches(self, A, b, xq3, kq):
        """``match_objects`` within kinds: a query landmark of kind c matches map landmarks of kind c or -1,
        one of kind -1 any map landmark; each map landmark keeps its closest query landmark per pose."""
        import torch
        from ..gpu import vote_ops as V
        from ..gpu.torch_ops import DEV
        parts = []
        for c, (grid, ids) in self.kind_grids.items():
            qs = torch.nonzero(kq == c).squeeze(1)
            if len(qs):
                p, q, m, d2 = V.match_objects(grid, A, b, xq3[qs])
                parts.append((p, qs[q], ids[m], d2))
        known = torch.as_tensor(list(self.kind_grids), dtype=torch.long, device=DEV)
        qs = torch.nonzero(~torch.isin(kq, known)).squeeze(1)       # kind -1 or a kind the map lacks
        if len(qs):
            p, q, m, d2 = V.match_objects(self.objects, A, b, xq3[qs])
            if len(known):                                   # a map landmark of a known kind only for kind -1
                ok = (kq[qs[q]] < 0) | (self.kind_m[m] < 0) | (self.kind_m[m] == kq[qs[q]])
                p, q, m, d2 = p[ok], q[ok], m[ok], d2[ok]
            parts.append((p, qs[q], m, d2))
        if not parts:
            e = torch.zeros(0, dtype=torch.long, device=DEV)
            return e, e, e
        p, q, m, d2 = (torch.cat(v) for v in zip(*parts))
        if not len(p):                                       # kinds present but no landmark matched at any pose
            e = torch.zeros(0, dtype=torch.long, device=DEV)
            return e, e, e
        # one query landmark per (pose, map landmark): the closest
        key = p * self.n_map + m
        order = torch.argsort(d2, stable=True)
        key_o = key[order]
        _, inv = torch.unique(key_o, return_inverse=True)
        first = torch.full((int(inv.max()) + 1,), len(order), dtype=torch.long, device=DEV)
        first.scatter_reduce_(0, inv, torch.arange(len(order), device=DEV), 'amin')
        sel = order[first]
        sel = sel[torch.argsort(p[sel] * len(kq) + q[sel])]       # sorted by pose, as match_objects
        return p[sel], q[sel], m[sel]

    # ---- persistence ------------------------------------------------------------------------------------
    def save(self, path) -> None:
        """Map landmarks, views, configuration, tuples and descriptors (no GPU state)."""
        m = self.map
        views = m.views if m.views is not None else []
        extra = {} if m.cov is None else {'cov': m.cov}
        if m.kind is not None:
            extra['kind'] = m.kind
        if m.feat is not None:
            extra['feat'] = m.feat
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + '.tmp.npz')
        np.savez(tmp, x=m.x, scale_sigma=m.scale_sigma, has_views=m.views is not None,
                 views_flat=np.concatenate(views).astype(np.int64) if len(views) else np.zeros(0, np.int64),
                 views_len=np.array([len(v) for v in views], np.int64), tuples=self.map_tuples,
                 hashes=self.map_hashes, cfg=json.dumps(config_to_dict(self.cfg), default=str),
                 meta=json.dumps(m.meta, default=str), version=1, **extra)
        tmp.replace(path)

    @classmethod
    def load(cls, path, cfg: EngineConfig | None = None) -> 'Engine':
        """The engine saved by :meth:`save`. ``cfg`` may change every value except those the map tuples
        depend on (``MAP_FIELDS`` and whether the descriptor is normalised)."""
        z = np.load(path, allow_pickle=False)
        saved = config_from_dict(json.loads(str(z['cfg'])))
        if cfg is None:
            cfg = saved
        elif map_key(cfg) != map_key(saved):
            raise ValueError(f'the saved map tuples were built with {map_key(saved)}, not {map_key(cfg)}')
        views = None
        if bool(z['has_views']):
            views = np.split(z['views_flat'], np.cumsum(z['views_len'])[:-1]) if len(z['views_len']) else []
        m = LandmarkSet(z['x'], cov=z['cov'] if 'cov' in z.files else None,
                        kind=z['kind'] if 'kind' in z.files else None, scale_sigma=float(z['scale_sigma']),
                        views=views, meta=json.loads(str(z['meta'])),
                        feat=z['feat'] if 'feat' in z.files else None)
        return cls(m, cfg, tuples=z['tuples'], hashes=z['hashes'])

    # ---- query ------------------------------------------------------------------------------------------
    def warmup(self) -> None:
        """One query on map landmarks around the first one (kernel loading, solver handles)."""
        x = self.map.x
        if not len(x):
            return
        r = 2 * (self.cfg.neighborhood_radius or 25.0)
        local = x[np.linalg.norm(x[:, :2] - x[0, :2], axis=1) < r] - x[0]
        self.localize(LandmarkSet(local))

    def localize(self, query: LandmarkSet) -> Result:
        """Pose of the query in the map, or "not in map" (``Result.R is None``). Retried when the shared
        GPU runs out of memory; the result does not depend on the attempt."""
        import torch
        attempts = int(self.opt['oom_attempts'])
        for k in range(attempts):
            try:
                res = self._localize(query)
            except (torch.OutOfMemoryError, RuntimeError) as e:
                full = isinstance(e, torch.OutOfMemoryError) or any(w in str(e) for w in ('CUSOLVER', 'CUBLAS',
                                                                                        'out of memory'))
                if not full or k == attempts - 1:
                    raise
                torch.cuda.empty_cache()
                time.sleep(2.0 * (k + 1))
                continue
            if k:
                res.stats['oom_retries'] = float(k)
            return res

    def _localize(self, query: LandmarkSet) -> Result:
        import torch
        from ..gpu import vote_ops as V
        from ..gpu.torch_ops import DEV
        from .fits import lift, pad3, segment_fit, tuple_fit
        from .votes import distinct_count, origin_error, regroup, vote_groups
        cfg, opt = self.cfg, self.opt
        if query.dim != cfg.dim:
            raise ValueError(f'query is {query.dim}D, the engine {cfg.dim}D')

        def clock():
            if opt['timed']:
                torch.cuda.synchronize()
            return time.perf_counter()

        t = [clock()]
        N = len(query)
        res = Result(n=N, stats=dict(tuples=0, probes=0, candidates=0, fits=0, groups=0))
        if N < max(int(opt['min_landmarks']), 4) or self.grid is None:
            return res
        pool = query_pool(query.x, cfg)
        res.stats['tuples'] = len(pool)
        t.append(clock())
        res.timing['pool_s'] = t[-1] - t[-2]
        if not len(pool):
            return res
        xq = torch.as_tensor(query.x, dtype=torch.float64, device=DEV)
        pl = torch.as_tensor(pool, device=DEV)
        h, length, ti, oi = query_descriptors(xq[pl], cfg)
        if not len(h):
            return res
        hl = normalise(h, cfg.dim).float() if self.term else None     # lookup descriptor of scale = 'term'
        if self.coord_scale is not None:
            h = h * torch.as_tensor(self.coord_scale, device=DEV)
        hf = h.float() if hl is None else hl
        # covariance of every probe's descriptor (covariance gate, weighted votes)
        need_cov = cfg.gate == 'covariance' or cfg.vote_weight != 'count'
        Sq = None
        if need_cov:
            if query.cov is not None:
                C = torch.as_tensor(query.cov, dtype=torch.float64, device=DEV)
            else:
                C = (cfg.sigma ** 2) * torch.eye(cfg.dim, dtype=torch.float64, device=DEV).expand(N, cfg.dim, cfg.dim)
            Sq = self._tuple_cov(xq, C, pl[ti].gather(1, self.ord[oi]), query.scale_sigma)
        if cfg.gate == 'covariance':
            Sr = Sq if not self.term else self._tuple_cov(xq, C, pl[ti].gather(1, self.ord[oi]), 0.0, normalised=True,
                                                          unit=False)
            if self.term:                                   # normalised lookup, then the metric gate (dof)
                Lp = length / (1 + 2 * float(query.scale_sigma))
                reach = _prob('uncertainty').lookup_reach(Sr, cfg, length=Lp, dof=h.shape[1])
            else:
                reach = _prob('uncertainty').lookup_reach(Sr, cfg)
        elif cfg.scale != 'none':
            reach = cfg.hash_radius / length.clamp_min(1e-9)
        else:
            reach = None
        # lookups in chunks of probes bound the GPU memory; rows stay ordered by query tuple, largest span
        # first. With a covariance gate or weights, each chunk is gated at once and the cap applies after it.
        U = _prob('uncertainty') if need_cov else None
        if need_cov:
            r_probe = reach if reach is not None else torch.full((len(h),), cfg.hash_radius, device=DEV)
            w_dim = h.shape[1]
            ball = math.pi ** (w_dim / 2) / math.gamma(w_dim / 2 + 1) * r_probe.double() ** w_dim
        qrows, mrows, wrows, n, n_look = [], [], [], 0, 0
        step = int(opt['lookup_chunk'])
        for a in range(0, len(h), step):
            qr, mr = (self.grid.query(hf[a:a + step]) if reach is None
                      else self.grid.query(hf[a:a + step], reach[a:a + step]))
            qr = qr + a
            n_look += len(qr)
            if need_cov and len(qr):
                density = (torch.bincount(qr - a, minlength=min(step, len(h) - a)).double()
                           / ball[a:a + step].clamp_min(1e-300))[qr - a]
                keep, wgt = U.gate_and_weight(h[qr], Sq[qr], self.hm[mr].double(),
                                              None if self.Sm is None else self.Sm[mr].double(), density, cfg)
                if cfg.gate != 'covariance':
                    keep = torch.ones_like(keep)
                qr, mr = qr[keep], mr[keep]
                wrows.append(wgt.double()[keep])
            qrows.append(qr)
            mrows.append(mr)
            n += len(qr)
            if n >= opt['max_candidates']:                  # later rows would be cut by the cap anyway
                break
        res.stats.update(probes=int(len(h)), candidates=int(n_look))
        if need_cov:
            res.stats['gated'] = int(n)
        if not n:
            return res
        qrow, mrow = torch.cat(qrows), torch.cat(mrows)
        weight = torch.cat(wrows) if (need_cov and cfg.vote_weight != 'count') else None
        if n > opt['max_candidates']:
            qrow, mrow = qrow[:opt['max_candidates']], mrow[:opt['max_candidates']]
            if weight is not None:
                weight = weight[:opt['max_candidates']]
        kq = None
        if self.kind_m is not None:
            kq = (torch.as_tensor(np.asarray(query.kind, np.int64), device=DEV) if query.kind is not None
                  else torch.full((N,), -1, dtype=torch.long, device=DEV))
        cos_tilt = (math.cos(math.radians(float(opt['max_tilt_deg']))) if opt['max_tilt_deg'] is not None
                    and cfg.dim == 3 else None)
        fq, cos_min = None, None
        if self.feat_m is not None and query.feat is not None:
            fq = torch.as_tensor(np.asarray(query.feat, np.float32), device=DEV)
            cos_min = float(opt['feat_min_cos'])
        log_s = None
        if opt['scale_gate'] and self.similar and query.scale_sigma > 0:
            log_s = float(opt['scale_gate']) * float(query.scale_sigma)
        parts = []
        step = int(opt['fit_chunk'])
        for a in range(0, len(qrow), step):                 # chunks bound the memory of the fits
            qr, mr = qrow[a:a + step], mrow[a:a + step]
            qv = pl[ti[qr]].gather(1, self.ord[oi[qr]])
            mv = self.tuples[mr]
            R, tr, s, rms = tuple_fit(xq[qv], self.x[mv], self.similar, self.gravity_fit or (self.triple and not self.std))
            keep = rms <= cfg.fit_radius
            if kq is not None:                              # the kinds of the 4 pairs agree (-1: any)
                a_, b_ = kq[qv], self.kind_m[mv]
                keep &= ((a_ == b_) | (a_ < 0) | (b_ < 0)).all(1)
            if cos_tilt is not None:                        # known vertical: the z axis may not tilt
                keep &= R[:, 2, 2] >= cos_tilt
            if fq is not None:                              # appearance of every pair of the candidate
                keep &= ((fq[qv] * self.feat_m[mv]).sum(-1) >= cos_min).all(1)
            if log_s is not None:                           # scale within the prior of the query
                keep &= torch.log(s).abs() <= log_s
            parts.append((R[keep], tr[keep], s[keep], qv[keep], mv[keep], ti[qr][keep] * len(self.tuples) + mr[keep],
                          keep))
        R, tr, s, qv, mv, pair, kept = (torch.cat(v) for v in zip(*parts))
        if weight is not None:
            weight = weight[kept]
        res.stats['fits'] = int(len(R))
        t.append(clock())
        res.timing['candidates_s'] = t[-1] - t[-2]
        if not len(R):
            return res
        mask = None
        if opt['vote_max_error']:                           # only well-determined poses vote
            mask = origin_error(xq[qv], cfg.sigma) <= float(opt['vote_max_error'])
            res.stats['voters'] = int(mask.sum())
        gid, votes = vote_groups(R, tr, s, pair, weight, cfg, mask, P=xq[qv] if opt['soft'] else None)
        G = len(votes)
        t.append(clock())
        res.timing['votes_s'] = t[-1] - t[-2]
        if not G:
            return res
        xq3 = pad3(xq)

        def pooled_fit(gid):
            sel = gid >= 0
            g, q, m, _ = V.pool_pairs(gid[sel], qv[sel], mv[sel], N, self.n_map)
            w = torch.ones(len(g), dtype=torch.float64, device=DEV)
            src, dst = xq[q], self.x[m]
            Rg, tg, sg, npair = segment_fit(src, dst, w, g, G, self.similar, self.gravity_fit)
            # fixed passes; each selects among ALL pooled pairs of the group (see ours_vote)
            for radius in cfg.pool_radii:
                A, b = lift(Rg, tg, sg)
                ok = V.residuals(A, b, g, pad3(src), pad3(dst)) <= radius
                Rg, tg, sg, npair = segment_fit(src[ok], dst[ok], w[ok], g[ok], G, self.similar, self.gravity_fit)
            return Rg, tg, sg, npair

        Rg, tg, sg, npair = pooled_fit(gid)
        if opt['regroup']:                                  # membership by residual, then the same pooled fit
            A, b = lift(Rg, tg, sg)
            gid = regroup(A, b, npair >= 3, qv, mv, xq3, self.x3, float(opt['regroup']))
            votes = distinct_count(gid, pair, G, weight)
            Rg, tg, sg, npair = pooled_fit(gid)
        t.append(clock())
        res.timing['pooled_fit_s'] = t[-1] - t[-2]
        A, b = lift(Rg, tg, sg)
        if kq is None:
            pose, qi, mi, _ = V.match_objects(self.objects, A, b, xq3)
        else:                                               # matches only between landmarks of one kind
            pose, qi, mi = self._kind_matches(A, b, xq3, kq)
        if fq is not None and len(qi):                      # appearance check of every match
            ok = (fq[qi] * self.feat_m[mi]).sum(-1) >= cos_min
            pose, qi, mi = pose[ok], qi[ok], mi[ok]
        valid = npair >= 3
        if log_s is not None:                               # groups outside the scale prior do not count
            valid &= torch.log(sg).abs() <= log_s
        count = torch.bincount(pose, minlength=G) * valid
        t.append(clock())
        res.timing['count_s'] = t[-1] - t[-2]
        one = torch.ones(len(qi), dtype=torch.float64, device=DEV)
        Rf, tf, sf, _ = segment_fit(xq[qi], self.x[mi], one, pose, G, self.similar, self.gravity_fit)
        if cfg.final_radius:                                # one fixed tighter pass for the output pose
            A, b = lift(Rf, tf, sf)
            ok = V.residuals(A, b, pose, xq3[qi], self.x3[mi]) <= cfg.final_radius
            Rf2, tf2, sf2, n2 = segment_fit(xq[qi[ok]], self.x[mi[ok]], one[ok], pose[ok], G, self.similar,
                                            self.gravity_fit)
            big = n2 >= 6
            Rf = torch.where(big[:, None, None], Rf2, Rf)
            tf = torch.where(big[:, None], tf2, tf)
            sf = torch.where(big, sf2, sf)
        t.append(clock())
        res.timing['final_fit_s'] = t[-1] - t[-2]
        # decision
        if cfg.decision == 'likelihood':
            D = _prob('decision')
            gt = dict(count=count, votes=votes, pairs=npair, R=Rf, t=tf, s=sf, R_pool=Rg, t_pool=tg, s_pool=sg)
            Cq = (torch.as_tensor(query.cov, dtype=torch.float64, device=DEV) if query.cov is not None else
                  (cfg.sigma ** 2) * torch.eye(cfg.dim, dtype=torch.float64, device=DEV).expand(N, cfg.dim, cfg.dim))
            Ap, bp = lift(Rg, tg, sg)                       # pooled pose, as the count
            gt.update(D.match_terms(Ap, bp, pose, qi, mi, xq, Cq, self.x, self.Cm, self.logrho))
            best, score = D.decide(gt, N, cfg)
            best = None if best is None else int(best)
            score = float(score)
            cnt, vts = count.cpu().numpy(), votes.cpu().numpy()
            top = int(np.lexsort((-vts, -cnt))[0]) if best is None else best
        elif cfg.decision == 'nfa':                         # decision without a line
            D = _prob('decision')
            cnt, vts = count.cpu().numpy(), votes.cpu().numpy()
            tpos = tf.cpu().numpy()
            top = int(np.lexsort((-vts, -cnt))[0])
            p = D.chance_at(self.chance, tpos[top])
            floor = len(self.map.views) if (opt['nfa_tests'] == 'views' and self.map.views is not None) else 0
            shc = None
            if opt['nfa_local'] and cnt[top] > 0:           # the same count at shifted poses of the top group
                sh = torch.as_tensor(D.NFA_SHIFTS, dtype=torch.float64, device=DEV)
                Ap, bp = lift(Rg[top:top + 1], tg[top:top + 1], sg[top:top + 1])   # pooled pose, as the count
                As, bs = Ap.expand(len(sh), -1, -1), bp.repeat(len(sh), 1)
                bs[:, :2] += sh
                if kq is None:
                    ps = V.match_objects(self.objects, As, bs, xq3)[0]
                else:
                    ps = self._kind_matches(As, bs, xq3, kq)[0]
                shc = torch.bincount(ps, minlength=len(sh)).cpu().numpy()
            best, score, det = D.decide_nfa(cnt, vts, tpos, N, len(R), p, opt, min_tests=floor, shift_counts=shc)
            res.stats.update(chance_p=p, log10_nfa=det['log10_nfa'], count_far=det['count_far'])
            if shc is not None:
                res.stats.update(log10_local=det['log10_local'], shift_max=det['shift_max'])
        else:
            cnt, vts = count.cpu().numpy(), votes.cpu().numpy()
            top = int(np.lexsort((-vts, -cnt))[0])
            thr = cfg.accept_count + cfg.accept_slope * N
            score = float(cnt[top] - thr)
            # min_votes counts distinct pairs; weighted votes are sums of weights in (0, 1) (prob, 2026-11-12:
            # with likelihood weights the best group was rejected because its weighted votes were below 1)
            nv = vts if weight is None else distinct_count(gid, pair, G).cpu().numpy()
            best = top if (cnt[top] >= thr and nv[top] >= opt['min_votes']) else None
        # the best count at another pose (beyond ratio_dist or ratio_angle of the top group)
        Rn, tn = Rf.cpu().numpy(), tf.cpu().numpy()
        dist = np.linalg.norm(tn - tn[top], axis=1)
        cosang = (np.einsum('gij,ij->g', Rn, Rn[top]) - (1 if cfg.dim == 3 else 0)) / (2 if cfg.dim == 3 else 2)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        other = (dist > opt['ratio_dist']) | (ang > opt['ratio_angle'])
        res.stats['count_other'] = int(cnt[other].max()) if other.any() else 0
        if best is not None and opt['min_ratio'] and cnt[best] < float(opt['min_ratio']) * res.stats['count_other']:
            best = None                                     # ablation: a second pose counts nearly as much
        # groups best first (decision order), the accepted one (if any) first
        order = np.lexsort((-vts, -cnt))
        if best is not None:
            order = np.r_[best, order[order != best]]
        rank = np.empty(G, np.int64)
        rank[order] = np.arange(G)
        o = torch.as_tensor(order, device=DEV)
        Rf_, tf_, sf_ = Rf[o].cpu().numpy(), tf[o].cpu().numpy(), sf[o].cpu().numpy()
        pose_c, qi_c, mi_c = pose.cpu().numpy(), qi.cpu().numpy(), mi.cpu().numpy()
        res.groups = dict(R=Rf_, t=tf_, s=sf_, votes=vts[order], count=cnt[order], pairs=npair[o].cpu().numpy(),
                          R_pool=Rg[o].cpu().numpy(), t_pool=tg[o].cpu().numpy(), s_pool=sg[o].cpu().numpy())
        res.stats['groups'] = G
        res.score = score
        if G:
            res.count = int(cnt[order[0]])
        if best is not None:
            sel_b = pose_c == best
            res.R, res.t, res.s = Rf_[0], tf_[0], float(sf_[0])
            res.accepted = True
            res.matches = np.c_[qi_c[sel_b], mi_c[sel_b]]
        else:
            first = pose_c == order[0] if G else np.zeros(0, bool)
            res.matches = np.c_[qi_c[first], mi_c[first]] if G else np.zeros((0, 2), np.int64)
        t.append(clock())
        res.timing['transfer_s'] = t[-1] - t[-2]
        if opt['keep_votes']:
            gidc = gid.cpu().numpy()
            res.votes = dict(t=tr.cpu().numpy(), R=R.float().cpu().numpy(), s=s.float().cpu().numpy(),
                             weight=(weight.float().cpu().numpy() if weight is not None
                                     else np.ones(len(R), np.float32)),
                             group=np.where(gidc >= 0, rank[np.clip(gidc, 0, None)], -1),
                             q_tuple=qv.cpu().numpy().astype(np.int32), m_tuple=mv.cpu().numpy().astype(np.int32))
            t.append(clock())
            res.timing['votes_out_s'] = t[-1] - t[-2]
        return res
