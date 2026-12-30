"""``ours_gpu``: ``ours`` with every candidate evaluated in one batch on the GPU (custom CUDA kernels).

Same map (``map_key`` and map folder of ``ours``), same cached objects, same query tuples (map rule,
largest span first, ``query_cap``) and the same candidates as the processor code of ``ours``. The
order of work differs: ``ours`` verifies candidates one small batch at a time until one is accepted
or the time budget ends; here the back-end (``gpu/backend.py``) looks up every query tuple and fits
every candidate on the GPU. Two decisions (``gpu.decision``):

- ``top_count`` (default): the match count of every candidate pose against the map objects on the
  GPU, then the unchanged acceptance test of ``ours`` (``_RecordingVerifier.check`` with refit and
  polish, on the processor) on the ``top`` candidates with the highest counts that reach the count
  gate, in that order; the first one accepted wins.
- ``vote``: the vote-first decision of ``ours_vote`` (parameters in ``vote``, same defaults, same
  rule ``ours_vote.decide``), all stages on the GPU (``Backend.run_vote``): pose votes on two grids,
  groups, pooled pairs, pooled fits with fixed passes, one match count per group, final fits.
  ``vote.query_take`` (or ``tuple_take``) selects the query rule of ``ours_vote``.

``gpu.live_extraction`` extracts the query objects at query time with ``landmarks/objects_gpu.py``
(the same objects as the cached processor extractor) instead of reading the cache; the map stays the
cached one. There is no time budget inside the method: the work per query is bounded by ``query_cap``.

``gpu.tuple = 'triple_gravity'`` (with ``decision = 'vote'``) runs the triples with the known vertical of the
shared engine in custom kernels (``gpu/backend_tri.py``): the values are ``EngineConfig`` fields under
``engine`` (as for ``ours_engine``; the frozen ones of ``ours_engine_tri``), the map objects and map triples
are those of ``ours_engine`` (its cache ``<work>/demos/boreas/engine/<map folder>-<key>.npz``, built and
saved by the engine if missing), the decision is the engine's line rule (``ours_vote.decide``).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, register
from ..landmarks.map import LandmarkMap
from ..tuplehash.index import SpatialIndex
from .ours import Ours, _RecordingVerifier
from .ours_vote import VOTE_DEFAULTS, decide

# lookup: 'grid' (built-in kernel) or a lookup of gpu/lookup_*.py made exact, e.g. 'grid_hash:cell=1', 'kdtree';
#   'inplace[:options]' (triples and quads): the lookup that tests in place (gpu/lookup_inplace.py, scale item S1;
#   options sub=1, fmt=..., proj=..., step=...), the same candidates as the reference grid at the cap
# tuple: 'quad' (ours_vote) or 'triple_gravity' (the engine's triples, values under `engine`)
# map (quads): 'ours' (index.npz of the map folder) or 'engine' (map tuples of ours_engine with the default
#   EngineConfig, its cache; the same tuples in the same order as the PyTorch engine's quads)
# compact (in-place lookup): 8-byte candidates and a sparse vote table (scale item S2, same answers); triples
#   (TripleBackend.run_compact) and quads (Backend.run_vote_compact, docs/scale_quads.md)
# map_select (quads with map = 'engine', triples): the stop list of the map tuples (core/tuples.select_map_tuples), the
#   selected tuples of ours_engine (its cache); quads take the selection with the default EngineConfig (quads);
#   optional map_select.seed (cap_random; absent = the frozen draw): another fixed draw (docs/corners_check.md)
# accept: 'line' (count >= a + b N, ours_vote.decide) or 'nfa' (the decision without a line of core/decision.py,
#   decide_nfa, with the engine's inputs; the triples also take it from `engine.decision = "nfa"`)
# nfa_local (with accept = 'nfa'): the local term of core/decision.py (log10_local): the top group's count at the
#   shifted poses NFA_SHIFTS of its pooled pose, counted by the kernels (variant of 2026-11-17, not frozen)
# count_local (method value, on by default from 2026-11-21, the user's decision; docs/scale_limits.md): the match count
#   of the vote decision takes the differences to the map objects in float64, so it does not depend on where the map
#   centre lies; count_local = false: the count of the runs before 2026-11-21 (float32 positions relative to the map
#   centre); count_center (method value, a precision test of that count only, implies count_local = false): the origin
#   of its float32 positions
GPU_DEFAULTS = dict(top=8, decision='top_count', fused=False, votes=False, lookup='grid', gpu_memory_gb=4.0,
                    live_extraction=False, tuple='quad', map='ours', compact=False, accept='line', nfa_local=False)


def engine_map(workdir: Path, ecfg, map_select: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map objects, map tuples and descriptors of ``ours_engine`` with the configuration ``ecfg`` (the same
    cache file as ``OursEngine.load_map``; built by the engine and saved there if it is missing). ``map_select``
    (scale plan S4, stop list): the selected map tuples of ``ours_engine`` with the same selection (cache path
    of ``ours_engine.engine_cache_path``, built on the processor by ``build_engine`` if missing)."""
    return _read_cache(engine_cache_file(workdir, ecfg, map_select), ecfg)


def engine_cache_file(workdir: Path, ecfg, map_select: dict | None = None) -> Path:
    """The engine cache file of ``engine_map`` (built if it is missing)."""
    from ..core.engine import Engine, map_key
    from ..core.types import LandmarkSet
    from .ours_engine import boreas_views
    workdir = Path(workdir)
    if map_select:
        from .ours_engine import build_engine, engine_cache_path
        cache = engine_cache_path(workdir, ecfg, map_select)
        if not cache.exists():
            build_engine(workdir, ecfg, map_select, gpu=False)
        return cache
    key = hashlib.sha1(json.dumps(map_key(ecfg), sort_keys=True).encode()).hexdigest()[:8]
    split = workdir.parent.name           # same naming rule as OursEngine.load_map
    stem = workdir.name if split == 'outbound' else f'{split}-{workdir.name}'
    cache = workdir.parent.parent.parent / 'demos' / 'boreas' / 'engine' / f'{stem}-{key}.npz'
    if not cache.exists():
        lm = LandmarkMap.load(workdir / 'landmarks.npz')
        if lm.obs_kf is None:
            raise RuntimeError('landmark map has no observation records; rebuild it')
        Engine(LandmarkSet(lm.xyz, views=boreas_views(lm), meta=dict(source=str(workdir))), ecfg).save(cache)
    return cache


# the in-place lookup without stored descriptors is loaded from its layout file (gpu/layout_cache.py, written next to
# the engine cache at the first load; docs/scale_limits.md item 3b): the load peak on the GPU is the resident map. False:
# the grid is built at every load (the same arrays)
LAYOUT_FILES = True


def _read_cache(cache: Path, ecfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map objects (in RAM), map tuples and descriptors (memory maps of the uncompressed cache: no whole copy in RAM,
    docs/scale_limits.md item 4) of an engine cache, checked against the tuple configuration."""
    from ..core.engine import config_from_dict, map_key
    from ..gpu.mapload import npz_mmap
    z = np.load(cache, allow_pickle=False)
    if map_key(config_from_dict(json.loads(str(z['cfg'])))) != map_key(ecfg):
        raise ValueError(f'{cache} was built with another tuple configuration')
    x = z['x']
    del z
    m = npz_mmap(cache, ('tuples', 'hashes'))
    return x, m['tuples'], m['hashes']


WARMUP_MAX = 2300      # objects of the warm-up query (group_solve holds a query of at most 2,339 objects; the largest
                       # warm-up of a stored Boreas map of `ours` is 2,043 objects, so nothing changes there)


def warmup_objects(xy: np.ndarray, limit: int = WARMUP_MAX) -> np.ndarray:
    """The warm-up query: map objects within 50 m of the first one, relative to it; at most the ``limit`` nearest
    (a dense indoor map holds more within 50 m; on Boreas the cap is not reached, so nothing changes there).
    It only compiles the kernels and fills the allocator; its answer is not used. The triples pass the smaller limit of
    their group kernel (``kernels_tri.GROUP_SOLVE3_MAX``; docs/cross_dataset.md: a dense forest map holds more)."""
    d = np.linalg.norm(xy[:, :2] - xy[0, :2], axis=1)
    local = np.flatnonzero(d < 50)
    if len(local) > limit:
        local = local[np.argsort(d[local], kind='stable')[:limit]]
    return xy[local] - xy[0]


def object_order(lm) -> np.ndarray:
    """Map objects ordered by the first map keyframe that saw them (ties by index): objects of one triple are then
    close in this order (the 8-byte map triples of gpu/lookup_inplace.py, ``idx=16``)."""
    ok = lm.obs_owner >= 0
    first = np.full(len(lm.xyz), np.iinfo(np.int64).max)
    np.minimum.at(first, lm.obs_owner[ok].astype(np.int64), lm.obs_kf[ok].astype(np.int64))
    return np.lexsort((np.arange(len(first)), first))


@register('ours_gpu')
class OursGpu(Ours):
    """``ours`` with the batch back-end on the GPU; the map is that of ``ours`` (same key, same folder)."""

    def __init__(self, gpu: dict | None = None, vote: dict | None = None, engine: dict | None = None,
                 map_select: dict | None = None, vote3d: dict | None = None, tag_weight: float | None = None,
                 count_local: bool | None = None, count_center: list | None = None, lmrule: dict | None = None,
                 live_frontend: dict | None = None, member_cap: int | None = None, scale_anytime: dict | None = None,
                 attr_filter: dict | None = None, lmrule_only: bool | None = None, lm_counts: bool | None = None,
                 regroup_f32: bool | None = None, fit_once: bool | None = None, views_one_wait: bool | None = None,
                 **params):
        super().__init__(**params)
        # with the option lmrule, the decision of the vote (decide_nfa and its shift counts on the GPU) is replaced by the
        # rule; lmrule_only skips it (docs/runtime_cuda.md section 10; off by default, only stored when set): the same
        # answers, without the debug values chance_p, log10_nfa and count_far
        self.lmrule_only = bool(lmrule_only)
        if lmrule_only:
            self.params['lmrule_only'] = True
        # test 2 of lmrule: the counts within the radius per pose on the GPU, a few numbers to the host instead of the
        # offsets of every query landmark (docs/runtime_cuda.md section 10; off by default, only stored when set)
        self.lm_counts = bool(lm_counts)
        if lm_counts:
            self.params['lm_counts'] = True
        # regroup of the triple back-end with a float32 test before the float64 one (the same members; docs/runtime_cuda.md
        # section 10; off by default, only stored when set; compact pipeline)
        self.regroup_f32 = bool(regroup_f32)
        if regroup_f32:
            self.params['regroup_f32'] = True
        # the vote keys of both bin grids from one fit per candidate (the same keys; docs/runtime_cuda.md section 10; off
        # by default, only stored when set; compact pipeline)
        self.fit_once = bool(fit_once)
        if fit_once:
            self.params['fit_once'] = True
        # rolling-window vote: the triple counts of all views with one wait (the same pools; docs/runtime_cuda.md
        # section 10; off by default, only stored when set)
        self.views_one_wait = bool(views_one_wait)
        if views_one_wait:
            self.params['views_one_wait'] = True
        # anytime form of the probe budget (docs/scale_lookup.md, lever a; off by default, only stored when set):
        # {budgets = [b1, b2, ...], theta, delta}: the query runs with engine.extra.probe_budget = b1, b2, ... (a step may
        # be a table {probe_budget, test_radius, cell_cap}: e.g. the two-pass radius form, lever d) and stops
        # at the first run whose decision is reached (option lmrule: test2 score of the pick >= theta and lead >= delta;
        # else an accepted group); the last run's answer is returned, times summed
        self.anytime = None
        if scale_anytime:
            self.anytime = dict(scale_anytime)
            if not self.anytime.get('budgets'):
                raise ValueError('scale_anytime needs budgets')
            self.params['scale_anytime'] = dict(scale_anytime)
        # landmark attributes tested on the lookup candidates (gpu/attr_filter.py, docs/tuple_selectivity.md; off by
        # default, only stored when set): {type: bool, code_sum: int (-1 off), banks: int, spread: int, kernel: bool (query codes in one CUDA kernel), map_codes: path of an npz
        # with ``code`` (uint32 per map landmark, map order)}; the query codes come from the frame's points
        # (landmarks/shape_code.codes_torch, on the GPU)
        self.attr_filter = None
        if attr_filter:
            unknown = set(attr_filter) - {'type', 'code_sum', 'banks', 'spread', 'map_codes', 'kernel'}
            if unknown:
                raise ValueError(f'unknown attr_filter values {sorted(unknown)}')
            self.attr_filter = dict(attr_filter)
            self.params['attr_filter'] = dict(attr_filter)
        # room of the member tables of the triple back-end (TripleBackend.member_cap, 2048 by default): a query whose
        # groups have more members is run again with room for all, so the answer does not depend on it; a larger room
        # only saves the repeat (docs/runtime_cuda.md; off by default, only stored when set)
        self.member_cap = None
        if member_cap is not None:
            self.member_cap = int(member_cap)
            self.params['member_cap'] = self.member_cap
        # query front-end on the GPU without PyTorch (docs/runtime_cuda.md; off by default, only stored when set):
        # extractor kind and values, e.g. {kind = "frontend_cuda", objects = {...}, topview = {...}}; ``localize`` then
        # extracts from the frame (a levelled cloud) and ``localize_scans`` from the scans of a window
        self.live_frontend = None
        if live_frontend:
            self.live_frontend = dict(live_frontend)
            self.params['live_frontend'] = dict(live_frontend)
        # decision rules from the landmark map (core/lmrules.py, docs/runtime_cuda.md; off by default, only stored when
        # set): replace the decision of the vote by the rule; the hash and the vote are unchanged
        self.lmrule = self.lmgrid = self.look = None
        # the decision of the final design inside the engine (2026-12-30): map statistics per query mode ('single',
        # 'earlier'), read at map load from the map folder (map_statistics.MapStatistics.FILES) or set by
        # set_map_statistics; without them localize returns the hypothesis as before (no decision)
        self.map_stats = {'single': None, 'earlier': None}
        if lmrule:
            from ..core.lmrules import parse
            self.lmrule = parse(dict(lmrule))
            self.params['lmrule'] = dict(lmrule)
        # match count (docs/scale_limits.md): count_local on unless set false (or implied false by count_center); stored
        # in the parameters, so a run's manifest names the count it used
        if count_local is None:
            count_local = count_center is None
        self.count_local = bool(count_local)
        self.params['count_local'] = self.count_local
        self.count_center = None
        if count_center is not None:
            if self.count_local:
                raise ValueError('count_center is a test of the float32 count (count_local = false)')
            self.count_center = [float(v) for v in count_center]
            if len(self.count_center) != 3:
                raise ValueError('count_center: three numbers')
            self.params['count_center'] = list(self.count_center)
        self.map_select = None
        self.vote3d = None
        self._frame_uid = ''
        # tag weight (docs/spires_e2e.md, off by default): a tuple with at least one tagged landmark (Landmarks.tag > 0,
        # e.g. a three-plane corner) is w times as likely to be kept by the query cap (kernels.tag_cap: rank r / w) and
        # by the stop list of the map tuples (map_select cap_random: weighted draw); w = 1 is the path without it
        self.tag_weight = 1.0
        if tag_weight is not None:          # only stored when set (frozen parameters)
            if not float(tag_weight) > 0:
                raise ValueError('tag_weight must be positive')
            self.tag_weight = float(tag_weight)
            self.params['tag_weight'] = float(tag_weight)
        if vote3d:          # upright-free vote bins (gpu/vote3d.py, docs/scale_vote3d.md); only stored when set
            from ..gpu.vote3d_config import parse_options       # no torch: also read by ours_cpu
            self.vote3d = parse_options(dict(vote3d))
            self.params['vote3d'] = dict(vote3d)
        if map_select:      # stop list of the map triples (scale plan S4); only stored when set (frozen parameters)
            from ..core.tuples import SELECT_RULES
            rule = map_select.get('rule')
            if rule not in SELECT_RULES or ('views' if rule == 'min_views' else 'drop') not in map_select:
                raise ValueError(f'map_select needs rule (one of {SELECT_RULES}) and drop (min_views: views)')
            self.map_select = dict(map_select)
            self.params['map_select'] = dict(map_select)
        for name, given, known in (('gpu', gpu, GPU_DEFAULTS), ('vote', vote, VOTE_DEFAULTS)):
            unknown = set(given or {}) - set(known)
            if unknown:
                raise ValueError(f'unknown {name} parameters {sorted(unknown)}')
        self.params['gpu'] = {**GPU_DEFAULTS, **(gpu or {})}
        self.triple = self.params['gpu']['tuple'] == 'triple_gravity'
        if self.params['gpu']['tuple'] not in ('quad', 'triple_gravity'):
            raise ValueError("gpu.tuple must be 'quad' or 'triple_gravity'")
        if self.triple:
            from ..core.engine import config_from_dict, config_to_dict
            from ..gpu.tri_config import check_config
            if self.params['gpu']['decision'] != 'vote' or vote:
                raise ValueError('triples: gpu.decision = "vote", values under `engine` (no `vote` table)')
            self.ecfg = config_from_dict(engine)
            check_config(self.ecfg)
            self.params['engine'] = config_to_dict(self.ecfg)
            self.params['vote'] = dict(accept_count=self.ecfg.accept_count, accept_slope=self.ecfg.accept_slope,
                                       min_votes={**self.ecfg.extra}.get('min_votes', 1))
        elif engine:
            raise ValueError('engine values need gpu.tuple = "triple_gravity"')
        elif self.params['gpu']['decision'] == 'vote':
            self.params['vote'] = {**VOTE_DEFAULTS, **(vote or {})}
        elif vote:
            raise ValueError('vote parameters need gpu.decision = "vote"')
        if self.triple and self.ecfg.decision == 'nfa':
            self.params['gpu']['accept'] = 'nfa'
            if self.ecfg.extra.get('nfa_local'):
                self.params['gpu']['nfa_local'] = True
        if self.params['gpu']['nfa_local'] and self.params['gpu']['accept'] != 'nfa':
            raise ValueError('gpu.nfa_local needs the decision without a line (accept = "nfa")')
        if self.params['gpu']['accept'] not in ('line', 'nfa'):
            raise ValueError("gpu.accept must be 'line' or 'nfa'")
        if self.vote3d is not None and (self.triple or self.params['gpu']['decision'] != 'vote'
                                        or not self.params['gpu']['compact']):
            raise ValueError('vote3d is for the quads with the vote decision and the compact pipeline (gpu.compact)')
        if self.live_frontend is not None and not self.triple:
            raise ValueError('live_frontend is for the triples')
        if self.lmrule is not None and not (self.triple and self.params['gpu']['accept'] == 'nfa'):
            raise ValueError('lmrule is for the triples with the decision without a line (engine.decision = "nfa")')
        if self.vote3d is not None and self.vote3d.decision6 and self.params['gpu']['accept'] != 'nfa':
            raise ValueError('vote3d.decision6 needs the decision without a line (gpu.accept = "nfa")')
        self.backend = self.live = None
        self.chance = None
        self.n_views = 0

    map_registry_name = 'ours'      # the map is the one of ``ours`` (same key, same folder)

    def _map_select(self) -> dict | None:
        """The stop list of the map tuples, with the tag weight when it is on (part of the engine cache name)."""
        if self.map_select and self.tag_weight != 1.0:
            return {**self.map_select, 'weight': self.tag_weight}
        return self.map_select

    def _set_query_tag(self, lm) -> None:
        """Tagged query landmarks for the weighted query cap (only with the tag weight on)."""
        tag = getattr(lm, 'tag', None)
        if self.tag_weight == 1.0 or tag is None:
            self.backend.query_tag = None
            return
        import torch
        self.backend.query_tag = torch.as_tensor(np.asarray(tag) > 0, device='cuda')

    def _set_query_attr(self, points, lm, timing: dict) -> None:
        """Types and shape codes of the query landmarks for the option ``attr_filter`` (codes on the GPU)."""
        import torch
        t0 = time.perf_counter()
        a = self.attr_filter
        n = len(lm.xyz)
        tag = np.zeros(n, np.int8) if getattr(lm, 'tag', None) is None else np.asarray(lm.tag, np.int8)
        qtag = torch.as_tensor(tag, device='cuda')
        qcode = None
        if int(a.get('code_sum', -1)) >= 0 and n:
            from ..landmarks.shape_code import codes_torch
            qcode = codes_torch(points, np.asarray(lm.xyz, np.float64), int(a.get('banks', 36)),
                                kernel=bool(a.get('kernel', False)))
        self.backend.query_attr = (qtag, qcode)
        torch.cuda.synchronize()
        timing['attr_codes_s'] = time.perf_counter() - t0

    def load_map(self, workdir) -> None:
        import torch
        from ..gpu.backend import DECISIONS, Backend, make_lookup
        g = self.params['gpu']
        if self.triple:
            self._load_map_tri(Path(workdir))
            return
        if g['decision'] not in (*DECISIONS, 'vote'):
            raise ValueError(f"unknown decision {g['decision']!r}; known: {sorted(DECISIONS) + ['vote']}")
        self.lmap = LandmarkMap.load(workdir / 'landmarks.npz')
        if g['gpu_memory_gb']:          # shared GPU: the caching allocator stays below this
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, g['gpu_memory_gb'] / total))
        if g['map'] == 'engine':
            from ..core.types import EngineConfig
            xm, tuples, hashes = engine_map(workdir, EngineConfig(), self._map_select())
            if xm.shape != self.lmap.xyz.shape or not np.array_equal(xm, self.lmap.xyz):
                raise ValueError('the engine cache holds other map objects than landmarks.npz')
        elif self.map_select:
            raise ValueError('map_select (quads) needs gpu.map = "engine"')
        elif g['map'] == 'ours':
            z = np.load(workdir / 'index.npz')
            tuples, hashes = z['tuples'], z['hashes']
        else:
            raise ValueError(f"unknown gpu.map {g['map']!r}")
        if g['lookup'].startswith('inplace'):
            if g['decision'] != 'vote':
                raise ValueError('the in-place lookup is for the vote decision')
            from types import SimpleNamespace
            from ..gpu.lookup_inplace import InplaceGrid, parse_spec
            opt = parse_spec(g['lookup'])
            fmt = opt.get('fmt', 'f32')
            # without stored descriptors the lookup recomputes them from the map objects: one GPU copy of the objects,
            # shared with the back-end
            xm_gpu = torch.as_tensor(np.asarray(self.lmap.xyz, np.float64), device='cuda').contiguous() \
                if fmt == 'none' else None
            idx = opt.get('idx', 32)
            if idx not in (16, 32):
                raise ValueError('idx must be 32 or 16')
            if idx == 16 and not g['compact']:
                raise ValueError('8-byte map quads (idx=16) need gpu.compact')
            # 8-byte map quads (compact pipeline only; the 16-byte form above 2^25 objects)
            objorder = object_order(self.lmap) if idx == 16 else None
            if LAYOUT_FILES and fmt == 'none' and not opt.get('sub') and g['map'] == 'engine':
                from ..core.types import EngineConfig
                cache = engine_cache_file(workdir, EngineConfig(), self._map_select())
                lookup = InplaceGrid.from_cache(cache, self.cfg.hash_radius, xm=xm_gpu, objorder=objorder)
            else:
                lookup = InplaceGrid(hashes, self.cfg.hash_radius, tuples=tuples, xm=xm_gpu,
                                     sub=opt.get('sub', False), fmt=fmt, step=opt.get('step'), device='cuda')
                if objorder is not None:
                    lookup.pack(objorder)
            # the back-end reads the map tuples (and objects) of the lookup, in its layout (a candidate's row indexes
            # them directly); no second copy
            self.index = SimpleNamespace(xy=self.lmap.xyz, descriptor=self.desc, tuples=None, hashes=None)
            del tuples, hashes, xm_gpu
        else:
            feats = self._features(self.lmap.features, len(self.lmap))
            # no k-d tree over the descriptors: the lookup runs in the GPU hash grid
            self.index = SpatialIndex(self.lmap.xyz, feats, self.desc, 'geometry', tuples, hashes,
                                      None, cKDTree(self.lmap.xyz))
            lookup = None if g['lookup'] == 'grid' else make_lookup(g['lookup'], self.index.hashes, self.cfg.hash_radius)
        if g['compact'] and not g['lookup'].startswith('inplace'):
            raise ValueError('gpu.compact needs the in-place lookup')
        vote = self.params.get('vote')
        take = (vote['query_take'] or self.params['tuple_take']) if vote else self.params['tuple_take']
        self.backend = Backend(self.index, self.cfg, cap=self.params['query_cap'], take=take, fused=g['fused'],
                               lookup=lookup, count_local=self.count_local, count_center=self.count_center)
        self.backend.tag_weight = self.tag_weight
        self.decide = DECISIONS.get(g['decision'])
        if g['live_extraction']:
            from ..landmarks.base import make_extractor
            self.live = make_extractor('objects_gpu', **self.params['landmark_params'])
        # warm-up (kernel compilation, allocator) on map objects around the first one, so that the first
        # query's time is not inflated
        xy = self.index.xy
        local = warmup_objects(xy)
        if vote:
            self.run_backend(local)
        else:
            self.backend.run(local, top=g['top'])
        self._warm_live()
        self._prepare_accept(Path(workdir))
        if self.vote3d is not None:     # compile the decision's kernels before the first query
            self._decide(self.run_backend(local), local)
        torch.cuda.empty_cache()        # the load-time scratch back to the shared GPU (no effect on any answer)

    def run_backend(self, x: np.ndarray) -> dict:
        """Groups of one query by the vote decision (query objects in): the back-end of the configured variant."""
        g = self.params['gpu']
        if self.triple:
            views = getattr(self, 'query_views', None)    # rolling-window vote (off by default; set per query)
            if views is not None:
                if not g['compact']:
                    raise ValueError('query views need the compact triple pipeline (gpu.compact)')
                return self.backend.run_compact(x, views=views)
            return self.backend.run_compact(x) if g['compact'] else self.backend.run(x)
        if self.vote3d is not None:
            from ..gpu.vote3d import run_vote_v3
            return run_vote_v3(self.backend, x, self.params['vote'], self.vote3d)
        if g['compact']:
            return self.backend.run_vote_compact(x, self.params['vote'])
        return self.backend.run_vote(x, self.params['vote'])

    def _prepare_accept(self, workdir: Path) -> None:
        """Decision without a line: the chance table of the map (core/decision.chance_table, cached next to the
        kernel outputs) and the number of map views (one per map keyframe that saw objects, as ours_engine)."""
        if self.params['gpu']['accept'] != 'nfa':
            return
        from ..boreas.paths import work_root
        from ..core.decision import chance_table
        from .ours_engine import n_boreas_views
        radius = float(self.ecfg.count_radius) if self.triple else float(self.cfg.verification_radius)
        self.n_views = n_boreas_views(self.lmap)
        six = self.vote3d is not None and self.vote3d.decision6      # 6-DoF chance table (variant, gpu/vote3d.py)
        cache = work_root() / 'demos' / 'scale' / 'kernels' / 'chance' / \
            f'{workdir.parent.name}-{workdir.name}-r{radius}{"-6dof" if six else ""}.npz'
        if cache.exists():
            z = np.load(cache)
            self.chance = dict(key=z['key'], p=z['p'], cell=float(z['cell']), origin=z['origin'],
                               default=float(z['default']))
        elif six:
            from ..core.decision import chance_table_6dof
            self.chance = chance_table_6dof(self.lmap.xyz, radius)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **self.chance)
        else:
            self.chance = chance_table(self.lmap.xyz, radius)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **self.chance)

    def _decide(self, res: dict, x: np.ndarray):
        """(best group or None, score, details) by the configured acceptance rule."""
        if self.params['gpu']['accept'] == 'line':
            best, score = decide(res, self.params['vote'])
            return best, score, {}
        from ..core.decision import NFA_SHIFTS, chance_at, decide_nfa
        if not res.get('groups'):
            return None, -np.inf, {}
        n = len(x)
        top = int(np.lexsort((-res['votes'], -res['count']))[0])
        p = chance_at(self.chance, res['t'][top])
        shc = None
        if self.params['gpu']['nfa_local'] and res['count'][top] > 0 and self.vote3d is not None \
                and self.vote3d.decision6:                               # 6-DoF form: shifts in 3D (variant)
            from ..core.decision import NFA_SHIFTS_3D
            from ..gpu.vote3d import shift_counts3
            shc = shift_counts3(res['R_pool'][top], res['t_pool'][top], NFA_SHIFTS_3D,
                                self.backend.upload(np.asarray(x, np.float64)), self.backend._vote_grid)
        elif self.params['gpu']['nfa_local'] and res['count'][top] > 0:     # as the engine: the pooled pose
            shc = self._shift_counts(res['R_pool'][top], res['t_pool'][top], NFA_SHIFTS, x)
        best, score, det = decide_nfa(res['count'], res['votes'], res['t'], n, int(res['fits']), p, None,
                                      min_tests=self.n_views, shift_counts=shc)
        det['chance_p'] = p
        return best, score, det

    def _levels_first(self, x):
        """Hash levels (``engine.extra['levels']``, core/levels.py): the level-2 groups of the query, decided by the
        configured rule. Returns ((res, best, score, details) if level 2 answers or the mode is 'alone', else None;
        the level-2 result with its numbers under 'levels')."""
        mode = self.levels.lv['mode']
        if mode == 'objcheck':                         # level 1; its ratio test may pass on the object counts
            r1 = self.run_backend(x)
            best, score, det = self._decide(r1, x)
            oc = np.zeros(0, np.int64)
            ocf = -1
            if best is None and det.get('bound_ok') and r1.get('groups'):
                oc = self.levels.object_counts(x, list(zip(r1['R_pool'], r1['t_pool'])))
                top = int(det['top'])
                far = np.linalg.norm(r1['t'][:, :2] - r1['t'][top, :2], axis=1) > 5.0
                ocf = int(oc[far].max()) if far.any() else 0
                if oc[top] > 0 and oc[top] >= 3.0 * max(ocf, 1):
                    best = top
            r1['levels'] = dict(level2_answered=int(best is not None and not det.get('ratio_ok')),
                                level2_examined=int(len(oc) > 0),
                                level2_objcount_top=int(oc[int(det['top'])]) if len(oc) else -1,
                                level2_objcount_far=ocf)
            return (r1, best, score, det), r1
        r2 = self.levels.run(x, self.backend.objects)
        if mode == 'merged':                           # level 2 and level 1, one decision over all their groups
            from ..core.levels import merge_groups
            r1 = self.run_backend(x)
            res = merge_groups(r2, r1)
            best, score, det = self._decide(res, x)
            res['timing'] = {**r1.get('timing', {}), **r2.get('timing', {})}
            r2['levels'] = dict(level2_candidates=int(r2.get('candidates', 0)),
                                level2_filtered=int(r2.get('level2_filtered', 0)), level2_fits=int(r2.get('fits', 0)),
                                level2_groups=int(r2.get('groups', 0)),
                                level2_answered=int(best is not None and best < int(r2.get('groups', 0) or 0)))
            return (res, best, score, det), r2
        best, score, det = self._decide(r2, x)
        r2['levels'] = dict(level2_candidates=int(r2.get('candidates', 0)), level2_filtered=int(r2.get('level2_filtered', 0)),
                            level2_fits=int(r2.get('fits', 0)), level2_groups=int(r2.get('groups', 0)),
                            level2_objects=int(r2.get('level2_objects', 0)), level2_answered=int(best is not None))
        if best is not None or self.levels.lv['mode'] == 'alone':
            return (r2, best, score, det), r2
        return None, r2

    def _shift_counts(self, R, t, shifts, x) -> np.ndarray:
        """Counts of the local term: the query at the pose (R, t + shift) for every shift (kernels_tri.shift_counts)."""
        from ..gpu.kernels_tri import shift_counts
        grid = self.backend.objects if self.triple else self.backend._vote_grid
        return shift_counts(R, t, shifts, self.backend.upload(np.asarray(x, np.float64)), grid)

    def _mem_begin(self) -> None:
        import torch
        torch.cuda.reset_peak_memory_stats()

    def _mem_end(self, res: dict) -> dict:
        """Memory, not time (columns t_gpu_peak_mb, t_gpu_resident_mb, as ours_engine): working memory = peak - resident."""
        import torch
        # one call of the raw statistics (the same numbers as max_memory_allocated / memory_allocated, which each
        # flatten the whole nested dictionary; docs/runtime_engine.md)
        a = torch.cuda.memory.memory_stats_as_nested_dict().get('allocated_bytes', {}).get('all', {})
        return {'gpu_peak_mb': a.get('peak', 0) / 2 ** 20, 'gpu_resident_mb': a.get('current', 0) / 2 ** 20}

    def _warm_live(self) -> None:
        if self.live is not None:
            rng = np.random.default_rng(0)
            pts = rng.uniform(-40, 40, (20000, 3)).astype(np.float32)
            self.live.extract(Frame('warm-up', pts, np.zeros(len(pts), np.float32), np.zeros(len(pts), np.uint8),
                                    np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4)))

    def _load_map_tri(self, workdir: Path) -> None:
        """Triples: map objects and map triples of ``ours_engine`` (its cache), kernels of ``backend_tri``."""
        import torch
        from ..gpu.backend_tri import TripleBackend
        g = self.params['gpu']
        if g['gpu_memory_gb']:
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, g['gpu_memory_gb'] / total))
        self.lmap = LandmarkMap.load(workdir / 'landmarks.npz')
        xm, tuples, hashes = engine_map(workdir, self.ecfg, self._map_select())
        if xm.shape != self.lmap.xyz.shape or not np.array_equal(xm, self.lmap.xyz):
            raise ValueError('the engine cache holds other map objects than landmarks.npz')
        lookup = None
        if g['lookup'] != 'grid':
            from ..gpu.lookup_inplace import parse_spec
            lookup = parse_spec(g['lookup'])
            if lookup.get('idx') == 16:                # objects in the order of the first map keyframe that saw them
                lookup['objorder'] = object_order(self.lmap)
            if LAYOUT_FILES:                           # the layout file of the engine cache (gpu/layout_cache.py)
                lookup['cache'] = engine_cache_file(workdir, self.ecfg, self._map_select())
        self.backend = TripleBackend(xm, tuples, hashes, self.ecfg, lookup=lookup, count_local=self.count_local,
                                     count_center=self.count_center)
        self.backend.tag_weight = self.tag_weight
        if self.member_cap is not None:
            self.backend.member_cap = self.member_cap
        self.backend.regroup_f32 = self.regroup_f32
        self.backend.fit_once = self.fit_once
        self.backend.views_one_wait = self.views_one_wait
        if self.attr_filter is not None:
            if not g['compact']:
                raise ValueError('attr_filter needs the compact pipeline (gpu.compact)')
            a = self.attr_filter
            mcode = None
            if int(a.get('code_sum', -1)) >= 0:
                mcode = np.load(a['map_codes'])['code']
            mtag = np.zeros(len(xm), np.int8) if self.lmap.tag is None else self.lmap.tag
            self.backend.set_attr(mtag, mcode, a)
        del tuples, hashes
        self.levels = None
        if self.ecfg.extra.get('levels'):              # hash levels (core/levels.py, 2026-11-24; off when absent)
            from ..core.levels import LevelBackend
            from .ours_engine import boreas_views
            self.levels = LevelBackend(xm, self.ecfg, self.ecfg.extra['levels'], views=boreas_views(self.lmap))
        if g['live_extraction']:
            from ..landmarks.base import make_extractor
            self.live = make_extractor('objects_gpu', **self.params['landmark_params'])
        self._load_live()
        self.backend.warmup(compact=bool(g['compact']))
        if self.levels is not None and self.levels.lv['mode'] != 'objcheck':
            self.levels.run(warmup_objects(np.asarray(xm), 500), self.backend.objects)
        self._warm_live()
        self._prepare_accept(workdir)
        self._load_lmrule(workdir)
        torch.cuda.empty_cache()        # the load-time scratch back to the shared GPU (no effect on any answer)

    def _load_live(self) -> None:
        """The extractor of the option ``live_frontend`` (also used by ``ours_cpu``)."""
        if self.live_frontend is not None:
            from ..landmarks.base import make_extractor
            spec = dict(self.live_frontend)
            self.live = make_extractor(spec.pop('kind'), **spec)

    def set_map_statistics(self, single=None, earlier=None) -> None:
        """The map statistics of the decision (``map_statistics.MapStatistics``) for the single scan and for the query
        with earlier scans; None keeps the mode without a decision."""
        self.map_stats = {'single': single, 'earlier': earlier}

    def _load_map_statistics(self, workdir: Path) -> None:
        from ..core.map_statistics import MapStatistics
        self.map_stats = {m: (MapStatistics.load(workdir / f) if (workdir / f).exists() else None)
                          for m, f in MapStatistics.FILES.items()}

    def _decision(self, debug: dict) -> dict | None:
        """The decision of the final design on one query (``MapStatistics.decide``): S, G, Fc >= -log10 eps, with
        the statistics of the query's mode; None without statistics or without the count check."""
        from ..core.map_statistics import engine_values
        mode = getattr(self, '_decision_mode', None) or ('earlier' if getattr(self, 'query_views', None) else 'single')
        st = self.map_stats.get(mode)
        if st is None or self.lmrule is None:
            return None
        d = st.decide(*engine_values(debug.get('lm_score'), debug.get('lm_pick'), debug.get('lm_margin'),
                                     debug.get('lm_obj')))
        d['mode'] = mode
        return d

    def _load_lmrule(self, workdir: Path) -> None:
        """The map grid of the option ``lmrule`` (also used by ``ours_cpu``)."""
        self._load_map_statistics(workdir)
        if self.lmrule is not None:
            from ..core.lmrules import load_lookalike, reach
            from ..gpu.lmrule_kernels import LmGrid
            if self.lmrule['rule'] == 'lookalike':
                self.look = load_lookalike(workdir, self.lmrule['lookalike_file'])
            self.lmgrid = LmGrid(self.lmap.xyz, self.lmap.tag, reach(self.lmrule, self.look),
                                 self.lmrule['density_radius'])

    def _decide_lm(self, res: dict, x: np.ndarray, lm):
        """Decision of the option ``lmrule`` on the top groups (core/lmrules.py): (best group or None, margin, details)."""
        from ..core import lmrules as LR
        from ..core.decision import chance_at
        o = self.lmrule
        order = np.lexsort((-res['votes'], -res['count']))[:o['top']]
        R, t = res['R'][order], res['t'][order]
        qt = np.zeros(len(x), np.int32) if getattr(lm, 'tag', None) is None else np.asarray(lm.tag, np.int32)
        if self.lm_counts and o['rule'] == 'test2':      # option: the counts only (the same decision)
            data = self.lmgrid.assign(LR.poses(R, t, True), x, qt, two_d=False, count_radius=o['radius'])
        else:
            dat = self.lmgrid.assign(LR.poses(R, t, o['rule'] == 'test2'), x, qt, two_d=LR.needs_2d(o))
            data = [{k: v[p] for k, v in dat.items()} for p in range(len(dat['d3']))]
        H = max(int(res.get('fits', 0)), int(self.n_views or 0))
        logH = LR.log_h(int(res['count'][order[0]]), len(x), float(chance_at(self.chance, res['t'][order[0]])), H)
        cells = LR.cell_keys(x, o['cells']) if o['cells'] else None
        i, M, det = LR.decide(o, t, data, qt, logH, self.look, cells)
        if o['rule'] == 'test2':     # object-only excess count per candidate (third test F, docs/map_null.md 17)
            det['obj'] = LR.object_excess(data, qt, len(order), o['radius']).tolist()
        return (None if i is None else int(order[i])), M, dict(det, lm_margin=M, lm_order=order.tolist(), lm_t=t)

    def localize_scans(self, uid: str, scans, T=None, R=None) -> Estimate:
        """``localize`` from the scans of a window (float32, de-skewed), their poses T_{k <- j} and the levelling
        rotation R, with the GPU front-end of ``live_frontend`` (join and levelling on the GPU). The answer is the pose
        of the levelled query frame."""
        if self.live_frontend is None:
            raise ValueError('localize_scans needs live_frontend')
        t0 = time.perf_counter()
        self._frame_uid = uid
        lm = self.live.extract_scans(scans, T, R)
        front = time.perf_counter() - t0
        return self._localize_vote(lm.xyz.astype(np.float64), lm, {'frontend_s': front, 'frontend_wall_s': front})

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        self._frame_uid = frame.uid             # the rotation of the rotation test (vote3d.rotate_seed) depends on it
        if self.live is not None:
            lm = self.live.extract(frame)
            front_wall = time.perf_counter() - t0
            timing = {'frontend_s': front_wall, 'frontend_wall_s': front_wall}
        else:
            lm = self.extract(frame)
            front_wall = time.perf_counter() - t0
            timing = {'frontend_s': lm.extract_s, 'frontend_wall_s': front_wall}
        if self.triple:                     # the engine's own minimum (extra.min_landmarks) applies
            if self.attr_filter is not None:
                self._set_query_attr(frame.points, lm, timing)
            return self._localize_vote(lm.xyz.astype(np.float64), lm, timing)
        if len(lm) < self.desc.points + self.cfg.min_extra:
            return Estimate(None, -np.inf, timing, {'text': f'{len(lm)} landmarks'})
        x = lm.xyz.astype(np.float64)
        if self.params['gpu']['decision'] == 'vote':
            return self._localize_vote(x, lm, timing)
        g = self.params['gpu']
        t1 = time.perf_counter()
        batch = self.backend.run(x, top=g['top'], votes=g['votes'])
        t2 = time.perf_counter()
        verifier = _RecordingVerifier(self.index, x, self.cfg, density=self.params['density'],
                                      p_hit=self.params['p_hit'], refit=self.params['refit'],
                                      polish=self.params['polish'])
        pred, tried = self.decide(batch, verifier, self.cfg, g['top'])
        t3 = time.perf_counter()
        timing.update(batch.times)
        timing.update(accept_s=t3 - t2, backend_s=t3 - t1)
        stats = {**batch.counters(), 'tried': tried}
        if batch.votes is not None and len(batch.votes['top_sizes']):
            stats['vote_top'] = int(batch.votes['top_sizes'][0])
        debug = {'q_landmarks': lm.xyz, 'text': ' '.join(f'{k}={v}' for k, v in stats.items())}
        if pred is None:
            return Estimate(None, -np.inf, timing, debug)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = pred['rotation'], pred['translation']
        d, nn = self.index.map_tree.query(x @ T[:3, :3].T + T[:3, 3])
        inl = d <= self.cfg.verification_radius
        debug.update(q_inlier=inl, matches=np.c_[np.flatnonzero(inl), nn[inl]],
                     tuple_q=verifier.winner[0], tuple_m=verifier.winner[1],
                     text=debug['text'] + f" inliers={pred['inliers']} score={pred['score']:.1f}")
        return Estimate(T, float(pred['score']), timing, debug)

    def _localize_vote(self, x, lm, timing) -> Estimate:
        """Vote-first decision; the outputs of ``ours_vote.localize`` (with ``scale_anytime``: the anytime loop)."""
        if self.triple and getattr(self.backend, 'opt', None) is not None and (
                self.backend.opt.get('probe_keep') is not None or self.backend.opt.get('scale_stats') or
                self.backend.opt.get('drop_tag') is not None or self.backend.opt.get('query_select')):
            import torch
            tag = getattr(lm, 'tag', None)
            self.backend.lm_tag = None if tag is None else torch.as_tensor(np.asarray(tag, np.int64), device='cuda')
        if self.anytime is None:
            return self._localize_vote_once(x, lm, timing)
        a = self.anytime
        sums, steps, est = {}, 0, None
        keys = ('probe_budget', 'test_radius', 'cell_cap', 'cell_skip', 'bucket_budget')
        saved = {k: self.backend.opt.get(k) for k in keys}
        for b in a['budgets']:
            if isinstance(b, dict):                 # a step with its own options (two-pass radius form)
                for k in keys:
                    self.backend.opt[k] = b.get(k)
            else:
                self.backend.opt['probe_budget'] = None if b is None or b <= 0 else int(b)
            est = self._localize_vote_once(x, lm, dict(timing))
            steps += 1
            for k, v in est.timing.items():
                if np.isscalar(v) and k not in timing:
                    sums[k] = sums.get(k, 0.0) + float(v)
            d = est.debug
            if self.lmrule is not None and 'lm_score' in d:
                sc = np.asarray(d['lm_score'])
                done = bool(sc[int(d['lm_pick'])] >= a.get('theta', -np.inf) and
                            float(d['lm_margin']) >= a.get('delta', -np.inf))
            else:
                done = est.T_map_lidar is not None
            if done:
                break
        self.backend.opt.update(saved)
        est.timing.update(sums)
        est.debug['anytime_steps'] = np.array(steps)
        est.debug['text'] = est.debug.get('text', '') + f' anytime_steps={steps}'
        return est

    def _localize_vote_once(self, x, lm, timing) -> Estimate:
        """Vote-first decision; the outputs of ``ours_vote.localize``."""
        self._mem_begin()
        Q = None
        if self.vote3d is not None and (self.vote3d.rotate_seed is not None or self.vote3d.rotate_tilt_deg is not None):
            # rotation test (evaluation of the upright-free voting): the query objects turned by a rotation uniform in
            # SO(3) (or by a fixed pitch about the sensor's y axis) about the sensor origin after the extraction; the
            # answer is turned back (R = R' Q, t unchanged)
            from ..gpu.vote3d_config import query_rotation
            if self.vote3d.rotate_seed is not None:
                Q = query_rotation(self.vote3d.rotate_seed, self._frame_uid)
            else:
                from scipy.spatial.transform import Rotation
                Q = Rotation.from_euler('y', float(self.vote3d.rotate_tilt_deg), degrees=True).as_matrix()
            x = np.ascontiguousarray(x @ Q.T)
        self._set_query_tag(lm)
        t1 = time.perf_counter()
        first = r2 = None
        if getattr(self, 'levels', None) is not None:  # hash levels (off when absent): level 2 first
            first, r2 = self._levels_first(x)
        if first is not None:
            res, best, score, det = first
        else:
            res = self.run_backend(x)
            if r2 is not None:                         # level 1 after level 2: the level-2 fits are tests too
                res['fits'] = int(res.get('fits', 0)) + int(r2.get('fits', 0))
            self.backend.query_tag = None
            t_d = time.perf_counter()
            if self.lmrule_only and self.lmrule is not None:
                best, score, det = None, -np.inf, {}  # option: the rule below decides alone
            else:
                best, score, det = self._decide(res, x)
            timing['vote_decide_s'] = time.perf_counter() - t_d
        self.backend.query_tag = None
        self.backend.query_attr = None
        if r2 is not None:
            timing.update(r2.get('timing', {}))
            timing.update({k: float(v) for k, v in r2['levels'].items()})
        if self.lmrule is not None:
            t_lm = time.perf_counter()
            best, score, lm_det = self._decide_lm(res, x, lm) if res.get('groups') else (None, -np.inf, {})
            timing['lmrule_s'] = time.perf_counter() - t_lm
        if Q is not None and res.get('groups'):
            res['R'], res['R_pool'] = res['R'] @ Q, res['R_pool'] @ Q
        timing.update(res.get('timing', {}))
        timing['backend_s'] = time.perf_counter() - t1
        timing.update(self._mem_end(res))
        stats = {k: int(res[k]) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups')}
        # members of the groups (compact pipelines; triples: largest of the two stages), repeated query
        stats.update({k: int(res[k]) for k in ('members', 'repeated') if k in res})
        from ..gpu.backend_tri import SCALE_STATS
        stats.update({k: int(res[k]) for k in SCALE_STATS if k in res})
        stats.update({k: int(res[k]) for k in ('members_gated', 'candidates_kept') if k in res})
        debug = {'q_landmarks': lm.xyz, 'text': ' '.join(f'{k}={v}' for k, v in stats.items())}
        if Q is not None:
            debug['rot_Q'] = Q
        if res.get('groups'):
            debug['text'] += f" count={int(res['count'].max())} votes={int(res['votes'][0])}"
        # the groups as ours_engine stores them (decision order: highest count, ties by votes, the accepted one
        # first), so that decisions can be applied offline; vote_total = candidate poses that voted (the fits)
        debug.update(n=np.array(len(x)), vote_total=np.array(int(res.get('fits', 0))), best_group=np.array(0),
                     accepted=np.array(best is not None))
        if self.lmrule is not None and lm_det:
            debug.update(lm_margin=np.array(lm_det['lm_margin']), lm_score=np.array(lm_det['score']),
                         lm_pick=np.array(lm_det['pick']), lm_order=np.array(lm_det['lm_order']),
                         lm_t=np.asarray(lm_det['lm_t']))
            if 'obj' in lm_det:
                debug['lm_obj'] = np.array(lm_det['obj'])
        if det:
            debug.update(chance_p=np.array(det['chance_p']), log10_nfa=np.array(det['log10_nfa']),
                         count_far=np.array(det['count_far']))
            if 'log10_local' in det:
                debug.update(log10_local=np.array(det['log10_local']), shift_max=np.array(det['shift_max']))
        if res.get('groups'):
            order = np.lexsort((-res['votes'], -res['count']))
            if best is not None:
                order = np.r_[best, order[order != best]]
            debug.update(group_t_cm=np.round(res['t'][order] * 100).astype(np.int64),
                         group_yaw=np.arctan2(res['R'][order, 1, 0], res['R'][order, 0, 0]),
                         group_count=res['count'][order], group_votes=np.asarray(res['votes'][order], float),
                         group_t=res['t'][order])
        dec = self._decision(debug)
        if dec is not None:
            debug['decision'] = dec
            debug['text'] += f" answer={dec['answer']} S={dec['S']:.2f} G={dec['G']:.2f} Fc={dec['Fc']:.2f}"
        if best is None:
            return Estimate(None, -np.inf, timing, debug)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = res['R'][best], res['t'][best]
        sel = res['match_pose'] == best
        inl = np.zeros(len(x), bool)
        inl[res['match_q'][sel]] = True
        debug.update(q_inlier=inl, matches=np.c_[res['match_q'][sel], res['match_m'][sel]],
                     text=debug['text'] + f" group={best} inliers={int(res['count'][best])} score={score:.1f}")
        if dec is not None:
            # the decision of the final design: an answer (pose, score min(S, G, Fc)) or a refusal (no pose; the
            # hypothesis pose and the scores stay in debug for precision-recall sweeps)
            if not dec['answer']:
                debug['hypothesis_T'] = T
                return Estimate(None, -np.inf, timing, debug)
            return Estimate(T, dec['score'], timing, debug)
        return Estimate(T, score, timing, debug)

    # ---- earlier scans and the union rule (2026-12-30: in the engine, was scripts/lidar_benchmarks/lc.Accum) ---------
    def _extract_frame(self, frame: Frame):
        return self.live.extract(frame) if self.live is not None else self.extract(frame)

    def localize_earlier(self, frame: Frame, earlier=(), lm_query=None) -> Estimate:
        """The query with earlier scans: the landmarks of ``frame`` joined with those of the earlier scans
        ``earlier`` = [(Frame, T_query_earlier (4, 4)), ...] newest first (moved into the query frame by the
        odometry; the caller picks them, e.g. one per WINDOW_STEP m of path back to WINDOW_LENGTH,
        ``map_statistics.window_keyframes``); of an earlier scan its objects and its WINDOW_CORNERS strongest corners;
        older scans are dropped once the query would exceed WINDOW_MAX landmarks. Decided with the statistics of the
        mode 'earlier' (when loaded), also when no earlier scan is given or kept (the query is then the scan alone,
        as the rows of the evaluation with earlier scans)."""
        from ..core.map_statistics import WINDOW_CORNERS, WINDOW_MAX
        from ..landmarks.base import Landmarks
        t0 = time.perf_counter()
        self._frame_uid = frame.uid
        parts = [self._extract_frame(frame) if lm_query is None else lm_query]
        for fr, T in earlier:
            lj = self._extract_frame(fr)
            k = np.arange(len(lj))
            if lj.tag is not None:
                c = k[lj.tag == 1]
                c = c[np.argsort(-np.asarray(lj.saliency)[c], kind='stable')[:WINDOW_CORNERS]]
                k = np.sort(np.r_[k[lj.tag != 1], c])
            if sum(len(q) for q in parts) + len(k) > WINDOW_MAX:
                break
            T = np.asarray(T, float)
            parts.append(Landmarks((np.asarray(lj.xyz, float)[k] @ T[:3, :3].T + T[:3, 3]).astype(np.float32),
                                   np.asarray(lj.saliency)[k], np.asarray(lj.size)[k], {}, lj.kind, 0.0,
                                   None if lj.tag is None else np.asarray(lj.tag)[k]))
        parts = [q for q in parts if len(q)]
        front = time.perf_counter() - t0
        timing = {'frontend_s': front, 'frontend_wall_s': front}
        if not parts:
            return Estimate(None, -np.inf, timing, {'text': '0 landmarks'})
        p0 = parts[0]
        tag = None if p0.tag is None else np.concatenate([q.tag for q in parts])
        lm = Landmarks(np.concatenate([q.xyz for q in parts]), np.concatenate([q.saliency for q in parts]),
                       np.concatenate([q.size for q in parts]), {}, p0.kind, 0.0, tag)
        ends = np.cumsum([len(q) for q in parts])
        views = [(int(e - len(q)), int(e)) for q, e in zip(parts, ends)]
        self.query_views = views if len(views) > 1 else None
        self._decision_mode = 'earlier'
        try:
            est = self._localize_vote(lm.xyz.astype(np.float64), lm, timing)
        finally:
            self.query_views = self._decision_mode = None
        est.debug['views'] = np.array(len(views))
        return est

    def localize_union(self, frame: Frame, earlier=()) -> Estimate:
        """The union rule of the final design (docs/proof/final_calibrated.md): the single scan first; the query with
        earlier scans (``localize_earlier``, decided with the statistics of earlier scans even when ``earlier`` is
        empty, as the evaluation rows) only where the single scan gives no answer. Needs the statistics of both
        modes. ``debug['union']`` = 'single', 'earlier' or None (no answer); ``debug['decision_single']`` and
        ``debug['decision_earlier']`` (when run) keep both decisions."""
        from ..core.map_statistics import union_decision
        if self.map_stats.get('single') is None or self.map_stats.get('earlier') is None:
            raise ValueError('localize_union needs the map statistics of the single scan and of earlier scans')
        e1 = self.localize(frame)
        d1 = e1.debug.get('decision') or self._decision({})
        e2, d2 = None, None
        if not d1['answer']:                           # as the evaluation rows: also without earlier scans
            lm = self._extract_frame(frame)
            e2 = self.localize_earlier(frame, earlier, lm_query=lm)
            d2 = e2.debug.get('decision')
        mode, _ = union_decision(d1, d2)
        est = e2 if mode == 'earlier' else e1
        est.debug['union'] = mode
        est.debug['decision_single'] = d1
        if d2 is not None:
            est.debug['decision_earlier'] = d2
        return est
