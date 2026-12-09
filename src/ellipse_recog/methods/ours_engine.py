"""``ours_engine``: the shared matching engine (``core/engine.py``) on the Boreas LiDAR objects.

Same map folder and cached objects as ``ours`` / ``ours_vote`` (``map_registry_name = 'ours'``, same map
key). The map ``LandmarkSet`` holds the merged map objects with one view per map keyframe (the merged
objects that keyframe saw); the engine forms its tuples from these views itself (the same 1,896,835 tuples
as ``index.npz``, checked by ``scripts/core/engine_map_check.py``). Every matching and decision step is
in the engine; this file only turns a scan into a ``LandmarkSet`` and the engine ``Result`` into an
``Estimate``. The engine values come from ``[methods.<name>.engine]`` (``EngineConfig`` fields; new
options in ``[methods.<name>.engine.extra]``); the defaults are the frozen values of ``ours_vote``.

The engine with its map tuples is cached in ``<work>/demos/boreas/engine/`` (key: map folder and the
tuple fields of the configuration), so a second run does not rebuild the tuples.

``map_select`` (scale plan S4, off by default): a stop list on the map tuples, ``{rule, drop[, cell]}`` of
``core.tuples.select_map_tuples`` (or ``{rule = 'min_views', views}``: only tuples formed in at least that many
map views); it is part of the cache name (:func:`engine_cache_path`) only when set. ``weight`` in it (the tag weight
of ``ours_gpu.tag_weight``, docs/spires_e2e.md): map tuples with a tagged map object (``LandmarkMap.tag``) are that
many times as likely to be kept by ``cap_random``.

Debug payload (runner's ``debug/<method>/<uid>.npz``): the files of the multi-modal phase, plus map-frame
positions in integer centimetres (the runner stores floats as float16, 2 m steps at 2 km):
``q_x``, ``est_R``, ``est_t``, ``est_t_cm``, ``est_s``, ``accepted``, ``matches``, ``count``, ``n``,
``vote_t_cm`` (H, 3) int32, ``vote_yaw`` (H,), ``vote_R`` (H, 3, 3), ``vote_w`` (H,), ``vote_group`` (H,;
-1 = none), ``group_t_cm`` (G, 3), ``group_yaw``, ``group_count``, ``group_votes``, ``best_group`` (0: groups
are ranked best first), ``vote_cell``, ``text``. At most
``debug_votes`` candidates are written: all group members first, then an even sample of the others.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..api import Estimate, Frame, register
from ..core.engine import Engine, config_from_dict, config_to_dict, limit_gpu_memory, map_key
from ..core.types import LandmarkSet
from .ours import Ours


def boreas_views(lm) -> list[np.ndarray]:
    """One view per map keyframe: the merged objects it saw (rule of ``methods/ours.keyframe_index``)."""
    ok = lm.obs_owner >= 0
    kf, owner = lm.obs_kf[ok], lm.obs_owner[ok]
    order = np.argsort(kf, kind='stable')
    kf, owner = kf[order], owner[order]
    _, start = np.unique(kf, return_index=True)
    return [np.unique(v) for v in np.split(owner, start[1:])]


def n_boreas_views(lm) -> int:
    """``len(boreas_views(lm))`` without the views: the number of map keyframes that saw a merged object (memory: one
    keyframe count array instead of the sorted observation lists; equal value)."""
    kf = lm.obs_kf[lm.obs_owner >= 0]
    return int(np.count_nonzero(np.bincount(kf))) if len(kf) else 0


def engine_cache_path(workdir: Path, ecfg, map_select: dict | None = None) -> Path:
    """Cache file of the engine map tuples: ``<work>/demos/boreas/engine/<map folder>-<key>.npz``. The key is
    ``core.engine.map_key``; a map tuple selection (``map_select``, scale plan S4) is part of the key only when
    it is set, so the frozen cache names do not change. The kernel method (``ours_gpu.engine_map``) must use
    this function to read the same selected tuples."""
    workdir = Path(workdir)
    k = map_key(ecfg)
    if map_select:
        k = {**k, 'map_select': {kk: map_select[kk] for kk in sorted(map_select)}}
    key = hashlib.sha1(json.dumps(k, sort_keys=True).encode()).hexdigest()[:8]
    # the map folder name is the same for every map split; splits other than ``outbound`` (whose
    # cache files predate this rule) carry the split name
    split = workdir.parent.name
    stem = workdir.name if split == 'outbound' else f'{split}-{workdir.name}'
    return workdir.parent.parent.parent / 'demos' / 'boreas' / 'engine' / f'{stem}-{key}.npz'


def build_engine(workdir: Path, ecfg, map_select: dict | None = None, cache: bool = True, log=print,
                 gpu: bool = True) -> Engine | None:
    """The engine of the map in ``workdir``: loaded from its cache, or built (map tuples of the views, then the
    selection ``map_select`` if set) and saved there. A selection starts from the tuples of the cache without
    selection when that file exists (same tuples, no rebuild). ``gpu = False``: only write the cache file, on
    the processor (``Engine.save`` of an engine without GPU set-up), and return None."""
    from ..core.tuples import map_tuple_views, map_tuples, select_map_tuples
    from ..landmarks.map import LandmarkMap
    workdir = Path(workdir)
    path = engine_cache_path(workdir, ecfg, map_select)
    if cache and path.exists():
        return Engine.load(path, ecfg) if gpu else None
    if not gpu and not cache:
        raise ValueError('gpu = False only writes the cache')
    lm = LandmarkMap.load(workdir / 'landmarks.npz')
    if lm.obs_kf is None:
        raise RuntimeError('landmark map has no observation records; rebuild it')
    m = LandmarkSet(lm.xyz, views=boreas_views(lm), meta=dict(source=str(workdir)))
    if not map_select and gpu:
        engine = Engine(m, ecfg)
    elif not map_select:
        tuples, hashes = map_tuples(m.x, m.views, ecfg)
        engine = _cache_only(m, ecfg, tuples, hashes)
    else:
        full = engine_cache_path(workdir, ecfg)
        if full.exists():
            z = np.load(full, allow_pickle=False)
            if not np.array_equal(z['x'], lm.xyz):
                raise ValueError(f'{full} holds other map objects than {workdir}/landmarks.npz')
            tuples, hashes = z['tuples'], z['hashes']
        else:
            tuples, hashes = map_tuples(m.x, m.views, ecfg)
        nv = map_tuple_views(m.x, m.views, ecfg, tuples) if map_select.get('rule') == 'min_views' else None
        spec = dict(map_select)
        dtag = spec.pop('drop_tag', None)
        if dtag is not None:        # docs/wall_landmarks.md (W+, off by default): no map triple of tag ``dtag`` only
            tag = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag)
            keep = ~(tag[np.asarray(tuples, np.int64)] == int(dtag)).all(1)
            log(f'  map tuples of tag {dtag} only: {int((~keep).sum())} of {len(tuples)} removed')
            tuples, hashes = tuples[keep], hashes[keep]
            nv = None if nv is None else nv[keep]
        tagged = None
        if float(map_select.get('weight', 1.0)) != 1.0:     # tag weight (docs/spires_e2e.md): tuples with a tagged object
            tag = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag)
            tagged = (tag[np.asarray(tuples, np.int64)] > 0).any(1)
        rows, info = select_map_tuples(tuples, hashes, spec, ecfg.hash_radius, nv, tagged)
        log(f'  map tuple selection {map_select}: {info}')
        m.meta['map_select'] = info
        engine = (Engine(m, ecfg, tuples=tuples[rows], hashes=hashes[rows]) if gpu
                  else _cache_only(m, ecfg, tuples[rows], hashes[rows]))
    if cache:
        engine.save(path)
    return engine if gpu else None


def _cache_only(m, ecfg, tuples, hashes) -> Engine:
    """An engine object that holds only what ``Engine.save`` writes (map, configuration, tuples, descriptors;
    the same dtypes as ``Engine.__init__``), without the GPU set-up: to write a cache on the processor."""
    e = Engine.__new__(Engine)
    e.map, e.cfg = m, ecfg
    e.map_tuples = np.asarray(tuples, np.int64)
    e.map_hashes = np.asarray(hashes, np.float64)
    return e


@register('ours_engine')
class OursEngine(Ours):
    map_registry_name = 'ours'      # the map is the one of ``ours`` (same key, same folder)

    def __init__(self, engine: dict | None = None, gpu_memory_gb: float = 5.0, debug_votes: int = 20000,
                 cache: bool = True, map_select: dict | None = None, **params):
        super().__init__(**params)
        self.ecfg = config_from_dict(engine)
        self.params.update(engine=config_to_dict(self.ecfg), gpu_memory_gb=gpu_memory_gb, debug_votes=debug_votes,
                           cache=cache)
        if map_select:      # only when set, so that the stored parameters of the frozen methods stay the same
            from ..core.tuples import SELECT_RULES
            rule = map_select.get('rule')
            if rule not in SELECT_RULES or ('views' if rule == 'min_views' else 'drop') not in map_select:
                raise ValueError(f'map_select needs rule (one of {SELECT_RULES}) and drop (min_views: views)')
            self.params['map_select'] = dict(map_select)
        self.engine = None

    def load_map(self, workdir) -> None:
        if self.params['gpu_memory_gb']:
            limit_gpu_memory(self.params['gpu_memory_gb'])
        self.engine = build_engine(Path(workdir), self.ecfg, self.params.get('map_select'), self.params['cache'])
        self.engine.warmup()

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        lm = self.extract(frame)
        timing = {'frontend_s': lm.extract_s, 'frontend_wall_s': time.perf_counter() - t0}
        x = lm.xyz.astype(np.float64)
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        res = self.engine.localize(LandmarkSet(x))
        timing.update(res.timing)
        timing['backend_s'] = time.perf_counter() - t1
        if cuda:   # memory, not time: the runner stores every timing key (columns t_gpu_peak_mb, t_gpu_resident_mb)
            timing['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            timing['gpu_resident_mb'] = torch.cuda.memory_allocated() / 2 ** 20
        st = res.stats
        text = ' '.join(f'{k}={int(v)}' for k, v in st.items())
        if len(res.groups.get('count', [])):
            text += f" count={int(res.groups['count'][0])} votes={int(res.groups['votes'][0])}"
        if res.accepted:
            text += f' accepted score={res.score:.1f}'
        t2 = time.perf_counter()
        debug = self._debug(x, res, text)
        timing['debug_s'] = time.perf_counter() - t2     # included in the runner's back-end time
        if not res.accepted:
            return Estimate(None, -np.inf, timing, debug)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = res.R, res.t
        return Estimate(T, float(res.score), timing, debug)

    def _debug(self, x, res, text) -> dict:
        d = self.ecfg.dim
        out = dict(q_x=x, q_landmarks=x, text=text, accepted=np.array(res.accepted), count=np.array(res.count),
                   n=np.array(res.n), matches=res.matches if res.matches is not None else np.zeros((0, 2), int),
                   best_group=np.array(0), vote_cell=np.array(self.ecfg.vote_cell),
                   accept_line=np.array(self.ecfg.accept_count + self.ecfg.accept_slope * res.n))
        if res.accepted:
            out.update(est_R=res.R, est_t=res.t, est_t_cm=np.round(res.t * 100).astype(np.int64),
                       est_s=np.array(res.s))
            inl = np.zeros(len(x), bool)
            inl[res.matches[:, 0]] = True
            out['q_inlier'] = inl
        g = res.groups
        if len(g.get('count', [])):
            out.update(group_t_cm=np.round(g['t'] * 100).astype(np.int64),
                       group_yaw=np.arctan2(g['R'][:, 1, 0], g['R'][:, 0, 0]),
                       group_count=g['count'], group_votes=np.asarray(g['votes'], float), group_s=g['s'])
        v = res.votes
        if v:
            H = len(v['t'])
            cap = int(self.params['debug_votes'])
            member = np.flatnonzero(v['group'] >= 0)
            other = np.flatnonzero(v['group'] < 0)
            room = max(cap - len(member), 0)
            if len(other) > room:
                other = other[np.linspace(0, len(other) - 1, room).round().astype(int)] if room else other[:0]
            pick = np.sort(np.r_[member[:cap], other])
            out.update(vote_t_cm=np.round(v['t'][pick] * 100).astype(np.int32),
                       vote_yaw=np.arctan2(v['R'][pick, 1, 0], v['R'][pick, 0, 0]),
                       vote_w=v['weight'][pick], vote_group=v['group'][pick].astype(np.int16), vote_R=v['R'][pick],
                       vote_total=np.array(H))
            if d == 3:
                out['vote_t'] = v['t'][pick]
        return out
