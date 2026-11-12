"""Stand-in for ``core/engine.Engine`` until it exists: the unchanged ``VoteFirst`` of ``ours_vote``
behind the ``LandmarkSet`` / ``EngineConfig`` / ``Result`` contract of ``core/types.py``.

No matching logic of its own. It only (1) builds the map tuples per map view with the map rule of
``ours`` (``tuple_pool``, each landmark with every 3 of its 5 nearest; ``keyframe_index`` without the
LandmarkMap container), (2) maps the ``EngineConfig`` values onto ``SpatialConfig`` and ``VoteFirst``,
(3) applies ``decide`` of ``ours_vote``. Only ``dim = 3`` and ``vote_dof = 'planar'`` exist here (the
votes of ``VoteFirst`` are (x, y, yaw); the pooled fits are full 3D rigid fits). Replace by
``Engine(map, cfg)`` once ``core/engine.py`` is there.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from ellipse_recog.core.types import EngineConfig, LandmarkSet, Result  # noqa: E402
from ellipse_recog.methods.ours import _map_rule_pool, wide_pool  # noqa: E402
from ellipse_recog.tuplehash.descriptors import Descriptor  # noqa: E402
from ellipse_recog.tuplehash.index import SpatialConfig, SpatialIndex, tuple_pool  # noqa: E402


def spatial_config(cfg: EngineConfig) -> SpatialConfig:
    return SpatialConfig(noise=cfg.order_slack / 6.0, hash_radius=cfg.hash_radius, fit_radius=cfg.fit_radius,
                         verification_radius=cfg.count_radius, neighborhood_radius=cfg.neighborhood_radius,
                         min_span=cfg.min_span, max_span=cfg.max_span, min_extra=4, min_fraction=0.15)


def map_tuples(x: np.ndarray, views, desc: Descriptor, scfg: SpatialConfig, take: int):
    """Tuples of every view (map rule), hashed from the merged positions (as ``keyframe_index``)."""
    views = [np.arange(len(x))] if views is None else views
    pools = []
    for ids in views:
        ids = np.unique(np.asarray(ids, int))
        if len(ids) < desc.points:
            continue
        local = (tuple_pool(x[ids], np.zeros((len(ids), 1)), desc, scfg, 'geometry') if take == 5
                 else wide_pool(x[ids], desc, scfg, take))
        if len(local):
            pools.append(ids[local])
    if not pools:
        return np.empty((0, desc.points), int), np.empty((0, desc.width))
    pool = np.unique(np.sort(np.concatenate(pools), axis=1), axis=0)
    hs, ts = [], []
    for s in range(0, len(pool), 4096):
        tt = pool[s:s + 4096]
        h, order, valid = desc.canonical(x[tt])
        hs.append(h[valid])
        ts.append(np.take_along_axis(tt, order, axis=1)[valid])
    return np.concatenate(ts), np.concatenate(hs)


def cfg_cell(cfg: EngineConfig) -> float:
    return cfg.vote_cell


class VoteEngine:
    def __init__(self, map_: LandmarkSet, cfg: EngineConfig, gpu_memory_gb: float = 2.0):
        import torch
        from ellipse_recog.methods.ours_vote import VoteFirst
        if map_.dim != 3 or cfg.dim != 3 or cfg.vote_dof != 'planar':
            raise NotImplementedError('stand-in engine: dim 3 with planar votes only')
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_memory_gb / total))
        t0 = time.perf_counter()
        self.cfg, self.map = cfg, map_
        self.desc = Descriptor('frame', 3, 4)
        self.scfg = spatial_config(cfg)
        tuples, hashes = map_tuples(map_.x, map_.views, self.desc, self.scfg, cfg.take)
        self.index = SpatialIndex(map_.x, np.zeros((len(map_.x), 1)), self.desc, 'geometry', tuples, hashes,
                                  None, cKDTree(map_.x))
        self.vf = VoteFirst(self.index, self.scfg, groups=cfg.groups, cell=cfg.vote_cell,
                            yaw_step_deg=cfg.vote_angle_deg, pool_radii=cfg.pool_radii, final_radius=cfg.final_radius,
                            hash_radius=cfg.hash_radius, max_candidates=cfg.extra.get('max_candidates', 400_000))
        self.pool = _map_rule_pool(cfg.query_cap, None if cfg.take == 5 else cfg.take)
        self.params = dict(accept_count=cfg.accept_count, accept_slope=cfg.accept_slope, min_votes=1)
        self.build_s = time.perf_counter() - t0
        self.n_tuples = len(tuples)

    def localize(self, q: LandmarkSet, keep_candidates: bool = False) -> Result:
        from ellipse_recog.methods.ours_vote import decide
        t0 = time.perf_counter()
        x = q.x.astype(np.float64)
        res = Result(n=len(x))
        if len(x) < 4:
            return res
        pool = self.pool(x, None, self.desc, self.scfg, 'geometry')
        t1 = time.perf_counter()
        out = self.vf.run(x, pool, keep_candidates=keep_candidates)
        best, score = decide(out, self.params)
        t2 = time.perf_counter()
        res.stats = {k: float(out.get(k, 0)) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups')}
        res.timing = dict(pool_s=t1 - t0, engine_s=t2 - t1, total_s=t2 - t0, **out.get('timing', {}))
        res.score = score
        if out.get('groups'):
            G = int(out['groups'])
            res.groups = dict(R=out['R'], t=out['t'], votes=out['votes'], count=out['count'])
            order = np.lexsort((-out['votes'], -out['count']))
            res.count = int(out['count'][order[0]])
            res.stats['best_group'] = float(order[0])
            # largest count of a group whose pose differs from the best one (2 cells or 2 angle steps)
            b = order[0]
            yaw = np.arctan2(out['R'][:, 1, 0], out['R'][:, 0, 0])
            dyaw = np.abs((yaw - yaw[b] + np.pi) % (2 * np.pi) - np.pi)
            other = (np.linalg.norm(out['t'][:, :2] - out['t'][b, :2], axis=1) > 2 * cfg_cell(self.cfg)) | \
                    (dyaw > np.radians(2 * self.cfg.vote_angle_deg))
            res.stats['second_count'] = float(out['count'][other].max()) if other.any() else 0.0
        if keep_candidates and 'cand' in out:
            R, tr, qv, mv = out['cand']
            res.votes = dict(t=tr.cpu().numpy(), R=R.cpu().numpy(), weight=np.ones(len(tr)))
        if best is None:
            return res
        res.R, res.t, res.accepted = out['R'][best], out['t'][best], True
        sel = out['match_pose'] == best
        res.matches = np.c_[out['match_q'][sel], out['match_m'][sel]]
        res.count = int(out['count'][best])
        return res
