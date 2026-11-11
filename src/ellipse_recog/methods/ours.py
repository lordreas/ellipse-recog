"""``ours``: geometric tuple hash with feature-prioritised best-first verification (plan section 8.1).

Ported, not redesigned: ``SpatialIndex`` + ``query_best_first`` from
``tuplehash`` run on a landmark map. Porting changes, all configuration:

- feature similarity is a cosine kernel (``CosineKernel``) passed through the
  new ``kernel`` argument of ``query_best_first``; missing features (zero
  rows) are skipped per vertex, and a tuple without any feature pair gets the
  neutral weight of an uninformative (orthogonal) pair, so it is ordered by
  hash distance among equals;
- spans, neighbourhood radius, noise, hash/fit/verification radii, the
  verifier's background density and acceptance thresholds come from config;
- the verifier's background density (``density``) is a constructor argument
  of the existing ``ExtraVerifier``.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import fields
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register
from ..landmarks.base import CachedExtractor, make_extractor
from ..landmarks.map import LandmarkMap, shared_landmark_map
from ..tuplehash.descriptors import Descriptor
from ..tuplehash.index import ExtraVerifier, SpatialConfig, SpatialIndex, fit_rigid
from ..tuplehash.scheduling import query_best_first

SPATIAL_DEFAULTS = dict(noise=0.1, hash_radius=0.4, fit_radius=0.25, verification_radius=0.4,
                        neighborhood_radius=10.0, min_span=2.0, max_span=15.0, min_extra=8, min_fraction=0.15,
                        log_threshold=math.log(1e9), max_samples=128, batch_size=32, feature_bandwidth=0.3,
                        translation_tolerance=0.5, rotation_tolerance=math.radians(5), feature_scale=4.0)
MAP_FIELDS = ('neighborhood_radius', 'min_span', 'max_span', 'feature_scale')


class CosineKernel:
    """Mean cosine over vertex pairs that have features on both sides, mapped to (0, 1]."""

    def __init__(self, bandwidth: float = 0.3):
        self.bandwidth = bandwidth

    def __call__(self, query, candidates):
        q, c = np.asarray(query, dtype=np.float32), np.asarray(candidates, dtype=np.float32)
        valid = (np.abs(q).sum(-1) > 0) & (np.abs(c).sum(-1) > 0)
        cos = (q * c).sum(-1)
        n = valid.sum(-1)
        mean = np.where(n > 0, (cos * valid).sum(-1) / np.maximum(n, 1), 0.0)
        return np.exp(-(1.0 - mean) / self.bandwidth)


@register('ours')
class Ours(PlaceRecognizer):
    def __init__(self, landmarks: str = 'lidar_corners', landmark_params: dict | None = None,
                 feature: str | None = None, descriptor: str = 'frame', points: int = 4, priority: str = 'feature',
                 spatial: dict | None = None, record_bytes_per_point: int = 192, density: float = 0.05,
                 quantum: int = 8, merge_radius: float = 0.6, min_obs: int = 2, keyframe_stride: int = 1,
                 map_tuples: str = 'merged', query_pool: str = 'ported', query_cap: int = 1024,
                 tuple_take: int | None = None, p_hit: float = 0.8, refit: bool = False, polish: int = 0):
        spatial = {**SPATIAL_DEFAULTS, **(spatial or {})}
        super().__init__(landmarks=landmarks, landmark_params=landmark_params or {}, feature=feature,
                         descriptor=descriptor, points=points, priority=priority, spatial=spatial,
                         record_bytes_per_point=record_bytes_per_point, density=density, quantum=quantum,
                         merge_radius=merge_radius, min_obs=min_obs, keyframe_stride=keyframe_stride,
                         map_tuples=map_tuples, query_pool=query_pool, query_cap=query_cap, tuple_take=tuple_take,
                         p_hit=p_hit, refit=refit, polish=polish)
        allowed = {f.name for f in fields(SpatialConfig)}
        self.cfg = SpatialConfig(**{k: v for k, v in spatial.items() if k in allowed})
        self.extract = CachedExtractor(make_extractor(landmarks, **(landmark_params or {})))
        self.desc = Descriptor(descriptor, 3, points)
        self.kernel = CosineKernel(spatial['feature_bandwidth'])

    def map_key(self) -> dict:
        p = self.params
        return {'landmarks': self.extract.extractor.config(), 'feature': p['feature'], 'descriptor': p['descriptor'],
                'points': p['points'], 'record_bytes_per_point': p['record_bytes_per_point'],
                'merge_radius': p['merge_radius'], 'min_obs': p['min_obs'], 'keyframe_stride': p['keyframe_stride'],
                'map_tuples': p['map_tuples'], 'tuple_take': p['tuple_take'], **{k: p['spatial'][k] for k in MAP_FIELDS}}

    def map_frame_stride(self) -> int:
        return self.params['keyframe_stride']

    def needs_images_for_map(self) -> bool:
        return self.params['landmarks'] != 'lidar_corners'

    def _features(self, feats: dict, n: int) -> np.ndarray:
        name = self.params['feature']
        if name is None or name not in feats:
            return np.zeros((n, 1))
        return np.nan_to_num(np.asarray(feats[name], dtype=np.float64), nan=0.0)

    # ---- map ------------------------------------------------------------------------
    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        t0 = time.perf_counter()
        lm = shared_landmark_map(workdir, frames, self.extract, merge_radius=self.params['merge_radius'],
                                 min_obs=self.params['min_obs'], keyframe_stride=self.params['keyframe_stride'],
                                 need_obs=self.params['map_tuples'] == 'keyframe')
        lm.save(workdir / 'landmarks.npz')
        t1 = time.perf_counter()
        feats = self._features(lm.features, len(lm))
        if self.params['map_tuples'] == 'merged':      # the ported rule: k+1 nearest neighbours in the merged map
            index = SpatialIndex.build(lm.xyz, feats, self.desc, self.cfg, 'geometry',
                                       record_bytes_per_point=self.params['record_bytes_per_point'])
        else:                                          # improvement idea: tuples from each keyframe's own detections
            index = keyframe_index(lm, feats, self.desc, self.cfg, self.params['record_bytes_per_point'],
                                   take=self.params['tuple_take'])
        np.savez(workdir / 'index.npz', tuples=index.tuples, hashes=index.hashes)
        (workdir / 'map_info.json').write_text(json.dumps({
            'landmarks': len(lm), 'tuples': int(len(index.tuples)), 'landmark_map_s': t1 - t0,
            'index_s': time.perf_counter() - t1}))

    def load_map(self, workdir: Path) -> None:
        self.lmap = LandmarkMap.load(workdir / 'landmarks.npz')
        z = np.load(workdir / 'index.npz')
        feats = self._features(self.lmap.features, len(self.lmap))
        self.index = SpatialIndex(self.lmap.xyz, feats, self.desc, 'geometry', z['tuples'], z['hashes'],
                                  cKDTree(z['hashes']), cKDTree(self.lmap.xyz))

    # ---- query ----------------------------------------------------------------------
    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        lm = self.extract(frame)
        front_wall = time.perf_counter() - t0
        timing = {'frontend_s': lm.extract_s, 'frontend_wall_s': front_wall}
        if len(lm) < self.desc.points + self.cfg.min_extra:
            return Estimate(None, -np.inf, timing, {'text': f'{len(lm)} landmarks'})
        x = lm.xyz.astype(np.float64)
        f = self._features(lm.features, len(lm))
        verifier = _RecordingVerifier(self.index, x, self.cfg, density=self.params['density'],
                                      p_hit=self.params['p_hit'], refit=self.params['refit'],
                                      polish=self.params['polish'])
        pool = None if self.params['query_pool'] == 'ported' else _map_rule_pool(self.params['query_cap'],
                                                                                 self.params['tuple_take'])
        out = query_best_first(self.index, x, f, self.cfg, seconds=budget_s,
                               colored=self.params['priority'] == 'feature' and self.params['feature'] is not None,
                               quantum=self.params['quantum'], verifier=verifier, kernel=self.kernel,
                               pool_factory=pool)
        timing.update({k: float(out[k]) for k in ('prepare_s', 'lookup_s', 'fit_s', 'feature_s', 'verify_s')})
        timing['backend_s'] = float(out['elapsed_s'])
        stats = {k: int(out[k]) for k in ('samples', 'probes', 'candidates', 'fits', 'checks')}
        debug = {'q_landmarks': lm.xyz, 'text': ' '.join(f'{k}={v}' for k, v in stats.items())}
        pred = out['prediction']
        if pred is None:
            return Estimate(None, -np.inf, timing, debug)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = pred['rotation'], pred['translation']
        p = x @ T[:3, :3].T + T[:3, 3]
        d, nn = self.index.map_tree.query(p)
        inl = d <= self.cfg.verification_radius
        debug.update(q_inlier=inl, matches=np.c_[np.flatnonzero(inl), nn[inl]],
                     tuple_q=verifier.winner[0], tuple_m=verifier.winner[1],
                     text=debug['text'] + f" inliers={pred['inliers']} score={pred['score']:.1f}")
        return Estimate(T, float(pred['score']), timing, debug)


class _RecordingVerifier(ExtraVerifier):
    """ExtraVerifier with two optional changes (improvement ideas, both off by default) that also
    remembers the tuple whose hypothesis was accepted (for the overlay only).

    - ``p_hit``: probability that a query landmark has a map counterpart at the true pose. The ported
      verifier hard-codes 0.8 (from the synthetic study); on Boreas 43-71% of a scan's objects re-match.
    - ``refit``: a hypothesis that fails the acceptance test but passes the ``min_fraction`` gate is
      refitted on its own matches (plus the tuple) and tested once more. A pose from four objects is
      often too inaccurate for objects far from the tuple to fall within the verification radius.
    - ``polish``: after acceptance, up to that many rounds of re-matching all query landmarks at the
      current pose and refitting on the matches, until the match set stops growing, then two rounds
      at 0.75 and 0.5 of the verification radius. Landmark-level only; no dense registration.
    """

    def __init__(self, index, query, cfg, density=1., p_hit=0.8, refit=False, polish=0):
        super().__init__(index, query, cfg, density=density)
        if p_hit != 0.8:
            if not self.p0 < p_hit < 1:
                raise ValueError('p_hit must lie between the background probability and 1')
            self.log_hit, self.log_miss = math.log(p_hit / self.p0), math.log((1 - p_hit) / (1 - self.p0))
        self.refit, self.polish = refit, polish
        self.winner = (np.zeros(0, int), np.zeros(0, int))

    def check(self, rotations, translations, qvertices, mvertices, budget):
        out = super().check(rotations, translations, qvertices, mvertices, budget)
        if out is not None and len(translations):
            i = int(np.argmin(np.linalg.norm(translations - out['translation'], axis=1)))
            self.winner = (np.asarray(qvertices[i]), np.asarray(mvertices[i]))
        elif self.refit and len(rotations) and not budget.expired:
            out = self._second_chance(rotations, translations, qvertices, mvertices, budget)
        if out is not None and self.polish:
            R, t = out['rotation'], out['translation']
            none = np.zeros(0, int)
            vr, best = self.cfg.verification_radius, -1
            # at the full radius until the match set stops growing, then two tightening rounds
            for radius in [vr] * self.polish + [0.75 * vr, 0.5 * vr]:
                qi, mi = self._matches(R, t, none, none, radius)
                if len(qi) < 6 or (radius == vr and len(qi) <= best):
                    if radius == vr:
                        continue
                    break
                best = len(qi)
                R, t, _ = fit_rigid(self.query[qi], self.index.xy[mi])
            out.update(rotation=R, translation=t)
        return out

    def _matches(self, R, t, qv, mv, radius=None):
        """Query indices and map ids of unique matches (closest query per map landmark), tuple excluded."""
        d, nn = self.index.map_tree.query(self.query @ R.T + t)
        ok = d <= (self.cfg.verification_radius if radius is None else radius)
        ok[qv] = False
        ok &= ~np.isin(nn, mv)
        cand = np.flatnonzero(ok)
        cand = cand[np.argsort(d[cand], kind='stable')]
        tgt, first = np.unique(nn[cand], return_index=True)
        return cand[first], tgt

    def _second_chance(self, rotations, translations, qvertices, mvertices, budget):
        cfg, q, xy = self.cfg, self.query, self.index.xy
        trials = len(q) - qvertices.shape[1]
        gate = max(cfg.min_extra, math.ceil(cfg.min_fraction * trials))
        for i in range(len(rotations)):
            if budget.expired:
                return None
            qi, mi = self._matches(rotations[i], translations[i], qvertices[i], mvertices[i])
            if len(qi) < gate:
                continue
            R, t, _ = fit_rigid(np.concatenate([q[qi], q[qvertices[i]]]), np.concatenate([xy[mi], xy[mvertices[i]]]))
            qi, mi = self._matches(R, t, qvertices[i], mvertices[i])
            self.checked += 1
            score = len(qi) * self.log_hit + (trials - len(qi)) * self.log_miss
            if len(qi) >= gate and score >= cfg.log_threshold:
                R, t, _ = fit_rigid(q[qi], xy[mi])
                if budget.expired:
                    return None
                self.winner = (np.asarray(qvertices[i]), np.asarray(mvertices[i]))
                return dict(rotation=R, translation=t, score=float(score), inliers=int(len(qi)),
                            decision_s=budget.elapsed)
        return None


def keyframe_index(lm: LandmarkMap, feats, desc, cfg, record_bytes_per_point, take=None) -> SpatialIndex:
    """Improvement idea (not the ported method): map tuples built per keyframe.

    For every map keyframe, the merged landmarks it observed are taken as one
    landmark set, which has the density of a single scan; tuples are chosen in
    that set with the map-side rule of ``tuple_pool`` (k+1 nearest), expressed
    with merged landmark ids and hashed from merged positions. Retrieval,
    scheduling and verification are unchanged.
    """
    from ..tuplehash.index import tuple_pool
    if lm.obs_kf is None:
        raise RuntimeError('landmark map has no observation records; rebuild it')
    pools = []
    for k in np.unique(lm.obs_kf):
        ids = np.unique(lm.obs_owner[(lm.obs_kf == k) & (lm.obs_owner >= 0)])
        if len(ids) < desc.points:
            continue
        local = (tuple_pool(lm.xyz[ids], feats[ids], desc, cfg, 'geometry') if take is None
                 else wide_pool(lm.xyz[ids], desc, cfg, take))
        if len(local):
            pools.append(ids[local])
    pool = np.unique(np.sort(np.concatenate(pools), axis=1), axis=0)
    hs, ts = [], []
    for s in range(0, len(pool), 4096):
        tt = pool[s:s + 4096]
        h, order, valid = desc.canonical(lm.xyz[tt])
        hs.append(h[valid])
        ts.append(np.take_along_axis(tt, order, axis=1)[valid])
    h, tup = np.concatenate(hs), np.concatenate(ts)
    limit = int(len(lm) * record_bytes_per_point / (8 * (desc.width + desc.points)))
    if len(tup) > limit:
        pick = np.sort(np.random.default_rng(2718).choice(len(tup), limit, replace=False))
        h, tup = h[pick], tup[pick]
    return SpatialIndex(lm.xyz, feats, desc, 'geometry', tup, h, cKDTree(h), cKDTree(lm.xyz))


def wide_pool(x, desc, cfg, take: int) -> np.ndarray:
    """All (k-1)-combinations of each anchor's ``take`` nearest neighbours (``tuple_pool``'s map rule
    is ``take = k + 1``), with the same span and neighbourhood limits; improvement idea only."""
    from itertools import combinations
    from ..tuplehash.descriptors import pairs
    k = desc.points
    n = len(x)
    if n < k:
        return np.empty((0, k), int)
    nn = min(n - 1, take)
    _, near = cKDTree(x).query(x, k=nn + 1)
    near = near[:, 1:]
    d2 = np.sum((x[near] - x[:, None]) ** 2, axis=-1)
    combos = np.array(list(combinations(range(nn), k - 1)))
    tuples = np.concatenate([np.broadcast_to(np.arange(n)[:, None, None], (n, len(combos), 1)), near[:, combos]], -1)
    ok_nb = (d2 <= cfg.neighborhood_radius ** 2)[:, combos].all(-1)
    pts = x[tuples]
    ij = pairs(k)
    span = np.linalg.norm(pts[:, :, ij[:, 0]] - pts[:, :, ij[:, 1]], axis=-1).max(-1)
    valid = ok_nb & (span >= cfg.min_span) & (span <= cfg.max_span)
    return np.unique(np.sort(tuples[valid], axis=1), axis=0)


def _map_rule_pool(cap: int, take: int | None = None):
    """Improvement idea (not the ported method): the query enumerates tuples with the map's rule.

    ``tuple_pool(query=False)`` takes all (k-1)-combinations of each anchor's k+1
    nearest neighbours, so a query tuple survives one extra point near the
    anchor on either side. Largest span first, capped at ``cap`` samples.
    """
    from ..tuplehash.descriptors import pairs
    from ..tuplehash.index import tuple_pool

    def factory(x, features, desc, cfg, selection, query=True, budget=None):
        pool = (tuple_pool(x, features, desc, cfg, selection, query=False, budget=budget) if take is None
                else wide_pool(x, desc, cfg, take))
        if not len(pool):
            return pool
        pts = x[pool]
        ij = pairs(desc.points)
        span = np.linalg.norm(pts[:, ij[:, 0]] - pts[:, ij[:, 1]], axis=-1).max(axis=1)
        return pool[np.argsort(-span, kind='stable')][:cap]
    return factory
