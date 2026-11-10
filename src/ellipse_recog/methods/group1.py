"""Group-1 baselines on the same landmark map as ``ours`` (plan sections 8.2, 8.3).

- ``feature_first``: per query landmark, its k nearest map landmarks in feature
  space (cosine); correspondence triples sampled with pairwise-distance
  consistency (generalises ``synthetic/forest_feature_first.py``); rigid fit;
  same verifier as ``ours``. Landmarks without features cannot be matched.
- ``association``: no index. The landmark map is cut into overlapping tiles
  along the map trajectory; per tile, putative associations (feature top-k, or
  all pairs up to a cap without features), a pairwise-distance consistency
  matrix, projected power iteration and greedy clique selection (CLIPPER-style,
  in NumPy), rigid fit on the clique, same verifier. Tiles are visited in a
  fixed random order until the budget runs out.

Both share map building with ``ours`` (same landmark-map cache key), and only
the retrieval strategy differs.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register
from ..geometry import kabsch
from ..landmarks.base import CachedExtractor, make_extractor
from ..landmarks.map import LandmarkMap, shared_landmark_map
from ..tuplehash.budget import ComputeBudget
from ..tuplehash.index import ExtraVerifier, SpatialConfig, fit_rigid
from .ours import SPATIAL_DEFAULTS


class _LandmarkMethod(PlaceRecognizer):
    """Shared landmark-map handling and verification for group-1 baselines."""

    def __init__(self, landmarks='lidar_corners', landmark_params=None, feature=None, spatial=None,
                 density=0.05, merge_radius=0.6, min_obs=2, keyframe_stride=1, **extra):
        spatial = {**SPATIAL_DEFAULTS, **(spatial or {})}
        super().__init__(landmarks=landmarks, landmark_params=landmark_params or {}, feature=feature,
                         spatial=spatial, density=density, merge_radius=merge_radius, min_obs=min_obs,
                         keyframe_stride=keyframe_stride, **extra)
        from dataclasses import fields
        allowed = {f.name for f in fields(SpatialConfig)}
        self.cfg = SpatialConfig(**{k: v for k, v in spatial.items() if k in allowed})
        self.extract = CachedExtractor(make_extractor(landmarks, **(landmark_params or {})))

    def map_key(self) -> dict:
        p = self.params
        return {'landmarks': self.extract.extractor.config(), 'merge_radius': p['merge_radius'],
                'min_obs': p['min_obs'], 'keyframe_stride': p['keyframe_stride']}

    def map_frame_stride(self) -> int:
        return self.params['keyframe_stride']

    def needs_images_for_map(self) -> bool:
        return self.params['landmarks'] != 'lidar_corners'

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        lm = shared_landmark_map(workdir, frames, self.extract, merge_radius=self.params['merge_radius'],
                                 min_obs=self.params['min_obs'], keyframe_stride=self.params['keyframe_stride'])
        lm.save(workdir / 'landmarks.npz')

    def load_map(self, workdir: Path) -> None:
        self.lmap = LandmarkMap.load(workdir / 'landmarks.npz')
        self.map_tree = cKDTree(self.lmap.xyz)
        name = self.params['feature']
        f = self.lmap.features.get(name) if name else None
        self.mfeat = None if f is None else np.nan_to_num(f.astype(np.float32))
        self.mvalid = None if f is None else np.isfinite(f).all(1)

    class _Index:  # what ExtraVerifier needs
        def __init__(self, xy, tree):
            self.xy, self.map_tree = xy, tree

    def verifier(self, x):
        return ExtraVerifier(self._Index(self.lmap.xyz, self.map_tree), x, self.cfg, density=self.params['density'])

    def query_features(self, lm):
        name = self.params['feature']
        if not name or name not in lm.features or self.mfeat is None:
            return None, np.zeros(len(lm), bool)
        f = lm.features[name].astype(np.float32)
        ok = np.isfinite(f).all(1)
        return np.nan_to_num(f), ok

    def finish(self, pred, x, timing, debug):
        if pred is None:
            return Estimate(None, -np.inf, timing, debug)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = pred['rotation'], pred['translation']
        d, nn = self.map_tree.query(x @ T[:3, :3].T + T[:3, 3])
        inl = d <= self.cfg.verification_radius
        debug.update(q_inlier=inl, matches=np.c_[np.flatnonzero(inl), nn[inl]],
                     text=debug.get('text', '') + f" inliers={pred['inliers']} score={pred['score']:.1f}")
        return Estimate(T, float(pred['score']), timing, debug)


@register('feature_first')
class FeatureFirst(_LandmarkMethod):
    def __init__(self, top_k=10, edge_tol=0.4, seed=0, **kw):
        super().__init__(top_k=top_k, edge_tol=edge_tol, seed=seed, **kw)

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        lm = self.extract(frame)
        timing = {'frontend_s': lm.extract_s, 'frontend_wall_s': time.perf_counter() - t0}
        x = lm.xyz.astype(np.float64)
        f, ok = self.query_features(lm)
        debug = {'q_landmarks': lm.xyz}
        if f is None or ok.sum() < 3:
            debug['text'] = 'no features'
            return Estimate(None, -np.inf, timing, debug)
        P = self.params
        budget = ComputeBudget(budget_s)
        rng = np.random.default_rng(P['seed'])
        verifier = self.verifier(x)
        cand, cand_w = {}, {}
        usable = np.flatnonzero(ok)
        samples = fits = 0
        pred = None
        tol = P['edge_tol']
        while pred is None and not budget.expired:
            src, dst = [], []
            for _ in range(self.cfg.batch_size):
                if budget.expired:
                    break
                q = rng.choice(usable, 3, replace=False)
                samples += 1
                chosen = []
                for v in q:
                    v = int(v)
                    if v not in cand:          # lazy exact top-k in feature space, cached per sampled vertex
                        sim = self.mfeat @ f[v]
                        sim[~self.mvalid] = -np.inf
                        top = np.argpartition(-sim, P['top_k'])[:P['top_k']]
                        cand[v] = top
                        w = np.exp((sim[top] - sim[top].max()) / self.cfg.feature_bandwidth)
                        cand_w[v] = w / w.sum()
                    possible, w = cand[v], cand_w[v]
                    for prev_q, prev_m in zip(q[:len(chosen)], chosen):
                        e = np.linalg.norm(x[v] - x[prev_q])
                        good = np.abs(np.linalg.norm(self.lmap.xyz[possible] - self.lmap.xyz[prev_m], axis=1) - e) <= tol
                        possible, w = possible[good], w[good]
                    good = ~np.isin(possible, chosen)
                    possible, w = possible[good], w[good]
                    if not len(possible):
                        break
                    chosen.append(int(rng.choice(possible, p=w / w.sum())))
                if len(chosen) < 3:
                    continue
                qe = np.linalg.norm(x[q] - x[np.roll(q, 1)], axis=1)
                if np.any(qe < self.cfg.min_span):
                    continue
                src.append(q)
                dst.append(chosen)
            if not src or budget.expired:
                continue
            qv, mv = np.asarray(src), np.asarray(dst)
            r, t, rms = fit_rigid(x[qv], self.lmap.xyz[mv])
            fits += len(qv)
            keep = rms <= self.cfg.fit_radius
            pred = verifier.check(r[keep], t[keep], qv[keep], mv[keep], budget)
        timing['backend_s'] = budget.elapsed
        debug['text'] = f'samples={samples} fits={fits} checks={verifier.checked} probes={len(cand)}'
        return self.finish(pred, x, timing, debug)


def consistent_set(qa, ma, eps, iters=30):
    """Largest pairwise-consistent association set: projected power iteration + greedy clique."""
    n = len(qa)
    dq = np.linalg.norm(qa[:, None] - qa[None], axis=2)
    dm = np.linalg.norm(ma[:, None] - ma[None], axis=2)
    diff = np.abs(dq - dm)
    M = np.where(diff <= eps, np.exp(-(diff / eps) ** 2), 0.0)
    np.fill_diagonal(M, 0)
    v = np.ones(n) / math.sqrt(n)
    for _ in range(iters):
        v = M @ v
        nv = np.linalg.norm(v)
        if nv == 0:
            return np.zeros(0, int)
        v /= nv
    order = np.argsort(-v)
    chosen = []
    ok = M > 0
    for i in order:
        if v[i] <= 0:
            break
        if all(ok[i, j] for j in chosen):
            chosen.append(i)
    return np.asarray(chosen, int)


@register('association')
class Association(_LandmarkMethod):
    def __init__(self, tile_step_m=20.0, tile_radius_m=60.0, top_k=5, pair_cap=3000, eps=0.4, min_clique=4,
                 seed=0, **kw):
        super().__init__(tile_step_m=tile_step_m, tile_radius_m=tile_radius_m, top_k=top_k, pair_cap=pair_cap,
                         eps=eps, min_clique=min_clique, seed=seed, **kw)

    def load_map(self, workdir: Path) -> None:
        super().load_map(workdir)
        kf = self.lmap.keyframes[:, :3, 3]
        step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(kf, axis=0), axis=1))]
        centres = kf[np.unique(np.searchsorted(step, np.arange(0, step[-1] + 1e-9, self.params['tile_step_m'])))]
        self.tiles = [np.asarray(self.map_tree.query_ball_point(c, self.params['tile_radius_m']), int)
                      for c in centres]
        self.tile_order = np.random.default_rng(self.params['seed']).permutation(len(self.tiles))

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        lm = self.extract(frame)
        timing = {'frontend_s': lm.extract_s, 'frontend_wall_s': time.perf_counter() - t0}
        x = lm.xyz.astype(np.float64)
        f, ok = self.query_features(lm)
        P = self.params
        budget = ComputeBudget(budget_s)
        rng = np.random.default_rng(P['seed'])
        verifier = self.verifier(x)
        pred, visited = None, 0
        for ti in self.tile_order:
            if budget.expired or pred is not None:
                break
            tile = self.tiles[ti]
            if len(tile) < 3:
                continue
            visited += 1
            if f is not None and ok.any():
                qi = np.flatnonzero(ok)
                mf = self.mfeat[tile]
                sim = f[qi] @ mf.T
                sim[:, ~self.mvalid[tile]] = -np.inf
                k = min(P['top_k'], len(tile))
                top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
                qa_idx = np.repeat(qi, k)
                ma_idx = tile[top.ravel()]
            else:
                qa_idx = np.repeat(np.arange(len(x)), len(tile))
                ma_idx = np.tile(tile, len(x))
            if len(qa_idx) > P['pair_cap']:
                pick = rng.choice(len(qa_idx), P['pair_cap'], replace=False)
                qa_idx, ma_idx = qa_idx[pick], ma_idx[pick]
            if budget.expired:
                break
            c = consistent_set(x[qa_idx], self.lmap.xyz[ma_idx], P['eps'])
            if len(c) < P['min_clique']:
                continue
            T = kabsch(x[qa_idx[c]], self.lmap.xyz[ma_idx[c]])
            # the clique itself is excluded from the support count, like the tuple in `ours`
            pred = verifier.check(T[None, :3, :3], T[None, :3, 3], qa_idx[c][None], ma_idx[c][None], budget)
        timing['backend_s'] = budget.elapsed
        debug = {'q_landmarks': lm.xyz, 'text': f'tiles={visited}/{len(self.tiles)}'}
        return self.finish(pred, x, timing, debug)
