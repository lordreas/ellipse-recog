"""``ours_mono``: the tuple hash with a camera-only query (experiment, 2026-11-11).

Query: objects from one image and monocular depth (``landmarks/mono_objects.py``), correct up to one
scale factor. Map: the same kind of objects from the map images, given metric scale with the map's
LiDAR depth (as the ``visual`` baseline's map keypoints are). Tuples are hashed with the
scale-invariant variant of the descriptor. Every retrieved correspondence gives a similarity
transform (scale, rotation, translation) from its four object pairs; the verifier counts the
query objects that land on map objects under it, refits on the matches and polishes, as in
``ours``, but with the scale as an unknown throughout. ``tuplehash`` is not modified.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..api import Estimate, Frame, register
from ..landmarks.base import CachedExtractor, make_extractor
from ..landmarks.mono_objects import camera_offset
from ..tuplehash.descriptors import Descriptor
from ..tuplehash.scheduling import query_best_first
from .ours import Ours, _map_rule_pool


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity dst ~ s * R @ src + t (least squares). Returns s, R, t and the root-mean-square residual."""
    n = len(src)
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / n)
    D = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = (U * D) @ Vt
    var = (xs ** 2).sum() / n
    s = float((S * D).sum() / max(var, 1e-12))
    t = md - s * R @ ms
    res = s * xs @ R.T - xd
    return s, R, t, float(np.sqrt((res ** 2).sum(1).mean()))


class SimilarityVerifier:
    """Counts query objects that land on map objects under a similarity transform; see ``ours.py``."""

    def __init__(self, index, query, cfg, p0, p_hit=0.6, scale_bounds=(0.6, 1.6), refit=True, polish=6):
        self.index, self.query, self.cfg = index, query, cfg
        self.p0 = float(min(max(p0, 1e-6), 0.9 * p_hit))
        self.log_hit, self.log_miss = math.log(p_hit / self.p0), math.log((1 - p_hit) / (1 - self.p0))
        self.bounds, self.refit, self.polish = scale_bounds, refit, polish
        self.checked = 0
        self.winner = (np.zeros(0, int), np.zeros(0, int))

    def _matches(self, s, R, t, qv, mv, radius=None):
        d, nn = self.index.map_tree.query(s * self.query @ R.T + t)
        ok = d <= (self.cfg.verification_radius if radius is None else radius)
        ok[qv] = False
        ok &= ~np.isin(nn, mv)
        cand = np.flatnonzero(ok)
        cand = cand[np.argsort(d[cand], kind='stable')]
        tgt, first = np.unique(nn[cand], return_index=True)
        return cand[first], tgt

    def _passes(self, n, trials):
        gate = max(self.cfg.min_extra, math.ceil(self.cfg.min_fraction * trials))
        return n >= gate and n * self.log_hit + (trials - n) * self.log_miss >= self.cfg.log_threshold

    def check(self, rotations, translations, qvertices, mvertices, budget):
        q, xy, cfg = self.query, self.index.xy, self.cfg
        none = np.zeros(0, int)
        for i in range(len(qvertices)):
            if budget.expired:
                return None
            qv, mv = qvertices[i], mvertices[i]
            s, R, t, rms = umeyama(q[qv], xy[mv])
            if not (self.bounds[0] <= s <= self.bounds[1]) or rms > cfg.fit_radius:
                continue
            trials = len(q) - len(qv)
            gate = max(cfg.min_extra, math.ceil(cfg.min_fraction * trials))
            qi, mi = self._matches(s, R, t, qv, mv)
            self.checked += 1
            if not self._passes(len(qi), trials):
                if not self.refit or len(qi) < gate:
                    continue
                s, R, t, _ = umeyama(np.concatenate([q[qi], q[qv]]), np.concatenate([xy[mi], xy[mv]]))
                qi, mi = self._matches(s, R, t, qv, mv)
                if not self._passes(len(qi), trials):
                    continue
            score = len(qi) * self.log_hit + (trials - len(qi)) * self.log_miss
            s, R, t, _ = umeyama(q[qi], xy[mi])
            best = -1
            for radius in [cfg.verification_radius] * self.polish + [0.75 * cfg.verification_radius, 0.5 * cfg.verification_radius]:
                pi, pm = self._matches(s, R, t, none, none, radius)
                if len(pi) < 6 or (radius == cfg.verification_radius and len(pi) <= best):
                    if radius == cfg.verification_radius:
                        continue
                    break
                best = len(pi)
                s, R, t, _ = umeyama(q[pi], xy[pm])
            if budget.expired:
                return None
            self.winner = (np.asarray(qv), np.asarray(mv))
            return dict(rotation=R, translation=t, scale=s, score=float(score), inliers=int(len(qi)),
                        decision_s=budget.elapsed)
        return None


@register('ours_mono')
class OursMono(Ours):
    def __init__(self, landmark_params: dict | None = None, p_hit: float = 0.6, scale_bounds=(0.6, 1.6), **kw):
        lp = dict(landmark_params or {})
        lp.pop('scale', None)
        kw.setdefault('map_tuples', 'keyframe')
        kw.setdefault('query_pool', 'map_rule')
        kw.setdefault('feature', 'geom')
        kw.setdefault('polish', 6)
        super().__init__(landmarks='mono_objects', landmark_params={**lp, 'scale': 'lidar'}, p_hit=p_hit, **kw)
        self.params['scale_bounds'] = list(scale_bounds)
        self.query_extract = CachedExtractor(make_extractor('mono_objects', **{**lp, 'scale': 'model'}))
        self.desc = Descriptor(self.params['descriptor'], 3, self.params['points'], scale_invariant=True)

    def map_key(self) -> dict:
        return {**super().map_key(), 'scale_invariant': True}

    def load_map(self, workdir: Path) -> None:
        super().load_map(workdir)
        # background match probability, measured: map objects shifted by 3-8 m that land on another map object
        rng = np.random.default_rng(0)
        xy = self.index.xy
        pick = rng.choice(len(xy), min(20000, len(xy)), replace=False)
        ang = rng.uniform(0, 2 * np.pi, len(pick))
        shift = np.c_[np.cos(ang), np.sin(ang), np.zeros(len(pick))] * rng.uniform(3, 8, len(pick))[:, None]
        d, _ = self.index.map_tree.query(xy[pick] + shift)
        self.p0 = float(np.mean(d <= self.cfg.verification_radius))

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        lm = self.query_extract(frame)
        timing = {'frontend_s': lm.extract_s, 'frontend_wall_s': time.perf_counter() - t0}
        o = camera_offset(frame)
        debug = {'q_landmarks': lm.xyz - o.astype(np.float32)}
        if len(lm) < self.desc.points + self.cfg.min_extra:
            debug['text'] = f'{len(lm)} landmarks'
            return Estimate(None, -np.inf, timing, debug)
        x = lm.xyz.astype(np.float64)
        f = self._features(lm.features, len(lm))
        P = self.params
        verifier = SimilarityVerifier(self.index, x, self.cfg, self.p0, p_hit=P['p_hit'],
                                      scale_bounds=P['scale_bounds'], refit=True, polish=P['polish'])
        out = query_best_first(self.index, x, f, replace(self.cfg, fit_radius=1e9), seconds=budget_s,
                               colored=P['priority'] == 'feature' and P['feature'] is not None,
                               quantum=P['quantum'], verifier=verifier, kernel=self.kernel,
                               pool_factory=_map_rule_pool(P['query_cap'], P['tuple_take']))
        timing.update({k: float(out[k]) for k in ('prepare_s', 'lookup_s', 'fit_s', 'feature_s', 'verify_s')})
        timing['backend_s'] = float(out['elapsed_s'])
        stats = {k: int(out[k]) for k in ('samples', 'probes', 'candidates', 'fits', 'checks')}
        debug['text'] = ' '.join(f'{k}={v}' for k, v in stats.items()) + f' objects={len(lm)}'
        pred = out['prediction']
        if pred is None:
            return Estimate(None, -np.inf, timing, debug)
        T = np.eye(4)
        T[:3, :3] = pred['rotation']
        T[:3, 3] = pred['translation'] + pred['rotation'] @ o     # camera centre -> LiDAR origin
        debug.update(tuple_q=verifier.winner[0], tuple_m=verifier.winner[1],
                     text=debug['text'] + f" inliers={pred['inliers']} score={pred['score']:.1f} scale={pred['scale']:.3f}")
        return Estimate(T, float(pred['score']), timing, debug)
