"""``ours_vote``: the tuple hash of ``ours`` with a vote-first decision on the GPU.

Same map (``map_key`` and map folder of ``ours``), same cached objects, same query tuples and
candidates as ``ours``. The decision differs. ``ours`` tests candidates one by one: pose from the
four object pairs of one candidate, match count, likelihood test, refit on failure, polish on
success. A pose from four nearby objects is too inaccurate for far objects (0.3 m over a 15 m tuple
is about 1 degree, 2 m at 100 m), so the first count is too low and the repair stages are needed.

Here, with fixed work per query (candidate cap, ``groups`` groups, fixed passes, no time budget):

1. every candidate gets its 4-pair pose (batch, fit-residual gate as in ``ours``);
2. the poses vote in (x, y, yaw) bins; a vote is a distinct (query tuple, map tuple) pair; two grids
   offset by half a bin; the ``groups`` largest non-overlapping bins are kept;
3. each group pools the object pairs of its members with their support, one-to-one by mutual best
   support, and gets one least-squares rigid fit on all pooled pairs (unweighted; weighting by
   support found 3 fewer validation queries); fixed passes (``pool_radii``) refit on the pooled
   pairs within 4 m, then within the verification radius twice. The first, wide pass drops gross
   outliers (pairs of wrong candidates that fell into the bin); every pass selects among all pooled
   pairs, so far pairs return once the pose is right;
4. each group's pose is scored once: query objects that land on distinct map objects (0.8 m);
5. the group with the highest count is the answer if ``count >= accept_count + accept_slope * N``
   (N = query objects); the output pose is a fit on the counted matches and one fixed refit on the
   matches within ``final_radius``.

The acceptance rule was calibrated on the validation split (``scripts/bench/vote_first.py``): the
counts of groups that are not at the true pose grow slowly with N (largest 7 at N <= 50, 32 at
N = 342), so the likelihood form of ``ExtraVerifier`` (a threshold that grows with p_hit * N) rejects
true groups of large scans; the linear rule lies at least 1.5 times above every such count.

Optional object-feature variants (all off by default, so ``ours_vote`` uses no object feature):
``vote_cos`` / ``vote_size`` drop candidates whose four object pairs have a mean ``geom`` cosine /
size ratio below the value before voting; ``vote_weight`` weights the votes instead; ``count_cos`` /
``count_size`` count only matches whose features agree. ``ours_vote_feat`` (configs/boreas/vote.toml)
uses ``vote_cos = 0.935`` and ``count_cos = 0.95`` with its own acceptance line.

The stage operations are in ``gpu/torch_ops.py`` and ``gpu/vote_ops.py``; this file holds only the
order of the stages and the decision.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial import cKDTree

from ..api import Estimate, Frame, register
from ..landmarks.map import LandmarkMap
from ..tuplehash.index import SpatialIndex
from .ours import Ours, _map_rule_pool

VOTE_DEFAULTS = dict(groups=8, cell=3.0, yaw_step_deg=10.0, start='lsq', member_radius=0.8, member_weighted=False,
                     seed_members=32, pool_radii=(4.0, 0.8, 0.8), weighted=False, final_radius=0.4,
                     max_candidates=400_000, hash_radius=None, lookup_chunk=512, fit_chunk=262_144, query_take=None,
                     vote_cos=None, vote_size=None, vote_weight=None, count_cos=None, count_size=None,
                     accept_count=20.0, accept_slope=0.16, min_votes=1, gpu_memory_gb=5.0)
FEATURE_KEYS = ('vote_cos', 'vote_size', 'vote_weight', 'count_cos', 'count_size')   # all None: no object feature used


def _sync():
    import torch
    torch.cuda.synchronize()
    return time.perf_counter()


class VoteFirst:
    """Candidates, votes, groups, pooled fits and counts of one query; no decision, no ground truth."""

    def __init__(self, index: SpatialIndex, cfg, *, groups=8, cell=3.0, yaw_step_deg=10.0, start='lsq',
                 member_radius=0.8, member_weighted=False, seed_members=32, pool_radii=(4.0, 0.8, 0.8), weighted=False,
                 final_radius=0.4, max_candidates=400_000, hash_radius=None, lookup_chunk=512, fit_chunk=262_144,
                 vote_cos=None, vote_size=None, vote_weight=None, count_cos=None, count_size=None,
                 map_feat=None, map_size=None, **_):
        import torch
        from ..gpu.torch_ops import DEV, HashGrid, ObjectGrid
        self.index, self.cfg = index, cfg
        self.groups, self.cell, self.yaw_step = groups, cell, math.radians(yaw_step_deg)
        self.start, self.member_radius, self.member_weighted, self.seed_members = (start, member_radius, member_weighted,
                                                                                   seed_members)
        self.pool_radii, self.weighted, self.final_radius = tuple(pool_radii), weighted, final_radius
        self.max_candidates, self.lookup_chunk, self.fit_chunk = max_candidates, lookup_chunk, fit_chunk
        self.hash_radius = cfg.hash_radius if hash_radius is None else hash_radius
        self.grid = HashGrid(index.hashes, self.hash_radius)
        self.objects = ObjectGrid(index.xy, cfg.verification_radius)
        self.tuples = torch.as_tensor(index.tuples, device=DEV)
        self.xy = torch.as_tensor(index.xy, device=DEV)
        self.n_map = len(index.xy)
        # optional object-feature variants (feature cosine and size ratio of object pairs)
        self.vote_cos, self.vote_size, self.vote_weight = vote_cos, vote_size, vote_weight
        self.count_cos, self.count_size = count_cos, count_size
        self.uses_features = any(v is not None for v in (vote_cos, vote_size, vote_weight, count_cos, count_size))
        self.mf = self.ms = None
        if map_feat is not None:
            self.mf = torch.as_tensor(np.nan_to_num(np.asarray(map_feat, np.float32)), device=DEV)
            self.ms = torch.as_tensor(np.asarray(map_size, np.float32), device=DEV)

    def run(self, x: np.ndarray, pool: np.ndarray, timed: bool = False, keep_candidates: bool = False,
            feat: np.ndarray | None = None, size: np.ndarray | None = None) -> dict:
        """``feat`` (N, D) normalised object features and ``size`` (N,) of the query objects are used only
        by the feature variants; with them, the per-match feature agreement is also returned."""
        import torch
        from ..gpu import vote_ops as V
        from ..gpu.torch_ops import DEV, ORD, kabsch, variants
        cfg, G = self.cfg, self.groups
        clock = _sync if timed else time.perf_counter
        t = [clock()]
        N = len(x)
        xq = torch.as_tensor(x, device=DEV)
        pl = torch.as_tensor(pool, device=DEV)
        out = dict(n=N, tuples=len(pool), probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int))
        if not len(pool):
            return out
        h, ti, oi = variants(xq[pl], cfg.noise)
        if not len(h):
            return out
        # lookups in chunks of probes bound the GPU memory; rows stay ordered by query tuple, largest
        # span first, so the candidate cap keeps the candidates of the largest tuples
        qrows, mrows, n = [], [], 0
        for a in range(0, len(h), self.lookup_chunk):
            qr, mr = self.grid.query(h[a:a + self.lookup_chunk].float())
            qrows.append(qr + a)
            mrows.append(mr)
            n += len(qr)
        qrow, mrow = torch.cat(qrows), torch.cat(mrows)
        out.update(probes=int(len(h)), candidates=int(n))
        if not n:
            return out
        if n > self.max_candidates:
            qrow, mrow = qrow[:self.max_candidates], mrow[:self.max_candidates]
        parts = []
        for a in range(0, len(qrow), self.fit_chunk):      # chunks bound the memory of the fits
            qr, mr = qrow[a:a + self.fit_chunk], mrow[a:a + self.fit_chunk]
            qv = pl[ti[qr]].gather(1, ORD[oi[qr]])
            mv = self.tuples[mr]
            R, tr, rms = kabsch(xq[qv], self.xy[mv])
            keep = rms <= cfg.fit_radius
            parts.append((R[keep], tr[keep], qv[keep], mv[keep], ti[qr][keep] * len(self.tuples) + mr[keep]))
        R, tr, qv, mv, pair = (torch.cat(v) for v in zip(*parts))   # at least one chunk: n > 0
        out['fits'] = int(len(R))
        fq = sq = None
        if feat is not None and self.mf is not None:
            fq = torch.as_tensor(np.nan_to_num(np.asarray(feat, np.float32)), device=DEV)
            sq = torch.as_tensor(np.asarray(size, np.float32), device=DEV)
        weight = None
        if fq is not None and len(R) and (self.vote_cos is not None or self.vote_size is not None
                                          or self.vote_weight is not None or keep_candidates):
            cos, ratio = V.pair_similarity(fq, sq, self.mf, self.ms, qv.reshape(-1), mv.reshape(-1))
            tcos, tratio = cos.view(-1, 4).mean(1), ratio.view(-1, 4).mean(1)
            if keep_candidates:
                out['cand_sim'] = (cos.view(-1, 4), ratio.view(-1, 4))
            keep = torch.ones(len(R), dtype=torch.bool, device=DEV)
            if self.vote_cos is not None:            # gate before voting on the tuple's mean feature cosine
                keep &= tcos >= self.vote_cos
            if self.vote_size is not None:
                keep &= tratio >= self.vote_size
            if not bool(keep.all()):
                R, tr, qv, mv, pair, tcos = R[keep], tr[keep], qv[keep], mv[keep], pair[keep], tcos[keep]
                out['fits'] = int(len(R))
            if self.vote_weight is not None:         # vote weight 0 at cosine vote_weight, 1 at cosine 1
                weight = ((tcos - self.vote_weight) / (1 - self.vote_weight)).clamp(0, 1).double()
        if keep_candidates:                          # for the benchmark's comparison decisions
            out['cand'] = (R, tr, qv, mv)
        t.append(clock())
        if not len(R):
            return out
        yaw = V.yaw_of(R)
        grids = [V.distinct_votes(tr, yaw, pair, self.cell, self.yaw_step, s, weight) for s in (0.0, 0.5)]
        gid, votes = V.select_groups(grids, G, self.cell, self.yaw_step)
        G = len(votes)
        t.append(clock())
        sel = gid >= 0
        g, q, m, sup = V.pool_pairs(gid[sel], qv[sel], mv[sel], N, self.n_map)
        w = sup.double() if self.weighted else torch.ones_like(sup, dtype=torch.float64)
        src, dst = xq[q], self.xy[m]
        if self.start == 'member':                   # alternative start: the member pose most pairs agree with
            Rg, tg = V.seed_poses(gid[sel], R[sel], tr[sel], g, src, dst, w if self.member_weighted else torch.ones_like(w),
                                  G, self.member_radius, self.seed_members)
            npair = torch.bincount(g, minlength=G)
        else:                                        # least squares over all pooled pairs
            Rg, tg, npair = V.fit_segments(src, dst, w, g, G)
        # fixed passes; each one selects among ALL pooled pairs of the group: the first, wide one drops
        # gross outliers (pairs of wrong candidates that fell into the bin), the next ones keep the pairs
        # within the verification radius, including far pairs that the first pose did not reach
        for radius in self.pool_radii:
            ok = V.residuals(Rg, tg, g, src, dst) <= radius
            Rg, tg, npair = V.fit_segments(src[ok], dst[ok], w[ok], g[ok], G)
        t.append(clock())
        pose, qi, mi, _ = V.match_objects(self.objects, Rg, tg, xq)
        valid = npair >= 3
        agree = None
        if fq is not None:
            mcos, mratio = V.pair_similarity(fq, sq, self.mf, self.ms, qi, mi)
            out.update(match_cos=mcos.cpu().numpy(), match_ratio=mratio.cpu().numpy())
            if self.count_cos is not None or self.count_size is not None:   # count only agreeing pairs
                agree = torch.ones(len(qi), dtype=torch.bool, device=DEV)
                if self.count_cos is not None:
                    agree &= mcos >= self.count_cos
                if self.count_size is not None:
                    agree &= mratio >= self.count_size
        count = torch.bincount(pose if agree is None else pose[agree], minlength=G) * valid
        t.append(clock())
        Rf, tf, _ = V.fit_segments(xq[qi], self.xy[mi], torch.ones(len(qi), dtype=torch.float64, device=DEV), pose, G)
        if self.final_radius:                        # one fixed tighter pass for the output pose
            ok = V.residuals(Rf, tf, pose, xq[qi], self.xy[mi]) <= self.final_radius
            Rf2, tf2, n2 = V.fit_segments(xq[qi[ok]], self.xy[mi[ok]], torch.ones(int(ok.sum()), dtype=torch.float64,
                                                                               device=DEV), pose[ok], G)
            Rf = torch.where((n2 >= 6)[:, None, None], Rf2, Rf)
            tf = torch.where((n2 >= 6)[:, None], tf2, tf)
        t.append(clock())
        out.update(groups=G, votes=votes.cpu().numpy(), pairs=npair.cpu().numpy(), count=count.cpu().numpy(),
                   R_pool=Rg.cpu().numpy(), t_pool=tg.cpu().numpy(), R=Rf.cpu().numpy(), t=tf.cpu().numpy(),
                   match_pose=pose.cpu().numpy(), match_q=qi.cpu().numpy(), match_m=mi.cpu().numpy())
        t.append(clock())
        d = np.diff(t)
        out['timing'] = dict(candidates_s=d[0], votes_s=d[1], pooled_fit_s=d[2], count_s=d[3], final_fit_s=d[4],
                             transfer_s=d[5])
        return out


def acceptance(count, n, *, accept_count=20.0, accept_slope=0.16, **_):
    """Margin (count minus threshold) and pass flag: ``count >= accept_count + accept_slope * n``."""
    thr = accept_count + accept_slope * np.asarray(n, float)
    count = np.asarray(count, float)
    return count - thr, count >= thr


def decide(res: dict, params: dict):
    """Index of the accepted group (highest count; ties by votes) and its score, or (None, score)."""
    if not res.get('groups'):
        return None, -np.inf
    count, votes = res['count'], res['votes']
    best = int(np.lexsort((-votes, -count))[0])
    score, ok = acceptance(count, res['n'], **params)
    if ok[best] and votes[best] >= params.get('min_votes', 1):
        return best, float(score[best])
    return None, float(score[best])


@register('ours_vote')
class OursVote(Ours):
    """``ours`` with the vote-first decision; the map is that of ``ours`` (same key, same folder)."""

    def __init__(self, vote: dict | None = None, **params):
        super().__init__(**params)
        unknown = set(vote or {}) - set(VOTE_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown vote parameters {sorted(unknown)}')
        self.params['vote'] = {**VOTE_DEFAULTS, **(vote or {})}
        self.engine = None

    # map_workdir() names map folders by the registry name; the map is the one of ``ours``
    @property
    def registry_name(self):
        return 'ours'

    @registry_name.setter
    def registry_name(self, value):
        pass

    def load_map(self, workdir) -> None:
        self.lmap = LandmarkMap.load(workdir / 'landmarks.npz')
        z = np.load(workdir / 'index.npz')
        feats = self._features(self.lmap.features, len(self.lmap))
        # no k-d tree over the descriptors: the lookup runs in the GPU hash grid
        self.index = SpatialIndex(self.lmap.xyz, feats, self.desc, 'geometry', z['tuples'], z['hashes'],
                                  None, cKDTree(self.lmap.xyz))
        import torch
        if self.params['vote']['gpu_memory_gb']:     # shared GPU: the caching allocator stays below this
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.params['vote']['gpu_memory_gb'] / total))
        self.engine = VoteFirst(self.index, self.cfg, **self.params['vote'], map_feat=self.lmap.features.get('geom'),
                                map_size=self.lmap.size)
        take = self.params['vote']['query_take'] or self.params['tuple_take']
        self.pool = _map_rule_pool(self.params['query_cap'], take)
        # warm-up (kernel loading, solver handles) on map objects around the first one, so that the
        # first query's time is not inflated
        xy = self.index.xy
        local = xy[np.linalg.norm(xy[:, :2] - xy[0, :2], axis=1) < 50] - xy[0]
        self._run(local, self.pool(local, None, self.desc, self.cfg, 'geometry'))

    def _run(self, x, pool, feat=None, size=None, attempts: int = 6):
        """The engine, retried when the shared GPU runs out of memory (other processes); the result does
        not depend on the attempt. Returns the result and None, or (retries, seconds lost before the
        successful attempt)."""
        import torch
        t0 = time.perf_counter()
        for k in range(attempts):
            t_try = time.perf_counter()
            try:
                res = self.engine.run(x, pool, feat=feat, size=size)
            except (torch.OutOfMemoryError, RuntimeError) as e:
                full = isinstance(e, torch.OutOfMemoryError) or any(w in str(e) for w in ('CUSOLVER', 'CUBLAS', 'out of memory'))
                if not full or k == attempts - 1:
                    raise
                torch.cuda.empty_cache()
                time.sleep(2.0 * (k + 1))
                continue
            return res, ((k, t_try - t0) if k else None)

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        t0 = time.perf_counter()
        lm = self.extract(frame)
        front_wall = time.perf_counter() - t0
        timing = {'frontend_s': lm.extract_s, 'frontend_wall_s': front_wall}
        if len(lm) < self.desc.points + self.cfg.min_extra:
            return Estimate(None, -np.inf, timing, {'text': f'{len(lm)} landmarks'})
        t1 = time.perf_counter()
        x = lm.xyz.astype(np.float64)
        pool = self.pool(x, None, self.desc, self.cfg, 'geometry')
        timing['pool_s'] = time.perf_counter() - t1
        feat = (lm.features.get('geom'), lm.size) if self.engine.uses_features else (None, None)
        res, waited = self._run(x, pool, *feat)
        best, score = decide(res, self.params['vote'])
        timing.update(res.get('timing', {}))
        timing['backend_s'] = time.perf_counter() - t1
        if waited:      # the runner's back-end time includes these waits; subtract them when comparing
            timing.update(oom_retries=float(waited[0]), oom_wait_s=waited[1])
        stats = {k: int(res[k]) for k in ('tuples', 'probes', 'candidates', 'fits', 'groups')}
        debug = {'q_landmarks': lm.xyz, 'text': ' '.join(f'{k}={v}' for k, v in stats.items())}
        if res.get('groups'):
            debug['text'] += f" count={int(res['count'].max())} votes={int(res['votes'][0])}"
        if best is None:
            return Estimate(None, -np.inf, timing, debug)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = res['R'][best], res['t'][best]
        sel = res['match_pose'] == best
        inl = np.zeros(len(x), bool)
        inl[res['match_q'][sel]] = True
        debug.update(q_inlier=inl, matches=np.c_[res['match_q'][sel], res['match_m'][sel]],
                     text=debug['text'] + f" group={best} inliers={int(res['count'][best])} score={score:.1f}")
        return Estimate(T, score, timing, debug)
