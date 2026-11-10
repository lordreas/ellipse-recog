"""Common surface verification and a prerejective feature-first baseline."""
import math
import numpy as np
from scipy.spatial import cKDTree
from ellipse_recog.tuplehash.budget import ComputeBudget
from ellipse_recog.tuplehash.index import fit_rigid


class SurfaceVerifier:
    """Score nonseed support without the uniform-volume Poisson assumption.

    Keeps the best completed hypothesis within the deadline, allowing PR curves
    from fixed-compute outputs. Both geometry and RGB support are required. RGB
    is supplied to every matcher, including geometry-priority controls.
    """
    def __init__(self, index, x, features, cfg, feature_radius=.15):
        self.index, self.query, self.features, self.cfg = index, x, features, cfg
        self.feature_radius = feature_radius
        self.checked = 0
        self.best = None

    def check(self, rotations, translations, qvertices, mvertices, budget):
        for r, t, qv, mv in zip(rotations, translations, qvertices, mvertices):
            if budget.expired: break
            transformed = self.query@r.T+t
            distance, nearest = self.index.map_tree.query(transformed)
            allowed = distance <= self.cfg.verification_radius
            allowed[qv] = False
            allowed &= ~np.isin(nearest, mv)
            color_distance = np.sqrt(np.mean((self.features-self.index.features[nearest])**2, axis=1))
            allowed &= color_distance <= self.feature_radius
            ids = np.flatnonzero(allowed)
            ids = ids[np.argsort(distance[ids])]
            _, keep = np.unique(nearest[ids], return_index=True)
            ids = ids[keep]
            score = len(ids)/max(1, len(self.query)-len(qv))
            self.checked += 1
            if len(ids) < self.cfg.min_extra or budget.expired: continue
            if self.best is not None and score <= self.best['score']: continue
            rr, tt, _ = fit_rigid(self.query[ids], self.index.xy[nearest[ids]])
            # Re-evaluate the refined pose, including feature support and uniqueness.
            dd, nn = self.index.map_tree.query(self.query@rr.T+tt)
            mask = (dd <= self.cfg.verification_radius)
            mask[qv] = False; mask &= ~np.isin(nn, mv)
            mask &= np.sqrt(np.mean((self.features-self.index.features[nn])**2, axis=1)) <= self.feature_radius
            count = len(np.unique(nn[mask])); refined_score = count/max(1, len(self.query)-len(qv))
            if budget.expired: break
            if count >= self.cfg.min_extra and (self.best is None or refined_score > self.best['score']):
                self.best = dict(rotation=rr, translation=tt, score=refined_score,
                                 inliers=count, decision_s=budget.elapsed)
        return None


def query_prerejective(index, x, features, cfg, seconds, verifier, seed=0,
                       feature_radius=.15):
    """Feature ball correspondences + edge prerejection before proper rigid fit.

    Generic features, no normals. Two-point SE(2), three-point SE(3) samples.
    This is a controlled implementation of prerejective RANSAC, not PCL timing.
    """
    budget = ComputeBudget(seconds); rng = np.random.default_rng(seed)
    if not hasattr(index, 'feature_tree'): raise ValueError('Prebuild feature_tree offline')
    hits = index.feature_tree.query_ball_point(features, feature_radius*math.sqrt(features.shape[1]))
    available = np.array([i for i, h in enumerate(hits) if h], int)
    k = x.shape[1]
    fits = samples = rejected = 0
    while not budget.expired and len(available) >= k:
        source, target = [], []
        for _ in range(cfg.batch_size):
            q = rng.choice(available, k, replace=False)
            samples += 1
            # Extend a feature correspondence through geometric compatibility;
            # avoid drawing whole triples blindly from ambiguous feature lists.
            chosen=[]
            for vertex in q:
                possible=np.asarray(hits[vertex],int)
                for prior,target_prior in zip(q[:len(chosen)],chosen):
                    edge=np.linalg.norm(x[vertex]-x[prior])
                    keep=np.abs(np.linalg.norm(index.xy[possible]-index.xy[target_prior],axis=1)-edge)<=4*cfg.noise+.02
                    possible=possible[keep]
                possible=possible[~np.isin(possible,chosen)]
                if not len(possible):break
                dist=np.mean((index.features[possible]-features[vertex])**2,axis=1)
                weights=np.exp(-dist/(2*cfg.feature_bandwidth**2));weights/=weights.sum()
                chosen.append(int(rng.choice(possible,p=weights)))
            if len(chosen)<k:rejected+=1;continue
            m=np.asarray(chosen)
            if len(np.unique(m)) < k: rejected += 1; continue
            a, b = np.triu_indices(k, 1)
            qedge = np.linalg.norm(x[q[a]]-x[q[b]], axis=1)
            medge = np.linalg.norm(index.xy[m[a]]-index.xy[m[b]], axis=1)
            if np.any(qedge < cfg.min_span) or np.any(np.abs(qedge-medge) > 4*cfg.noise+.02):
                rejected += 1; continue
            source.append(q); target.append(m)
        if source and not budget.expired:
            q, m = np.asarray(source), np.asarray(target)
            rr, tt, rms = fit_rigid(x[q], index.xy[m]); fits += len(q)
            keep = rms <= cfg.fit_radius
            verifier.check(rr[keep], tt[keep], q[keep], m[keep], budget)
    return dict(prediction=verifier.best, elapsed_s=budget.elapsed, overrun_s=budget.overrun,
                samples=samples, fits=fits, checks=verifier.checked, prerejected=rejected,
                candidates=sum(map(len, hits)))
