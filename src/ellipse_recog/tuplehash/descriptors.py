"""Geometric tuple descriptors for 2D/3D, with explicit vertex correspondences.

All queries are radius queries. The canonical frame removes proper rotation and
translation only; optional scale normalization is an explicit ablation.
"""
from dataclasses import dataclass
from itertools import combinations, permutations
from functools import lru_cache
import numpy as np
from ellipse_recog.tuplehash.quad2d import canonical_quad_batch, quad_query_variants


@lru_cache(None)
def pairs(n):
    return np.array(list(combinations(range(n), 2)))


@lru_cache(None)
def orders(n):
    return np.array(list(permutations(range(n))), dtype=int)


@dataclass(frozen=True)
class Descriptor:
    kind: str = 'frame'
    dimension: int = 3
    points: int = 4
    scale_invariant: bool = False

    def __post_init__(self):
        if self.dimension not in (2, 3) or self.points not in (3, 4, 5):
            raise ValueError('support dimensions 2/3 and tuples of 3/4/5 points')
        if self.kind not in ('frame', 'edges', 'astrometry'):
            raise ValueError('unknown descriptor')
        if self.kind == 'astrometry' and (self.dimension, self.points) != (2, 4):
            raise ValueError('Astrometry requires four 2D points')

    @property
    def width(self):
        if self.kind == 'astrometry': return 4 if self.scale_invariant else 5
        if self.kind == 'edges': return self.points*(self.points-1)//2 - int(self.scale_invariant)
        return self.dimension*self.points-self.dimension*(self.dimension+1)//2-int(self.scale_invariant)

    @property
    def name(self):
        return f'{self.kind}{self.points}_{self.dimension}d_' + ('scale' if self.scale_invariant else 'metric')

    def encode_ordered(self, p):
        p = np.asarray(p, float)
        if p.ndim == 2: p = p[None]
        if len(p) == 0:
            return np.empty((0,self.width)), np.empty(0,bool)
        ab = p[:, 1]-p[:, 0]
        length = np.linalg.norm(ab, axis=1)
        valid = np.isfinite(p).all(axis=(1,2)) & (length > 1e-8)
        u = ab / np.maximum(length[:,None], 1e-30)
        if self.kind == 'edges':
            ij = pairs(self.points)
            h = np.linalg.norm(p[:,ij[:,0]]-p[:,ij[:,1]], axis=2)
            if self.scale_invariant: h = h[:,1:] / np.maximum(length[:,None], 1e-30)
            return h, valid
        rel = p[:,2:]-p[:,None,0]
        along = np.einsum('nki,ni->nk', rel, u)
        if self.dimension == 2:
            v = np.stack([-u[:,1], u[:,0]], axis=1)
            across = np.einsum('nki,ni->nk', rel, v)
            h = np.stack([along, across], axis=-1).reshape(len(p), -1)
        else:
            perpendicular = rel[:,0] - along[:,0,None]*u
            height = np.linalg.norm(perpendicular, axis=1)
            valid &= height > 1e-6*length
            v = perpendicular / np.maximum(height[:,None], 1e-30)
            w = np.cross(u, v)
            coords = np.stack([along, np.einsum('nki,ni->nk',rel,v),
                               np.einsum('nki,ni->nk',rel,w)], axis=-1)
            h = np.concatenate([coords[:,0,:2], coords[:,1:].reshape(len(p),-1)], axis=1)
        if self.scale_invariant: h = h / np.maximum(length[:,None], 1e-30)
        else: h = np.column_stack([length, h])
        return h, valid

    def canonical(self, p):
        p = np.asarray(p, float)
        if p.ndim != 3 or p.shape[1:] != (self.points,self.dimension):
            raise ValueError('incorrect tuple shape')
        if len(p) == 0:
            return np.empty((0,self.width)), np.empty((0,self.points),int), np.empty(0,bool)
        if self.kind == 'astrometry':
            h, order, valid = canonical_quad_batch(p)
            if not self.scale_invariant:
                pp = np.take_along_axis(p, order[:,:,None], axis=1)
                h = np.column_stack([np.linalg.norm(pp[:,1]-pp[:,0],axis=1),h])
            return h, order, valid
        dist = np.linalg.norm(p[:,:,None]-p[:,None,:], axis=-1)
        ij = pairs(self.points); row = np.arange(len(p))
        base = ij[np.argmax(dist[:,ij[:,0],ij[:,1]], axis=1)].copy()
        sums = dist.sum(axis=2)
        flip = sums[row,base[:,0]] > sums[row,base[:,1]]
        base[flip] = base[flip,::-1]
        remaining = np.array([[j for j in range(self.points) if j not in ab] for ab in base], dtype=int).reshape(len(p),self.points-2)
        # C maximizes its distance from the base in 3D; in 2D order by distance to A.
        if self.dimension == 3:
            u = p[row,base[:,1]]-p[row,base[:,0]]
            u /= np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-30)
            rel = p[row[:,None],remaining]-p[row,base[:,0]][:,None]
            height = np.linalg.norm(rel-np.einsum('nki,ni->nk',rel,u)[:,:,None]*u[:,None],axis=2)
            c = np.argmax(height,axis=1)
            remaining = np.array([[r[j]]+[v for k,v in enumerate(r) if k!=j] for r,j in zip(remaining,c)],dtype=int).reshape(len(p),self.points-2)
            if self.points > 4:
                rest = remaining[:,1:]
                sort = np.argsort(dist[row[:,None],base[:,0,None],rest],axis=1,kind='stable')
                remaining[:,1:] = np.take_along_axis(rest,sort,axis=1)
        else:
            sort = np.argsort(dist[row[:,None],base[:,0,None],remaining],axis=1,kind='stable')
            remaining = np.take_along_axis(remaining,sort,axis=1)
        order = np.column_stack([base,remaining])
        h, valid = self.encode_ordered(np.take_along_axis(p,order[:,:,None],axis=1))
        valid &= (dist[:,ij[:,0],ij[:,1]] > 1e-8).all(axis=1)
        return h, order, valid

    def variants(self, p, noise, radius=None):
        if self.kind == 'astrometry':
            h, order = quad_query_variants(p,noise,radius=radius if self.scale_invariant else None)
            if not self.scale_invariant:
                h = np.column_stack([np.linalg.norm(p[order[:,1]]-p[order[:,0]],axis=1),h])
            return h, order
        order = orders(self.points)
        pp = p[order]
        dist = np.linalg.norm(pp[:,:,None]-pp[:,None,:], axis=-1)
        longest = dist.max(axis=(1,2)); slack = 6*noise+1e-10
        good = dist[:,0,1] >= longest-slack
        sums = dist.sum(axis=2)
        good &= sums[:,0] <= sums[:,1]+self.points*slack
        start = 2
        if self.dimension == 3:
            u = pp[:,1]-pp[:,0]; u /= np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-30)
            rel = pp[:,2:]-pp[:,None,0]
            height = np.linalg.norm(rel-np.einsum('nki,ni->nk',rel,u)[:,:,None]*u[:,None],axis=2)
            good &= height[:,0] >= height.max(axis=1)-slack
            start = 3
        for j in range(start,self.points-1):
            good &= dist[:,0,j] <= dist[:,0,j+1]+slack
        order = order[good]
        h, valid = self.encode_ordered(p[order])
        return h[valid], order[valid]
