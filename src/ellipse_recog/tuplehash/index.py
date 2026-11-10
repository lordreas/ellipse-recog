"""Shared deadline-limited tuple retrieval, pose voting and verification in 2D/3D.

Literature controls reproduce matching mechanisms on supplied points/features,
not their original keypoint extraction, learned models or complete systems.
"""
from dataclasses import dataclass
from itertools import combinations, product
import math
import numpy as np
from scipy.spatial import cKDTree
from ellipse_recog.tuplehash.budget import ComputeBudget
from ellipse_recog.tuplehash.quad2d import GaussianFeatureKernel, hash_ball_feasible
from ellipse_recog.tuplehash.descriptors import Descriptor, pairs


def fit_rigid(source, target):
    """Batched proper Kabsch fit. Row vectors transform as x @ R.T + t."""
    source, target = np.asarray(source), np.asarray(target)
    sc, tc = source.mean(axis=-2), target.mean(axis=-2)
    s, t = source-sc[...,None,:], target-tc[...,None,:]
    if source.shape[-1] == 2:
        angle = np.arctan2(np.sum(s[...,0]*t[...,1]-s[...,1]*t[...,0],axis=-1),
                           np.sum(s*t,axis=(-1,-2)))
        c, sn = np.cos(angle), np.sin(angle)
        r = np.stack([c,-sn,sn,c],axis=-1).reshape(angle.shape+(2,2))
    else:
        u, _, vt = np.linalg.svd(np.swapaxes(s,-1,-2) @ t)
        v = np.swapaxes(vt,-1,-2)
        sign = np.linalg.det(v @ np.swapaxes(u,-1,-2))
        v = v.copy(); v[...,:,-1] *= sign[...,None]
        r = v @ np.swapaxes(u,-1,-2)
    shift = tc-np.einsum('...ij,...j->...i',r,sc)
    error = np.einsum('...ij,...kj->...ki',r,source)+shift[...,None,:]-target
    rms = np.sqrt(np.mean(np.sum(error*error,axis=-1),axis=-1))
    return r, shift, rms


def rotation_error(a,b):
    d = a.shape[-1]
    trace = np.sum(a*b,axis=(-1,-2))
    cosine = trace/2 if d==2 else (trace-1)/2
    return np.arccos(np.clip(cosine,-1,1))


@dataclass(frozen=True)
class SpatialConfig:
    noise: float = .04
    hash_radius: float = .2
    fit_radius: float = .16
    verification_radius: float = .16
    neighborhood_radius: float = 3.0
    feature_scale: float = 4.0
    feature_bandwidth: float = .08
    translation_tolerance: float = .3
    rotation_tolerance: float = math.radians(5)
    min_span: float = .8
    max_span: float = 4.
    min_extra: int = 6
    min_fraction: float = .5
    log_threshold: float = math.log(1e9)
    max_samples: int = 128
    batch_size: int = 32

    def __post_init__(self):
        for name in ('hash_radius','fit_radius','verification_radius','neighborhood_radius',
                     'feature_scale','feature_bandwidth','translation_tolerance','rotation_tolerance',
                     'min_span','max_span','log_threshold'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError(f'{name} must be positive and finite')
        if self.noise<0 or not math.isfinite(self.noise) or not 0<=self.min_fraction<=1:
            raise ValueError('invalid noise or verification fraction')
        if self.max_span<=self.min_span or self.min_extra<1 or self.batch_size<1 or self.max_samples<1:
            raise ValueError('invalid count or span limits')


def tuple_pool(x, features, desc, cfg, selection='geometry', query=False, budget=None):
    n, k = len(x), desc.points
    if n < k: return np.empty((0,k),int)
    if selection not in ('geometry','features','regular'):
        raise ValueError('unknown selection')
    nn = min(n-1,12 if selection=='features' else k+1)
    _, near = cKDTree(x).query(x,k=nn+1)
    near = np.array([row[row!=i][:nn] for i,row in enumerate(near)])
    chunks = []
    for start in range(0,n,4096):
        if budget is not None and budget.expired: break
        anchor = np.arange(start,min(start+4096,n)); neighbors=near[anchor]
        d2 = np.sum((x[neighbors]-x[anchor,None])**2,axis=-1)
        score = d2.copy()
        if selection=='features':
            score += cfg.feature_scale**2*np.mean((features[neighbors]-features[anchor,None])**2,axis=-1)
        score[d2>cfg.neighborhood_radius**2] = np.inf
        order = np.argsort(score,axis=1,kind='stable')
        neighbors = np.take_along_axis(neighbors,order,axis=1)
        take = min(nn,(k-1 if query else k+1))
        if selection=='regular': take = nn
        combos = np.array(list(combinations(range(take),k-1)))
        subset = neighbors[:,combos]
        tuples = np.concatenate([np.broadcast_to(anchor[:,None,None],subset.shape[:2]+(1,)),subset],axis=-1)
        pts=x[tuples]; ij=pairs(k)
        edges=np.linalg.norm(pts[:,:,ij[:,0]]-pts[:,:,ij[:,1]],axis=-1)
        spans=edges.max(axis=-1)
        valid=(spans>=cfg.min_span)&(spans<=cfg.max_span)
        valid &= (np.linalg.norm(x[subset]-x[anchor,None,None],axis=-1)<=cfg.neighborhood_radius).all(axis=-1)
        if selection=='regular':
            # C2O/LFT-inspired control: prefer near-regular tuples per anchor.
            # This local enumeration is NOT C2O's donut search or exact algorithm.
            quality=np.std(edges,axis=-1)/np.maximum(np.mean(edges,axis=-1),1e-12)
            quality[~valid]=np.inf
            chosen=np.argsort(quality,axis=1)[:,:1 if query else 3]
            tuples=np.take_along_axis(tuples,chosen[:,:,None],axis=1)
            valid=np.take_along_axis(valid,chosen,axis=1)
        chunks.append(np.sort(tuples[valid],axis=1))
    if not chunks: return np.empty((0,k),int)
    result=np.unique(np.concatenate(chunks),axis=0)
    if query and len(result):
        pts=x[result]; ij=pairs(k)
        span=np.linalg.norm(pts[:,ij[:,0]]-pts[:,ij[:,1]],axis=-1).max(axis=1)
        result=result[np.argsort(-span,kind='stable')][:cfg.max_samples]
    return result


@dataclass
class SpatialIndex:
    xy: np.ndarray
    features: np.ndarray
    descriptor: Descriptor
    selection: str
    tuples: np.ndarray
    hashes: np.ndarray
    tree: cKDTree
    map_tree: cKDTree

    @classmethod
    def build(cls,x,features,desc,cfg,selection='geometry',record_bytes_per_point=192):
        x, features=np.asarray(x,float),np.asarray(features,float)
        if x.ndim!=2 or x.shape[1]!=desc.dimension or len(x)!=len(features):
            raise ValueError('invalid coordinate/feature shape')
        if not np.isfinite(x).all() or not np.isfinite(features).all():
            raise ValueError('nonfinite map')
        pool=tuple_pool(x,features,desc,cfg,selection)
        hs,ts=[],[]
        for start in range(0,len(pool),4096):
            t=pool[start:start+4096]; h,order,valid=desc.canonical(x[t])
            hs.append(h[valid]);ts.append(np.take_along_axis(t,order,axis=1)[valid])
        h=np.concatenate(hs) if hs else np.empty((0,desc.width))
        t=np.concatenate(ts) if ts else np.empty((0,desc.points),int)
        limit=int(len(x)*record_bytes_per_point/(8*(desc.width+desc.points)))
        if len(t)>limit:
            chosen=np.sort(np.random.default_rng(2718).choice(len(t),limit,replace=False));h,t=h[chosen],t[chosen]
        return cls(x,features,desc,selection,t,h,cKDTree(h),cKDTree(x))


class ExtraVerifier:
    def __init__(self,index,query,cfg,density=1.):
        self.index,self.query,self.cfg=index,query,cfg
        d=query.shape[1]
        volume=math.pi**(d/2)/math.gamma(d/2+1)*cfg.verification_radius**d
        if density<=0 or not math.isfinite(density):
            raise ValueError('density must be positive')
        self.p0=float(max(-np.expm1(-density*volume),1e-12))
        if self.p0>=.8:
            raise ValueError('background match probability exceeds foreground')
        self.log_hit=math.log(.8/self.p0);self.log_miss=math.log(.2/(1-self.p0))
        self.checked=0

    def check(self,rotations,translations,qvertices,mvertices,budget):
        cfg=self.cfg
        for start in range(0,len(rotations),cfg.batch_size):
            if budget.expired: return None
            rr=rotations[start:start+cfg.batch_size];tt=translations[start:start+cfg.batch_size]
            qv=qvertices[start:start+cfg.batch_size];mv=mvertices[start:start+cfg.batch_size]
            transformed=np.einsum('nij,kj->nki',rr,self.query)+tt[:,None]
            distances,nearest=self.index.map_tree.query(transformed)
            allowed=distances<=cfg.verification_radius
            allowed[np.arange(len(rr))[:,None],qv]=False
            allowed &= ~np.any(nearest[:,:,None]==mv[:,None,:],axis=2)
            targets=np.where(allowed,nearest,len(self.index.xy))
            order=np.lexsort((distances,targets),axis=1)
            sorted_targets=np.take_along_axis(targets,order,axis=1)
            unique=sorted_targets!=len(self.index.xy)
            unique[:,1:] &= sorted_targets[:,1:]!=sorted_targets[:,:-1]
            counts=unique.sum(axis=1);trials=len(self.query)-qv.shape[1]
            score=counts*self.log_hit+(trials-counts)*self.log_miss
            ready=(counts>=max(cfg.min_extra,math.ceil(cfg.min_fraction*trials)))&(score>=cfg.log_threshold)
            self.checked+=len(rr)  # actual computed batch, not logical first-accept count
            if budget.expired: return None
            for i in np.flatnonzero(ready):
                hits=order[i,unique[i]]
                r,t,_=fit_rigid(self.query[hits],self.index.xy[nearest[i,hits]])
                if budget.expired: return None
                return dict(rotation=r,translation=t,score=float(score[i]),inliers=int(counts[i]),
                            decision_s=budget.elapsed)
        return None


class SpatialVotes:
    def __init__(self,cfg):
        self.cfg=cfg;self.cells={};self.clusters=[]

    def add(self,r,t,sample,weight,rms,hyp):
        cell=tuple(np.floor(t/self.cfg.translation_tolerance).astype(int))
        best=None;distance=np.inf
        for offset in product((-1,0,1),repeat=len(t)):
            for i in self.cells.get(tuple(a+b for a,b in zip(cell,offset)),()):
                c=self.clusters[i];dt=np.linalg.norm(t-c['t'])/self.cfg.translation_tolerance
                dr=float(rotation_error(r,c['r']))/self.cfg.rotation_tolerance
                if dt<=1 and dr<=1 and dt*dt+dr*dr<distance: best,distance=i,dt*dt+dr*dr
        if best is None:
            best=len(self.clusters);self.clusters.append(dict(r=r.copy(),t=t.copy(),votes={}))
            self.cells.setdefault(cell,[]).append(best)
        votes=self.clusters[best]['votes'];old=votes.get(sample)
        if old is None or (weight,-rms)>(old[0],-old[1]): votes[sample]=(weight,rms,hyp)

    def best(self):
        if not self.clusters: return None
        c=max(self.clusters,key=lambda c:(sum(v[0] for v in c['votes'].values()),-min(v[1] for v in c['votes'].values())))
        return max(c['votes'].values(),key=lambda v:(v[0],-v[1]))[2]


def query(index,x,features,cfg,method='exhaustive',seconds=None):
    """All preparation is charged. One ball call is atomic; overruns are reported.

    Methods: exhaustive, feature_rank, geometry_vote, feature_vote, feature_gate.
    feature_rank scores the complete retrieved sample before ordered verification.
    feature_gate is the BTC-inspired vertex-feature compatibility control.
    """
    budget=ComputeBudget(seconds)
    if method not in ('exhaustive','feature_rank','geometry_vote','feature_vote','feature_gate'):
        raise ValueError('unknown query method')
    if x.shape[1]!=index.descriptor.dimension or features.shape[1]!=index.features.shape[1]:
        raise ValueError('query dimension mismatch')
    stats=dict(samples=0,probes=0,candidates=0,correspondences=0,fits=0,checks=0,
               prepare_s=0.,lookup_s=0.,fit_s=0.,feature_s=0.,vote_s=0.,verify_s=0.)
    verifier=ExtraVerifier(index,x,cfg);kernel=GaussianFeatureKernel(cfg.feature_bandwidth)
    votes=SpatialVotes(cfg);hypotheses=[];verified=set();prediction=None
    pool=tuple_pool(x,features,index.descriptor,cfg,index.selection,query=True,budget=budget)
    stats['prepare_s']=budget.elapsed
    for sample,quad in enumerate(pool):
        if budget.expired: break
        stats['samples']+=1;t0=budget.elapsed
        hashes,orders=index.descriptor.variants(x[quad],cfg.noise)
        if budget.expired: break
        rows=[];source=[]
        for h,order in zip(hashes,orders):
            if budget.expired: break
            radius=cfg.hash_radius
            if index.descriptor.scale_invariant:
                radius/=max(np.linalg.norm(x[quad[order[1]]]-x[quad[order[0]]]),1e-8)
            if index.descriptor.kind=='astrometry' and index.descriptor.scale_invariant:
                if not hash_ball_feasible(h[None],radius)[0]: continue
            hits=index.tree.query_ball_point(h,radius,return_sorted=True)
            stats['probes']+=1
            if budget.expired: break
            rows.extend(hits);source.extend([quad[order]]*len(hits))
        stats['lookup_s']+=budget.elapsed-t0;stats['candidates']+=len(set(rows))
        stats['correspondences']+=len(rows)
        if budget.expired: break
        if not rows: continue
        rows=np.asarray(rows);source=np.asarray(source)
        colored=method in ('feature_rank','feature_vote','feature_gate')
        if method=='feature_rank' or method=='feature_gate':
            t0=budget.elapsed;weights=kernel(features[source],index.features[index.tuples[rows]])
            stats['feature_s']+=budget.elapsed-t0
            order=np.argsort(-weights,kind='stable') if method=='feature_rank' else np.flatnonzero(weights>=.01)
            rows,source=rows[order],source[order]
        for start in range(0,len(rows),cfg.batch_size):
            if budget.expired: break
            qv=source[start:start+cfg.batch_size];mv=index.tuples[rows[start:start+cfg.batch_size]]
            t0=budget.elapsed;r,t,rms=fit_rigid(x[qv],index.xy[mv]);stats['fit_s']+=budget.elapsed-t0
            stats['fits']+=len(r);keep=rms<=cfg.fit_radius;r,t,rms,qv,mv=r[keep],t[keep],rms[keep],qv[keep],mv[keep]
            if budget.expired: break
            if method in ('exhaustive','feature_rank','feature_gate'):
                t0=budget.elapsed;prediction=verifier.check(r,t,qv,mv,budget);stats['verify_s']+=budget.elapsed-t0
                if prediction is not None: break
            else:
                t0=budget.elapsed;weights=kernel(features[qv],index.features[mv]) if colored else np.ones(len(r))
                stats['feature_s']+=budget.elapsed-t0;t0=budget.elapsed
                for ri,ti,wi,ei,qi,mi in zip(r,t,weights,rms,qv,mv):
                    if budget.expired: break
                    hyp=len(hypotheses);hypotheses.append((ri,ti,qi,mi));votes.add(ri,ti,sample,float(wi),float(ei),hyp)
                stats['vote_s']+=budget.elapsed-t0
        if method in ('geometry_vote','feature_vote') and not budget.expired:
            t0=budget.elapsed;h=votes.best();stats['vote_s']+=budget.elapsed-t0
            if h is not None and h not in verified:
                verified.add(h);r,t,qv,mv=hypotheses[h];t0=budget.elapsed
                prediction=verifier.check(r[None],t[None],qv[None],mv[None],budget);stats['verify_s']+=budget.elapsed-t0
        if prediction is not None: break
    stats['checks']=verifier.checked
    return dict(prediction=prediction,elapsed_s=budget.elapsed,overrun_s=budget.overrun,
                timed_out=budget.expired,budget_s=seconds,**stats)


def query_feature_ransac(index,x,features,cfg,seconds=None,seed=0,feature_radius=.2):
    """Feature-correspondence RANSAC control, no geometric tuple index lookup.

    Exact feature balls, no top-k truncation. Draw three distinct query vertices
    and feature-weighted correspondences; reject repeated map assignments.
    The feature tree must be built offline and supplied on index.feature_tree.
    """
    budget=ComputeBudget(seconds);rng=np.random.default_rng(seed)
    if not hasattr(index,'feature_tree'): raise ValueError('prebuild feature_tree offline')
    verifier=ExtraVerifier(index,x,cfg);matches=[];probabilities=[];available=[]
    candidates=0;attempts=0;prediction=None
    for i,f in enumerate(features):
        if budget.expired: break
        hits=np.asarray(index.feature_tree.query_ball_point(f,feature_radius*np.sqrt(features.shape[1]),return_sorted=True),int)
        if budget.expired: break
        candidates+=len(hits)
        if len(hits):
            error=np.mean((index.features[hits]-f)**2,axis=1)
            logw=-error/(2*cfg.feature_bandwidth**2);w=np.exp(logw-logw.max());w/=w.sum()
            available.append(i);matches.append(hits);probabilities.append(w)
    prepared=budget.elapsed
    while len(available)>=3 and not budget.expired and attempts<100000:
        attempts+=1;chosen=rng.choice(len(available),3,replace=False)
        qv=np.array(available)[chosen]
        mv=np.array([rng.choice(matches[j],p=probabilities[j]) for j in chosen])
        if len(np.unique(mv))<3: continue
        r,t,rms=fit_rigid(x[qv],index.xy[mv])
        if rms>cfg.fit_radius: continue
        prediction=verifier.check(r[None],t[None],qv[None],mv[None],budget)
        if prediction is not None: break
    return dict(prediction=prediction,elapsed_s=budget.elapsed,overrun_s=budget.overrun,
                timed_out=budget.expired,budget_s=seconds,samples=attempts,probes=len(available),
                candidates=candidates,correspondences=candidates,fits=attempts,checks=verifier.checked,
                prepare_s=prepared,lookup_s=prepared,fit_s=0.,feature_s=0.,vote_s=0.,verify_s=0.)
