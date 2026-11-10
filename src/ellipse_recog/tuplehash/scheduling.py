"""Best-first verification interleaved with additional tuple retrieval.

A quantum bounds verification work between new samples, not ball result count.
All retrieved candidates remain queued; after sampling, the queue is drained.
"""
import heapq
import numpy as np
from ellipse_recog.tuplehash.budget import ComputeBudget
from ellipse_recog.tuplehash.quad2d import GaussianFeatureKernel, hash_ball_feasible
from ellipse_recog.tuplehash.index import ExtraVerifier, tuple_pool, fit_rigid


def query_best_first(index,x,features,cfg,seconds=None,*,colored=True,quantum=8,
                     verifier=None, pool_factory=None, kernel=None):
    # Boreas port: `kernel` makes the feature similarity pluggable (default unchanged).
    if quantum<1: raise ValueError('quantum must be positive')
    budget=ComputeBudget(seconds)
    stats=dict(samples=0,probes=0,candidates=0,correspondences=0,fits=0,checks=0,
               prepare_s=0.,lookup_s=0.,fit_s=0.,feature_s=0.,vote_s=0.,verify_s=0.)
    verifier=ExtraVerifier(index,x,cfg) if verifier is None else verifier
    kernel=GaussianFeatureKernel(cfg.feature_bandwidth) if kernel is None else kernel
    make_pool=tuple_pool if pool_factory is None else pool_factory
    pool=make_pool(x,features,index.descriptor,cfg,index.selection,query=True,budget=budget)
    stats['prepare_s']=budget.elapsed
    queues=[];heap=[];prediction=None

    def verify_next(limit):
        qv,mv=[],[]
        for _ in range(limit):
            if not heap or budget.expired: break
            _,_,qid,offset=heapq.heappop(heap)
            source,target,priority,dist=queues[qid]
            qv.append(source[offset]);mv.append(target[offset]);offset+=1
            if offset<len(source):heapq.heappush(heap,(priority[offset],dist[offset],qid,offset))
        if not qv or budget.expired:return None
        qv,mv=np.asarray(qv),np.asarray(mv)
        t0=budget.elapsed;r,t,rms=fit_rigid(x[qv],index.xy[mv]);stats['fit_s']+=budget.elapsed-t0
        stats['fits']+=len(r);keep=rms<=cfg.fit_radius
        if budget.expired:return None
        t0=budget.elapsed;pred=verifier.check(r[keep],t[keep],qv[keep],mv[keep],budget)
        stats['verify_s']+=budget.elapsed-t0
        return pred

    for quad in pool:
        if budget.expired:break
        stats['samples']+=1;t0=budget.elapsed
        hashes,orders=index.descriptor.variants(x[quad],cfg.noise)
        rows=[];source=[];dist=[]
        for h,order in zip(hashes,orders):
            if budget.expired:break
            radius=cfg.hash_radius
            if index.descriptor.scale_invariant:
                radius/=max(np.linalg.norm(x[quad[order[1]]]-x[quad[order[0]]]),1e-8)
            if index.descriptor.kind=='astrometry' and index.descriptor.scale_invariant:
                if not hash_ball_feasible(h[None],radius)[0]:continue
            hits=index.tree.query_ball_point(h,radius,return_sorted=True);stats['probes']+=1
            if budget.expired:break
            rows.extend(hits);source.extend([quad[order]]*len(hits))
            dist.extend(np.linalg.norm(index.hashes[hits]-h,axis=1)/radius)
        stats['lookup_s']+=budget.elapsed-t0;stats['candidates']+=len(set(rows));stats['correspondences']+=len(rows)
        if budget.expired:break
        if rows:
            rows,source,dist=np.asarray(rows),np.asarray(source),np.asarray(dist)
            t0=budget.elapsed
            priority=-kernel(features[source],index.features[index.tuples[rows]]) if colored else dist
            order=np.lexsort((dist,priority))
            queues.append((source[order],index.tuples[rows[order]],priority[order],dist[order]))
            qid=len(queues)-1;heapq.heappush(heap,(priority[order[0]],dist[order[0]],qid,0))
            stats['feature_s']+=budget.elapsed-t0
        prediction=verify_next(quantum)
        if prediction is not None:break
    while prediction is None and heap and not budget.expired:
        prediction=verify_next(cfg.batch_size)
    stats['checks']=verifier.checked
    return dict(prediction=prediction,elapsed_s=budget.elapsed,overrun_s=budget.overrun,
                timed_out=budget.expired,budget_s=seconds,queued_remaining=sum(len(q[0]) for q in queues)-stats['fits'],**stats)
