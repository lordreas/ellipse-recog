"""Lazy exact-ball feature-first baseline for large/noisy feature spaces."""
import math
import numpy as np
from ellipse_recog.tuplehash.budget import ComputeBudget
from ellipse_recog.tuplehash.index import fit_rigid


def query_feature_first(index,x,features,cfg,seconds,verifier,seed=0,feature_radius=.15):
    budget=ComputeBudget(seconds);rng=np.random.default_rng(seed)
    hits={};k=x.shape[1];samples=fits=rejected=0
    while not budget.expired and len(x)>=k:
        source,target=[],[]
        for _ in range(min(8,cfg.batch_size)):
            if budget.expired:break
            q=rng.choice(len(x),k,replace=False);samples+=1;chosen=[]
            for vertex in q:
                if budget.expired:break
                vertex=int(vertex)
                if vertex not in hits:
                    # Cache complete balls only for points actually sampled.
                    hits[vertex]=np.asarray(index.feature_tree.query_ball_point(
                        features[vertex],feature_radius*math.sqrt(features.shape[1])),int)
                if budget.expired:break
                possible=hits[vertex]
                for prior,target_prior in zip(q[:len(chosen)],chosen):
                    edge=np.linalg.norm(x[vertex]-x[prior])
                    possible=possible[np.abs(np.linalg.norm(index.xy[possible]-index.xy[target_prior],axis=1)-edge)<=4*cfg.noise+.02]
                possible=possible[~np.isin(possible,chosen)]
                if not len(possible):break
                dist=np.mean((index.features[possible]-features[vertex])**2,axis=1)
                weights=np.exp(-dist/(2*cfg.feature_bandwidth**2));weights/=weights.sum()
                chosen.append(int(rng.choice(possible,p=weights)))
            if len(chosen)<k:rejected+=1;continue
            m=np.asarray(chosen);a,b=np.triu_indices(k,1)
            qe=np.linalg.norm(x[q[a]]-x[q[b]],axis=1)
            me=np.linalg.norm(index.xy[m[a]]-index.xy[m[b]],axis=1)
            if np.any(qe<cfg.min_span) or np.any(np.abs(qe-me)>4*cfg.noise+.02):
                rejected+=1;continue
            source.append(q);target.append(m)
        if source and not budget.expired:
            q,m=np.asarray(source),np.asarray(target)
            rr,tt,rms=fit_rigid(x[q],index.xy[m]);fits+=len(q);keep=rms<=cfg.fit_radius
            verifier.check(rr[keep],tt[keep],q[keep],m[keep],budget)
    return dict(prediction=verifier.best,elapsed_s=budget.elapsed,overrun_s=budget.overrun,
                samples=samples,fits=fits,checks=verifier.checked,prerejected=rejected,
                candidates=sum(map(len,hits.values())),feature_probes=len(hits))
