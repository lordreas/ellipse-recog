"""Paired 2D/3D descriptor and deadline study; resumable per operating point.

Run without simultaneous benchmarks. Index record bytes are matched, not total
process memory. Literature variants are explicitly mechanism adaptations.
"""
import argparse
import csv
from dataclasses import asdict,replace
import hashlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from ellipse_recog.spatial_descriptors import Descriptor
from ellipse_recog.spatial_qpi import (SpatialConfig,SpatialIndex,query,tuple_pool,
    rotation_error,query_feature_ransac)


def save_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def make_map(n,d,seed,layout):
    rng=np.random.default_rng(np.random.SeedSequence([seed,d]))
    side=n**(1/d)
    if layout=='repeated':
        motif_n=12;step=motif_n**(1/d)
        # Complete cells plus a prefix; all motifs share geometry, not features.
        count=math.ceil((n/motif_n)**(1/d));grid=np.indices((count,)*d).reshape(d,-1).T
        grid=(grid-(count-1)/2)*step
        motif=rng.uniform(-.45,.45,(motif_n,d))*step
        x=(grid[:,None]+motif).reshape(-1,d)[:n]
    else:
        x=rng.uniform(-side/2,side/2,(n,d))
        if layout=='surfaces':
            axis=rng.integers(0,d,n);i=np.arange(n)
            x[i,axis]=np.round(x[i,axis]/4)*4
    f=rng.random((n,3))
    # Nested subsets; keep the same local region as map size grows.
    order=np.argsort(np.max(np.abs(x),axis=1),kind='stable')
    return x[order],f[order]


def make_queries(x,f,d,seed,noise,positive,negative,feature_noise=.03):
    rng=np.random.default_rng(np.random.SeedSequence([seed,d,391]))
    volume=math.pi**(d/2)/math.gamma(d/2+1);radius=(60/volume)**(1/d)
    tree=cKDTree(x);out=[]
    for i in range(positive+negative):
        center=rng.uniform(-2,2,d)
        ids=np.asarray(tree.query_ball_point(center,radius),int)
        ids=ids[rng.random(len(ids))>=.1]
        if i<positive:
            world=x[ids];features=f[ids]
        else:
            count=max(25,len(ids));world=rng.normal(size=(count,d))
            world/=np.linalg.norm(world,axis=1)[:,None]
            world*=radius*rng.random(count)[:,None]**(1/d);world+=center
            features=rng.random((count,3));ids=np.full(count,-1)
        if d==3: r=Rotation.random(random_state=rng).as_matrix()
        else:
            a=rng.uniform(-np.pi,np.pi);r=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        q=(world-center)@r+rng.normal(0,noise,world.shape)
        qf=np.clip(features+rng.normal(0,feature_noise,features.shape),0,1)
        out.append(dict(x=q,f=qf,ids=ids,rotation=r,translation=center,positive=i<positive))
    return out


def calibrate(desc,noise,seed=991):
    """Independent-map, conditional-on-same-tuple radius calibration + held-out audit."""
    x,f=make_map(3000,desc.dimension,seed,'uniform');cfg=SpatialConfig(noise=noise)
    pool=tuple_pool(x,f,desc,cfg)
    rng=np.random.default_rng(seed+83)
    chosen=pool[rng.choice(len(pool),min(600,len(pool)),replace=False)]
    hashes,orders,valid=desc.canonical(x[chosen]);chosen,hashes,orders=chosen[valid],hashes[valid],orders[valid]
    distances=[];miss=0
    for points,h,order in zip(x[chosen],hashes,orders):
        noisy=points+rng.normal(0,noise,points.shape)
        hs,os=desc.variants(noisy,noise)
        same=np.all(os==order,axis=1)
        if same.any():
            error=float(np.min(np.linalg.norm(hs[same]-h,axis=1)))
            if desc.scale_invariant:
                error*=np.linalg.norm(noisy[order[1]]-noisy[order[0]])
            distances.append(error)
        else: distances.append(None);miss+=1
    split=len(distances)//2;train=[v for v in distances[:split] if v is not None]
    radius=max(1e-5,float(np.quantile(train,.99)))
    test=distances[split:]
    return radius,dict(descriptor=desc.name,noise=noise,hash_width=desc.width,
        radius=radius,calibration_pairs=split,audit_pairs=len(test),
        audit_retrieval=sum(v is not None and v<=radius for v in test)/len(test),
        missing_order_fraction=miss/len(distances),target_conditional_retrieval=.99,
        note='Independent tuple pairs; normalized descriptor radius is divided by query base length. Selection/storage repeatability excluded.')


def profiles(d):
    out=[]
    descriptors=[Descriptor('frame',d,4),Descriptor('edges',d,4),Descriptor('frame',d,4,True),
                 Descriptor('frame',d,5),Descriptor('edges',d,3)]
    if d==2: descriptors.insert(0,Descriptor('astrometry',2,4,True))
    for desc in descriptors:
        for method in ('exhaustive','geometry_vote','feature_vote','feature_rank'):
            out.append((desc,'geometry',method,desc.name+'/'+method))
    desc=Descriptor('frame',d,4)
    for method in ('feature_vote','feature_rank'):
        out.append((desc,'features',method,'feature_selection/'+method))
    out.append((Descriptor('edges',d,3),'geometry','feature_gate','BTC-inspired triangle+features'))
    if d==3: out.append((Descriptor('edges',3,4),'regular','exhaustive','C2O-inspired regular tetrahedra'))
    out.append((desc,'geometry','feature_ransac','feature-correspondence RANSAC'))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('data/benchmarks/spatial_compute'))
    p.add_argument('--seeds',default='410,420');p.add_argument('--sizes',default='10000,100000')
    p.add_argument('--noise',default='.04,.08');p.add_argument('--budgets-ms',default='5,20,100')
    p.add_argument('--layouts',default='uniform,surfaces,repeated')
    p.add_argument('--positive',type=int,default=6);p.add_argument('--negative',type=int,default=2)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cache=a.out/'cases';cache.mkdir(exist_ok=True)
    seeds=list(map(int,a.seeds.split(',')));sizes=list(map(int,a.sizes.split(',')));noises=list(map(float,a.noise.split(',')));budgets=list(map(float,a.budgets_ms.split(',')))
    manifest=vars(a).copy();manifest['out']=str(a.out)
    manifest.update(record_bytes_per_point=192,feature_noise=.03,max_samples=128,platform=platform.platform(),
        radius='99th percentile of independent clean/noisy matching tuple distances; normalized hashes use radius/base-length. Up to 300 calibration + 300 audit pairs',
        deadline='Cooperative actual stop. No late verification accepted. Atomic ball-query overrun reported.',
        baseline_note='C2O/BTC-inspired matching controls on supplied points/RGB, not upstream reproductions.',
        verification_note='Uniform Poisson likelihood plus >=50% nonseed matches; approximate on surfaces/repeated layouts.')
    source_files=[Path('src/ellipse_recog')/s for s in ('spatial_qpi.py','spatial_descriptors.py','compute_budget.py')]+[Path(__file__)]
    manifest['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}
    path=a.out/'config.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError('config/source changed; choose a new output directory')
    save_json(path,manifest);all_rows=[];builds=[];audits=[];radii={}
    for d in (2,3):
        for desc in dict.fromkeys(v[0] for v in profiles(d)):
            for noise in noises:
                radius,audit=calibrate(desc,noise);radii[desc,noise]=radius;audits.append(audit)
    save_json(a.out/'descriptor_audit.json',audits)
    print('Radius calibration complete',flush=True)
    for seed in seeds:
      for d in (2,3):
       for layout in a.layouts.split(','):
        x,f=make_map(max(sizes),d,seed,layout)
        for size in sizes:
         if layout!='uniform' and size!=max(sizes): continue
         xx,ff=x[:size],f[:size];cfg0=SpatialConfig()
         indices={}
         wanted=profiles(d)
         if layout!='uniform':
            wanted=[p for p in wanted if not p[0].scale_invariant and p[2]!='geometry_vote']
         for desc,selection in dict.fromkeys((v[0],v[1]) for v in wanted):
            t0=perf_counter();index=SpatialIndex.build(xx,ff,desc,cfg0,selection)
            indices[desc,selection]=index
            builds.append(dict(seed=seed,dimension=d,layout=layout,size=size,descriptor=desc.name,selection=selection,
                seconds=perf_counter()-t0,records=len(index.tuples),record_bytes=index.tuples.nbytes+index.hashes.nbytes))
         feature_tree=cKDTree(ff)
         for noise in noises:
          if layout!='uniform' and noise!=max(noises): continue
          queries=make_queries(xx,ff,d,seed,noise,a.positive,a.negative)
          tag=f's{seed}_d{d}_{layout}_n{size}_p{noise:g}';case_path=cache/f'{tag}.json'
          if case_path.exists(): all_rows.extend(json.loads(case_path.read_text()));print('cached',tag,flush=True);continue
          rows=[]
          # Ground-truth tuple overlap is evaluation-only, outside timing.
          overlap={}
          for desc,selection,index in [(k[0],k[1],v) for k,v in indices.items()]:
            keys={tuple(sorted(t)) for t in index.tuples}
            for qid,q in enumerate(queries):
                if not q['positive']: overlap[desc,selection,qid]=None;continue
                pool=tuple_pool(q['x'],q['f'],desc,replace(cfg0,noise=noise),selection,query=True)
                hits=[tuple(sorted(q['ids'][t])) in keys for t in pool]
                overlap[desc,selection,qid]=dict(fraction=float(np.mean(hits)) if hits else 0,
                                                any8=any(hits[:8]),any_all=any(hits))
          for qid,q in enumerate(queries):
            jobs=[(profile,ms) for profile in wanted for ms in budgets]
            rng=np.random.default_rng(seed+qid)
            for j in rng.permutation(len(jobs)):
                (desc,selection,method,label),ms=jobs[j];index=indices[desc,selection]
                cfg=replace(cfg0,noise=noise,hash_radius=radii[desc,noise],fit_radius=max(.04,4*noise),verification_radius=max(.04,4*noise))
                if method=='feature_ransac':
                    index.feature_tree=feature_tree
                    result=query_feature_ransac(index,q['x'],q['f'],replace(cfg,feature_bandwidth=.03),
                                                ms/1000,seed=qid,feature_radius=.09)
                else: result=query(index,q['x'],q['f'],cfg,method,ms/1000)
                pred=result.pop('prediction');dt=dr=None
                if pred is not None and q['positive']:
                    dt=float(np.linalg.norm(pred['translation']-q['translation']))
                    dr=float(np.degrees(rotation_error(pred['rotation'],q['rotation'])))
                ov=overlap[desc,selection,qid]
                rows.append(dict(seed=seed,dimension=d,layout=layout,size=size,noise=noise,feature_noise=.03,
                    query=qid,positive=q['positive'],query_points=len(q['x']),descriptor=desc.name,selection=selection,
                    method=method,label=label,budget_ms=ms,accepted=pred is not None,
                    correct=dt is not None and dt<=.5 and dr<=5,translation_error=dt,rotation_error=dr,
                    decision_s=pred['decision_s'] if pred else None,hash_radius=cfg.hash_radius,
                    tuple_overlap=ov['fraction'] if ov else None,repeatable8=ov['any8'] if ov else None,
                    repeatable_all=ov['any_all'] if ov else None,**result))
          save_json(case_path,rows);all_rows.extend(rows)
          print(tag,'done',len(all_rows),flush=True)
          with (a.out/'results.csv').open('w') as fhandle:
            writer=csv.DictWriter(fhandle,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
         save_json(a.out/'index_builds.json',builds)
    with (a.out/'results.csv').open('w') as fhandle:
        writer=csv.DictWriter(fhandle,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    save_json(a.out/'complete.json',dict(rows=len(all_rows),seeds=seeds))

if __name__=='__main__': main()
