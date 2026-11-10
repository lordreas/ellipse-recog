"""Forest-only descriptor and strategy study with fresh, held-out worlds."""
import argparse,csv,hashlib,json,time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from ellipse_recog.synthetic.forest import Forest, forest_queries
from ellipse_recog.synthetic.forest_matching import SurfaceVerifier, query_prerejective
from ellipse_recog.synthetic.donut_selection import build_donut_index, donut_pool
from ellipse_recog.tuplehash.index import SpatialConfig, SpatialIndex, tuple_pool, rotation_error
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.tuplehash.scheduling import query_best_first


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def config(noise):
    return SpatialConfig(noise=noise,min_span=.3,max_span=4.,neighborhood_radius=3.,
                         max_samples=128,fit_radius=max(.05,4*noise),verification_radius=max(.18,4*noise))


def calibration(desc,noise):
    w=Forest.create(8,6019);c=w.sample();x=c['x'] if desc.dimension==3 else c['x'][:,[0,2]]
    cfg=config(noise);pool=tuple_pool(x,c['f'],desc,cfg)
    rng=np.random.default_rng(6029);pool=pool[rng.choice(len(pool),min(400,len(pool)),replace=False)]
    hashes,orders,valid=desc.canonical(x[pool]);errors=[];miss=0
    for t,h,order in zip(pool[valid],hashes[valid],orders[valid]):
        noisy=x[t]+rng.normal(0,noise,(desc.points,desc.dimension))
        hs,os=desc.variants(noisy,noise);same=np.all(os==order,axis=1)
        if np.any(same):errors.append(float(np.min(np.linalg.norm(hs[same]-h,axis=1))))
        else:errors.append(None);miss+=1
    split=len(errors)//2;radius=float(np.quantile([e for e in errors[:split] if e is not None],.99))
    return dict(descriptor=desc.name,noise=noise,radius=radius,train=split,audit=len(errors)-split,
                coverage=np.mean([e is not None and e<=radius for e in errors[split:]]),ordering_misses=miss)


def profiles(d,short=False):
    out=[]
    for kind,k in [('edges',3),('edges',4),('frame',4),('frame',5)]:
        desc=Descriptor(kind,d,k)
        for priority in (False,True):
            if short and not priority:continue
            out.append((desc,'geometry',priority,desc.name+('/feature' if priority else '/geometry')))
    if not short:
        for k in (4,5):out.append((Descriptor('frame',d,k),'features',True,f'frame{k}_feature_selection'))
        if d==3:out.append((Descriptor('edges',3,4),'donut',True,'C2O-construction/common-queue'))
    out.append((Descriptor('frame',d,4),'geometry',True,'prerejective_RGB'))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('data/benchmarks/forest'))
    p.add_argument('--seeds',default='7301,7302,7303');p.add_argument('--trees',default='16,64')
    p.add_argument('--positive',type=int,default=12);p.add_argument('--negative',type=int,default=12)
    p.add_argument('--budgets',default='.1,.5');p.add_argument('--stress',action='store_true')
    p.add_argument('--dimensions',default='3');p.add_argument('--points-per-tree',type=int,default=512)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),*Path('src/ellipse_recog').rglob('*.py')]
    manifest={**vars(a),'out':str(a.out),'source_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
              'verification':'Best completed nonseed geometry+RGB support; no Poisson model. All methods receive RGB verification.',
              'feature_radius':'.12 minimum or 3*feature_noise RMS/channel',
              'scoring':'All methods retain best completed hypothesis; PR thresholds applied after fixed-compute runs.'}
    old=a.out/'config.json'
    if old.exists() and json.loads(old.read_text())!=manifest:raise RuntimeError('Changed experiment; use a new output directory')
    save(old,manifest)
    seeds=list(map(int,a.seeds.split(',')));sizes=list(map(int,a.trees.split(',')))
    dimensions=list(map(int,a.dimensions.split(',')));budgets=list(map(float,a.budgets.split(',')))
    conditions=[('standard',.04,.03,False,False)]
    if a.stress:conditions += [('position_noise',.08,.03,False,False),('feature_noise',.04,.15,False,False),
                               ('resampled',.04,.03,True,False),('repeated',.04,.03,False,True)]
    audits={}
    for d in dimensions:
        for desc in dict.fromkeys(x[0] for x in profiles(d)):
            for noise in sorted(set(v[1] for v in conditions)):
                audits[desc.name,noise]=calibration(desc,noise)
    save(a.out/'calibration.json',list(audits.values()));print('calibrated',flush=True)
    rows=[];builds=json.loads((a.out/'index_builds.json').read_text()) if (a.out/'index_builds.json').exists() else []
    for seed in seeds:
      for count in sizes:
       for condition,noise,feature_noise,resample,repeated in conditions:
        if condition!='standard' and count!=max(sizes):continue
        world=Forest.create(count,seed,repeated);cloud=world.sample(a.points_per_tree)
        for d in dimensions:
         tag=f'{seed}_{count}_{d}_{condition}';path=a.out/'cases'/f'{tag}.json'
         if path.exists():rows.extend(json.loads(path.read_text()));continue
         x=cloud['x'] if d==3 else cloud['x'][:,[0,2]];features=cloud['f'];cfg=config(noise)
         qs=forest_queries(world,cloud,a.positive,a.negative,seed+191,noise,feature_noise,resample=resample,dimension=d)
         wanted=profiles(d,short=condition!='standard');indices={}
         for desc,selection in dict.fromkeys((v[0],v[1]) for v in wanted):
            start=time.perf_counter()
            idx=build_donut_index(x,features,desc,cfg) if selection=='donut' else SpatialIndex.build(x,features,desc,cfg,selection)
            idx.feature_tree=cKDTree(features);indices[desc,selection]=idx
            builds.append(dict(case=tag,descriptor=desc.name,selection=selection,seconds=time.perf_counter()-start,
                               records=len(idx.hashes),record_bytes=idx.hashes.nbytes+idx.tuples.nbytes))
         part=[]
         for qi,q in enumerate(qs):
          jobs=[(v,b) for v in wanted for b in budgets]
          for j in np.random.default_rng(seed+qi).permutation(len(jobs)):
            (desc,selection,colored,label),seconds=jobs[j];idx=indices[desc,selection]
            cc=replace(cfg,hash_radius=audits[desc.name,noise]['radius'])
            if resample:cc=replace(cc,verification_radius=max(.35,cc.verification_radius))
            feature_radius=max(.12,3*feature_noise)
            verifier=SurfaceVerifier(idx,q['x'],q['f'],cc,feature_radius)
            if label=='prerejective_RGB':
                result=query_prerejective(idx,q['x'],q['f'],cc,seconds,verifier,seed=qi,feature_radius=feature_radius)
            else:
                result=query_best_first(idx,q['x'],q['f'],cc,seconds,colored=colored,quantum=8,
                        verifier=verifier,pool_factory=donut_pool if selection=='donut' else None)
                result['prediction']=verifier.best
            pred=result.pop('prediction');dt=dr=None
            if pred is not None and q['positive']:
                dt=float(np.linalg.norm(pred['translation']-q['translation']));dr=float(np.degrees(rotation_error(pred['rotation'],q['rotation'])))
            part.append(dict(seed=seed,trees=count,map_points=len(x),dimension=d,condition=condition,noise=noise,
                feature_noise=feature_noise,resampled=resample,query=qi,positive=q['positive'],query_points=len(q['x']),
                method=label,budget_ms=seconds*1000,score=pred['score'] if pred else 0.,
                translation_error=dt,rotation_error=dr,correct=dt is not None and dt<=.5 and dr<=5,
                decision_s=pred['decision_s'] if pred else None,**result))
          if qi%8==0:print(tag,'query',qi,'/',len(qs),flush=True)
         save(path,part);rows.extend(part);print(tag,'done',len(rows),flush=True)
         save(a.out/'index_builds.json',builds)
         with (a.out/'results.csv').open('w') as f:
            fields=list(dict.fromkeys(k for r in rows for k in r));writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    save(a.out/'complete.json',dict(rows=len(rows)))

if __name__=='__main__':main()
