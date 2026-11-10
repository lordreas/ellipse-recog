"""Focused 3D scheduling comparison on the same synthetic cohort.

Reruns comparison methods in the same timing session. Existing study data are
not overwritten. This experiment changes scheduling only (plus a five-point
feature-selection profile), using the original independent radius calibration.
"""
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from run_spatial_study import make_map,make_queries,save_json
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.tuplehash.index import SpatialConfig,SpatialIndex,query,rotation_error
from ellipse_recog.tuplehash.scheduling import query_best_first


def main():
    root=Path('data/benchmarks/spatial_scheduling');root.mkdir(parents=True,exist_ok=True)
    audits=json.loads(Path('data/benchmarks/spatial_compute/descriptor_audit.json').read_text())
    radii={(r['descriptor'],r['noise']):r['radius'] for r in audits}
    sources=list(Path('src/ellipse_recog/tuplehash').glob('*.py'))+[Path('src/ellipse_recog/tuplehash/budget.py'),Path('src/ellipse_recog/synthetic/qpi.py'),Path(__file__),Path('scripts/synthetic/run_spatial_study.py')]
    manifest=dict(seeds=[410,420],dimensions=[3],size=100000,noise=[.04,.08],budgets_ms=[20,100,500],
        positive=6,negative=2,record_bytes_per_point=192,
        methods=['exhaustive','feature_rank','feature_vote','queue_geometry8','queue_feature4','queue_feature16'],
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    path=root/'config.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('config/source changed')
    save_json(path,manifest);rows=[]
    for seed in manifest['seeds']:
      x,f=make_map(100000,3,seed,'uniform')
      for n in (4,5):
       desc=Descriptor('frame',3,n)
       for selection in ('geometry','features'):
        cfg0=SpatialConfig();index=SpatialIndex.build(x,f,desc,cfg0,selection)
        for noise in manifest['noise']:
         case=root/f's{seed}_k{n}_{selection}_p{noise:g}.json'
         if case.exists():rows.extend(json.loads(case.read_text()));continue
         queries=make_queries(x,f,3,seed,noise,6,2)
         cfg=replace(cfg0,noise=noise,hash_radius=radii[desc.name,noise],fit_radius=4*noise,verification_radius=4*noise)
         part=[]
         for qid,q in enumerate(queries):
          jobs=[(m,b) for m in manifest['methods'] for b in manifest['budgets_ms']]
          for j in np.random.default_rng(seed+qid).permutation(len(jobs)):
           method,ms=jobs[j]
           if method.startswith('queue'):
            out=query_best_first(index,q['x'],q['f'],cfg,ms/1000,colored='feature' in method,
                                 quantum=4 if method.endswith('4') else (16 if method.endswith('16') else 8))
           else:out=query(index,q['x'],q['f'],cfg,method,ms/1000)
           pred=out.pop('prediction');dt=dr=None
           if pred is not None and q['positive']:
            dt=float(np.linalg.norm(pred['translation']-q['translation']))
            dr=float(np.degrees(rotation_error(pred['rotation'],q['rotation'])))
           out.setdefault('queued_remaining',None)
           part.append(dict(seed=seed,dimension=3,size=100000,noise=noise,points=n,selection=selection,method=method,
               query=qid,budget_ms=ms,positive=q['positive'],accepted=pred is not None,
               correct=dt is not None and dt<=.5 and dr<=5,translation_error=dt,rotation_error=dr,
               decision_s=pred['decision_s'] if pred else None,**out))
         rows.extend(part);save_json(case,part)
         with (root/'results.csv').open('w') as fhandle:
          w=csv.DictWriter(fhandle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
         print(seed,n,selection,noise,'done',len(rows),flush=True)
    with (root/'results.csv').open('w') as fhandle:
     w=csv.DictWriter(fhandle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_json(root/'complete.json',dict(rows=len(rows)))

if __name__=='__main__':main()
