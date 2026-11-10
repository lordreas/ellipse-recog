"""Matched work-quantum control: geometric vs feature priorities, both quantum 8.

Focused on the difficult 3D / 8 cm regime. Executes both methods in one session
on the same data as the larger scheduling study.
"""
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from run_spatial_study import make_map,make_queries,save_json
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.tuplehash.index import SpatialConfig,SpatialIndex,rotation_error
from ellipse_recog.tuplehash.scheduling import query_best_first


def main():
    root=Path('data/benchmarks/spatial_queue_control');root.mkdir(parents=True,exist_ok=True)
    audits=json.loads(Path('data/benchmarks/spatial_compute/descriptor_audit.json').read_text())
    radii={(r['descriptor'],r['noise']):r['radius'] for r in audits}
    files=[Path(__file__),Path('scripts/synthetic/run_spatial_study.py'),*Path('src/ellipse_recog/tuplehash').glob('*.py')]
    manifest=dict(seeds=[410,420],size=100000,noise=.08,dimension=3,budgets_ms=[20,100,500],quantum=8,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    config=root/'config.json'
    if config.exists() and json.loads(config.read_text())!=manifest:raise ValueError('config/source changed')
    save_json(config,manifest);rows=[]
    for seed in manifest['seeds']:
      x,f=make_map(100000,3,seed,'uniform');queries=make_queries(x,f,3,seed,.08,6,2)
      for n in (4,5):
       desc=Descriptor('frame',3,n)
       for selection in ('geometry','features'):
        path=root/f's{seed}_k{n}_{selection}.json'
        if path.exists():rows.extend(json.loads(path.read_text()));continue
        cfg=SpatialConfig(noise=.08,hash_radius=radii[desc.name,.08],fit_radius=.32,verification_radius=.32)
        index=SpatialIndex.build(x,f,desc,cfg,selection);part=[]
        for qid,q in enumerate(queries):
         jobs=[(colored,ms) for colored in (False,True) for ms in manifest['budgets_ms']]
         for j in np.random.default_rng(seed+qid).permutation(len(jobs)):
          colored,ms=jobs[j];out=query_best_first(index,q['x'],q['f'],cfg,ms/1000,colored=colored,quantum=8)
          pred=out.pop('prediction');dt=dr=None
          if pred is not None and q['positive']:
           dt=float(np.linalg.norm(pred['translation']-q['translation']))
           dr=float(np.degrees(rotation_error(pred['rotation'],q['rotation'])))
          part.append(dict(seed=seed,dimension=3,size=100000,noise=.08,points=n,selection=selection,
              method='queue_feature8' if colored else 'queue_geometry8',query=qid,budget_ms=ms,
              positive=q['positive'],accepted=pred is not None,correct=dt is not None and dt<=.5 and dr<=5,
              translation_error=dt,rotation_error=dr,**out))
        rows.extend(part);save_json(path,part);print(seed,n,selection,'done',len(rows),flush=True)
    with (root/'results.csv').open('w') as handle:
      writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_json(root/'complete.json',dict(rows=len(rows)))

if __name__=='__main__':main()
