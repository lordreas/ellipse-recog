"""Uncensored single-tuple retrieval audit, separate from timed recognition."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import numpy as np
from run_spatial_study import make_map, profiles, save_json
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.tuplehash.index import SpatialConfig,SpatialIndex
from ellipse_recog.synthetic.qpi import hash_ball_feasible


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/benchmarks/spatial_compute'))
    p.add_argument('--pairs',type=int,default=40)
    a=p.parse_args();config=json.loads((a.root/'config.json').read_text())
    calibration=json.loads((a.root/'descriptor_audit.json').read_text())
    radii={(c['descriptor'],c['noise']):c['radius'] for c in calibration}
    rows=[]
    for d in (2,3):
      x,f=make_map(100000,d,777,'uniform')
      for desc in dict.fromkeys(p[0] for p in profiles(d)):
        index=SpatialIndex.build(x,f,desc,SpatialConfig())
        rng=np.random.default_rng(881)
        choices=rng.choice(len(index.tuples),a.pairs,replace=False)
        for noise in map(float,config['noise'].split(',')):
          cfg=replace(SpatialConfig(),noise=noise,hash_radius=radii[desc.name,noise])
          for number,row in enumerate(choices):
            source=x[index.tuples[row]]
            noisy=source+rng.normal(0,noise,source.shape)
            start=perf_counter();hs,orders=desc.variants(noisy,noise)
            found=set();probes=0;correspondences=0;correct_order=False
            for h,order in zip(hs,orders):
                radius=cfg.hash_radius
                if desc.scale_invariant: radius/=max(np.linalg.norm(noisy[order[1]]-noisy[order[0]]),1e-8)
                if desc.kind=='astrometry' and not hash_ball_feasible(h[None],radius)[0]: continue
                hits=index.tree.query_ball_point(h,radius,return_sorted=True)
                found.update(hits);correspondences+=len(hits);probes+=1
                if row in hits and np.array_equal(order,np.arange(desc.points)): correct_order=True
            rows.append(dict(dimension=d,descriptor=desc.name,noise=noise,pair=number,records=len(index.tuples),
                hash_width=desc.width,span=float(np.linalg.norm(source[:,None]-source[None,:],axis=-1).max()),
                candidates=len(found),distractor_rows=len(found-{int(row)}),probes=probes,
                correspondences=correspondences,correct_correspondence_retrieved=correct_order,
                elapsed_s=perf_counter()-start))
        print('audited',desc.name,flush=True)
    save_json(a.root/'retrieval_audit.json',rows)

if __name__=='__main__':main()
