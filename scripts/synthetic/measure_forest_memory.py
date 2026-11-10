"""Measure isolated-process peak RSS for individual forest index builds."""
import argparse,json,os,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ellipse_recog.synthetic.forest import Forest
from ellipse_recog.tuplehash.index import SpatialIndex
from ellipse_recog.tuplehash.descriptors import Descriptor
from ellipse_recog.synthetic.donut_selection import build_donut_index
from run_forest_study import config

p=argparse.ArgumentParser();p.add_argument('--method');a=p.parse_args()
if a.method:
    world=Forest.create(64,7301);cloud=world.sample();x,f=cloud['x'],cloud['f'];cfg=config(.04)
    baseline=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;start=time.perf_counter()
    if a.method=='prerejective_RGB':
        index=(cKDTree(x),cKDTree(f));records=0;record_bytes=0
    else:
        kind='edges' if a.method.startswith('edges') or a.method=='donut' else 'frame'
        n=4 if a.method=='donut' else int(a.method[-1]);desc=Descriptor(kind,3,n)
        index=build_donut_index(x,f,desc,cfg) if a.method=='donut' else SpatialIndex.build(x,f,desc,cfg)
        records=len(index.hashes);record_bytes=index.hashes.nbytes+index.tuples.nbytes
    print(json.dumps(dict(method=a.method,map_points=len(x),build_seconds=time.perf_counter()-start,
            records=records,record_bytes=record_bytes,baseline_rss_kb=baseline,
            peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
else:
    rows=[]
    for method in ('edges3','edges4','frame4','frame5','donut','prerejective_RGB'):
        output=subprocess.check_output([sys.executable,__file__,'--method',method],text=True,
                                       env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
        rows.append(json.loads(output));print(method,'measured',flush=True)
    Path('data/benchmarks/forest/memory.json').write_text(json.dumps(rows,indent=2)+'\n')
