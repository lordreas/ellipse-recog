"""Run released BTC/STD extraction and matching on the same forest observations.

Fixed, overlapping spatial map tiles are all indexed; no ground-truth crop is
provided. Native calls run to completion and report actual latency. Budget plots
exclude late outputs (native code has no cooperative deadline hooks).
"""
import argparse,csv,hashlib,json,subprocess,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ellipse_recog.synthetic.forest import Forest,forest_queries
from ellipse_recog.tuplehash.index import rotation_error


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('data/benchmarks/forest_native'))
    p.add_argument('--seeds',default='7301,7302,7303');p.add_argument('--trees',default='16,64')
    p.add_argument('--positive',type=int,default=12);p.add_argument('--negative',type=int,default=12)
    p.add_argument('--points-per-tree',type=int,default=512);p.add_argument('--stress',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
    source_files=[Path(__file__),Path('src/ellipse_recog/synthetic/forest.py'),Path('scripts/native/runner.cpp'),
                  Path('external/standalone/provenance.json'),
                  *Path('external/standalone/build').glob('*_forest')]
    manifest={**vars(a),'out':str(a.out),'tile_spacing':8.,'tile_radius':12.,
              'source_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}}
    config_path=a.out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=manifest:
        raise RuntimeError('Native configuration/source changed; use a new output directory')
    config_path.write_text(json.dumps(manifest,indent=2)+'\n')
    conditions=[('standard',.04,.03,False,False)]
    if a.stress:conditions += [('position_noise',.08,.03,False,False),('feature_noise',.04,.15,False,False),('resampled',.04,.03,True,False),('repeated',.04,.03,False,True)]
    for seed in map(int,a.seeds.split(',')):
      for count in map(int,a.trees.split(',')):
       for condition,noise,fn,resampled,repeated in conditions:
        if condition!='standard' and count!=max(map(int,a.trees.split(','))):continue
        root=a.out/f'{seed}_{count}_{condition}';root.mkdir(parents=True,exist_ok=True)
        w=Forest.create(count,seed,repeated);cloud=w.sample(a.points_per_tree)
        qs=forest_queries(w,cloud,a.positive,a.negative,seed+191,noise,fn,resample=resampled)
        xy=cloud['x'][:,:2];tree=cKDTree(xy);spacing=8.;radius=12.
        lower=np.floor(xy.min(axis=0)/spacing).astype(int);upper=np.ceil(xy.max(axis=0)/spacing).astype(int)
        paths=[];tile_sizes=[]
        for i in range(lower[0],upper[0]+1):
          for j in range(lower[1],upper[1]+1):
            ids=tree.query_ball_point([i*spacing,j*spacing],radius)
            if len(ids)<30:continue
            path=root/f'map_{len(paths)}.txt';np.savetxt(path,np.c_[cloud['x'][ids],cloud['f'][ids]],fmt='%.8f')
            paths.append(str(path.resolve()));tile_sizes.append(len(ids))
        (root/'maps.txt').write_text('\n'.join(paths)+'\n');paths=[]
        for qi,q in enumerate(qs):
            path=root/f'query_{qi}.txt';np.savetxt(path,np.c_[q['x'],q['f']],fmt='%.8f');paths.append(str(path.resolve()))
        (root/'queries.txt').write_text('\n'.join(paths)+'\n')
        for method in ('btc','std'):
            output=root/f'{method}.csv'
            if not output.exists() or len(list(csv.DictReader(output.open())))!=len(qs):
                command=['external/native_runtime/lib64/ld-linux-x86-64.so.2','--library-path',
                    'external/native_runtime/lib/x86_64-linux-gnu:external/native_runtime/usr/lib/x86_64-linux-gnu',
                    f'external/standalone/build/{method}_forest',str(root/'maps.txt'),str(root/'queries.txt'),str(output)]
                with (root/f'{method}.log').open('w') as log:
                    subprocess.run(command,stdout=log,stderr=log,check=True,timeout=600)
            raw=list(csv.DictReader(output.open()))
            if len(raw)!=len(qs):raise RuntimeError(f'Incomplete native output: {output}')
            for q,r in zip(qs,raw):
                accepted=int(r['candidate'])>=0;dt=dr=None
                if accepted and q['positive']:
                    t=np.array([float(r[k]) for k in ('tx','ty','tz')]);rot=np.array([float(r[f'r{i}{j}']) for i in range(3) for j in range(3)]).reshape(3,3)
                    dt=float(np.linalg.norm(t-q['translation']));dr=float(np.degrees(rotation_error(rot,q['rotation'])))
                rows.append(dict(seed=seed,trees=count,map_points=len(cloud['x']),condition=condition,noise=noise,
                    feature_noise=fn,resampled=resampled,method=method+'_released_core',positive=q['positive'],
                    correct=dt is not None and dt<=.5 and dr<=5,translation_error=dt,rotation_error=dr,
                    tiles=len(tile_sizes),tile_point_copies=sum(tile_sizes),**r))
            print(seed,count,condition,method,'completed',flush=True)
            with (a.out/'results.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (a.out/'complete.json').write_text(json.dumps(dict(rows=len(rows)))+'\n')

if __name__=='__main__':main()
