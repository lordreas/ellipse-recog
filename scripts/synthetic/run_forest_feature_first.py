"""Same saved forest cohorts, lazy feature retrieval, with a bandwidth ablation."""
import csv,hashlib,json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from ellipse_recog.synthetic.forest import Forest,forest_queries
from ellipse_recog.synthetic.forest_matching import SurfaceVerifier
from ellipse_recog.synthetic.forest_feature_first import query_feature_first
from ellipse_recog.tuplehash.index import rotation_error
from run_forest_study import config,save


def main():
    root=Path('data/benchmarks/forest_feature_first_v2');root.mkdir(exist_ok=True)
    files=[Path(__file__),Path('src/ellipse_recog/synthetic/forest.py'),Path('src/ellipse_recog/synthetic/forest_matching.py'),Path('src/ellipse_recog/synthetic/forest_feature_first.py'),Path('scripts/synthetic/run_forest_study.py')]
    manifest=dict(source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  methods=['lazy_fixed_bandwidth','lazy_noise_bandwidth'],budgets=[.1,.5],
                  note='Same dataset configs as source studies; .08 fixed vs max(.03, feature_noise) bandwidth')
    path=root/'config.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise RuntimeError('Changed follow-up config')
    save(path,manifest);rows=[]
    for study in ('forest_validation_final','forest','forest_2d_validation','forest_2d'):
        spec=json.loads((root.parent/study/'config.json').read_text())
        sizes=list(map(int,spec['trees'].split(',')));conditions=[('standard',.04,.03,False,False)]
        if spec['stress']:conditions += [('position_noise',.08,.03,False,False),('feature_noise',.04,.15,False,False),('resampled',.04,.03,True,False),('repeated',.04,.03,False,True)]
        for seed in map(int,spec['seeds'].split(',')):
          for count in sizes:
           for condition,noise,fn,resample,repeated in conditions:
            if condition!='standard' and count!=max(sizes):continue
            for d in map(int,spec['dimensions'].split(',')):
                path=root/'cases'/f'{study}_{seed}_{count}_{d}_{condition}.json'
                if path.exists():rows.extend(json.loads(path.read_text()));continue
                world=Forest.create(count,seed,repeated);cloud=world.sample(spec['points_per_tree'])
                x=cloud['x'] if d==3 else cloud['x'][:,[0,2]];f=cloud['f']
                index=SimpleNamespace(xy=x,features=f,map_tree=cKDTree(x),feature_tree=cKDTree(f))
                qs=forest_queries(world,cloud,spec['positive'],spec['negative'],seed+191,noise,fn,resample=resample,dimension=d)
                part=[]
                for qi,q in enumerate(qs):
                    jobs=[(method,seconds) for method in manifest['methods'] for seconds in manifest['budgets']]
                    for j in np.random.default_rng(seed+qi).permutation(len(jobs)):
                        method,seconds=jobs[j];cfg=config(noise)
                        if resample:cfg=replace(cfg,verification_radius=max(.35,cfg.verification_radius))
                        if method=='lazy_noise_bandwidth':cfg=replace(cfg,feature_bandwidth=max(.03,fn))
                        verifier=SurfaceVerifier(index,q['x'],q['f'],cfg,max(.12,3*fn))
                        out=query_feature_first(index,q['x'],q['f'],cfg,seconds,verifier,qi,max(.12,3*fn))
                        pred=out.pop('prediction');dt=dr=None
                        if pred is not None and q['positive']:
                            dt=float(np.linalg.norm(pred['translation']-q['translation']));dr=float(np.degrees(rotation_error(pred['rotation'],q['rotation'])))
                        part.append(dict(study=study,seed=seed,trees=count,map_points=len(x),dimension=d,condition=condition,method=method,
                            budget_ms=seconds*1000,query=qi,positive=q['positive'],score=pred['score'] if pred else 0.,
                            correct=dt is not None and dt<=.5 and dr<=5,translation_error=dt,rotation_error=dr,
                            decision_s=pred['decision_s'] if pred else None,**out))
                rows.extend(part);save(path,part);print(path.stem,'done',len(rows),flush=True)
                with (root/'results.csv').open('w') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(root/'complete.json',dict(rows=len(rows)))

if __name__=='__main__':main()
