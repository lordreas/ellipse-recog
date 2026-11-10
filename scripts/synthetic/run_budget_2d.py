"""Actual deadline-limited queries against the saved final 2D benchmark."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from run_final_qpi import METHODS, config_for
from ellipse_recog.synthetic.benchmark import pose_errors
from ellipse_recog.synthetic.qpi import QuadIndex, query_votes
from ellipse_recog.synthetic.verification import GeometryVerifier


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', default='210,220,230')
    p.add_argument('--sizes', default='100000,1000000')
    p.add_argument('--budgets-ms', default='10,50,200')
    p.add_argument('--queries', type=int, default=10)
    p.add_argument('--out', type=Path, default=Path('data/benchmarks/compute_2d'))
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in map(int, a.seeds.split(',')):
        folder = Path('data/benchmarks/qpi_final') / f'seed_{seed}'
        with np.load(folder / 'map.npz') as f: xy, features = f['xy'], f['features']
        stored = {}
        for selection in ('geometry', 'joint_distance'):
            with np.load(folder / f'index_{selection}.npz') as f:
                stored[selection] = f['tuples'], f['hashes']
        for size in map(int, a.sizes.split(',')):
            indices = {}
            for selection, (tuples, hashes) in stored.items():
                keep = tuples.max(axis=1) < size
                indices[selection] = QuadIndex(xy[:size], features[:size], tuples[keep], hashes[keep], cKDTree(hashes[keep]))
            tree = cKDTree(xy[:size])
            for noise in (.04, .08):
                with np.load(folder / f'queries_p{noise:g}_f0.03.npz') as f:
                    offsets, qxy, qf, truths = f['offsets'], f['xy'], f['features'], f['truth']
                ids = list(range(min(a.queries, 20))) + list(range(20, 25))
                for qid in ids:
                    sl = slice(offsets[qid], offsets[qid+1]); rng = np.random.default_rng(seed*100+qid)
                    jobs = [(m, float(b)) for m in METHODS for b in a.budgets_ms.split(',')]
                    for j in rng.permutation(len(jobs)):
                        method, ms = jobs[j]; _, impl, selection = METHODS[method]
                        config, verify = config_for(selection, noise, 'adaptive')
                        verifier = GeometryVerifier(xy[:size], qxy[sl], 1, verify, map_tree=tree)
                        result = query_votes(indices[selection], qxy[sl], qf[sl], (64,), config,
                            only_method=impl, early_exit=True, time_budget_s=ms/1000,
                            map_tree=tree, verification=verify,
                            geometry_verifier=verifier if method=='astrometry' else None)[64]
                        stop = result['methods'][impl]['early_stop']
                        prediction = stop['prediction'] if stop else None
                        truth = truths[qid] if np.isfinite(truths[qid]).all() else None
                        dt, dr = pose_errors(prediction, truth)
                        rows.append(dict(seed=seed, size=size, noise=noise, query=qid, positive=truth is not None,
                            method=method, budget_ms=ms, accepted=prediction is not None,
                            correct=dt is not None and dt<=.5 and dr<=5, elapsed_ms=result['elapsed_s']*1000,
                            overrun_ms=result['overrun_s']*1000, samples=result['samples_used'],
                            candidates=result['ball_candidates'], checks=result['methods'][impl]['verification_count']))
                print(seed, size, noise, 'done', len(rows), flush=True)
                with (a.out/'results.csv').open('w') as f:
                    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (a.out/'protocol.txt').write_text('Actual cooperative wall-clock deadlines; late accepts excluded; native-call overruns reported. Query preparation included, map/index trees prebuilt. Up to 64 quads. Saved final-query cohort subset, not fresh held-out data. Single pass, randomized method/budget order.\n')

if __name__=='__main__': main()
