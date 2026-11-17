"""After-ICP columns of a run (as ``eval.run --refine-only``) that reuse stored ICP results: for every answered query
whose pose equals the pose of a donor run within ``--tol`` (same query, same estimate), the donor's after-ICP
columns are copied (the common ICP is deterministic in the estimate); the common ICP runs only for the others.
Donors: runs of other methods with after-ICP columns (e.g. the PyTorch engine runs whose answers the kernel
methods reproduce). The evaluation reads the truth here; the method never does.

    env -u PYTHONPATH uv run python scripts/study/kernel_refine.py scale-k-gs-test-tri_k_noline \
        --config configs/boreas/kernels_gs.toml --donors gpu-tri-test-ab gpu-tri-test-c gpu-tri-test-de
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, SequenceCache, finalize, pose_errors, _pose
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--config', required=True)
    ap.add_argument('--donors', nargs='*', default=[])
    ap.add_argument('--tol', type=float, default=1e-6)
    a = ap.parse_args()
    run_dir = work_root() / 'runs' / a.run
    donor = {}
    for d in a.donors:
        for p in sorted((work_root() / 'runs' / d / 'results').glob('*.jsonl')):
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get('est') is not None and r.get('est_icp') is not None:
                        donor.setdefault(r['uid'], []).append(r)
    cfg = RunConfig.load(ROOT / a.config)
    refiner = seqs = None
    copied = computed = 0
    for path in sorted((run_dir / 'results').glob('*.jsonl')):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for row in rows:
            if row.get('est') is None:
                continue
            est = np.asarray(row['est'], float).reshape(4, 4)
            hit = next((r for r in donor.get(row['uid'], [])
                        if np.abs(np.asarray(r['est'], float).reshape(4, 4) - est).max() <= a.tol), None)
            if hit is not None:
                row.update({k: hit[k] for k in ('est_icp', 'te_icp', 're_icp', 'fitness', 'refine_s') if k in hit})
                copied += 1
                continue
            if refiner is None:
                from ellipse_recog.eval.refine import Refiner
                broot, wroot, sdir = cfg.roots()
                seqs = SequenceCache(broot)
                refiner = Refiner.for_split(cfg.map_split, wroot, sdir, seqs, log=print)
            rec = seqs(row['sequence']).record(int(row['lidar_stamp']), with_image=False)
            T, fit, dt = refiner.refine(rec.frame, est)
            te2, re2 = pose_errors(T, rec.T_map_lidar)
            row.update(est_icp=_pose(T), te_icp=te2, re_icp=re2, fitness=fit, refine_s=dt)
            computed += 1
        tmp = path.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(path)
    finalize(run_dir)
    print(f'{a.run}: ICP copied from donors {copied}, computed {computed}')


if __name__ == '__main__':
    main()
