"""docs/odo_fix.md: the odometry variants on one KITTI and one NCLT development drive (regular scan times), to show
that they change nothing where the stored odometry already holds. Windows of the accumulated query (10 m steps back
to 60 m) at every 10th scan; bad window: a window scan more than 2 m off its true place relative to the query scan
(truth on the evaluator side only).

  car_check.py kitti 09 [--n N]
  car_check.py nclt 2012-05-26 --n 4000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
import odo as O  # noqa: E402
import data as Dm  # noqa: E402


def windows(rel, G, every=10):
    P = np.tile(np.eye(4), (len(rel), 1, 1))
    for j in range(1, len(rel)):
        P[j] = P[j - 1] @ np.linalg.inv(rel[j])
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
    out = []
    for i in range(every, len(rel), every):
        v, mark = [], O_STEP
        for j in range(i - 1, -1, -1):
            d = path[i] - path[j]
            if d > 60.0:
                break
            if d >= mark:
                v.append(j)
                mark += O_STEP
        if not v:
            continue
        off = max(np.linalg.norm((np.linalg.inv(P[i]) @ P[k])[:3, 3] - (np.linalg.inv(G[i]) @ G[k])[:3, 3]) for k in v)
        out.append(off)
    return np.array(out)


O_STEP = 10.0


def main():
    import small_gicp
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('seq')
    ap.add_argument('--n', type=int, default=0)
    a = ap.parse_args()
    D = Dm.dataset(a.data)
    n = min(D.n(a.seq), a.n) if a.n else D.n(a.seq)
    t = D.times(a.seq)[:n]
    G = D.poses(a.seq)[:n]
    chains = [O.Chain(v, n) for v in ('rerun', 'A')]
    prev = None
    t0 = time.perf_counter()
    for j in range(n):
        cloud, tree = small_gicp.preprocess_points(D.scan(a.seq, j).astype(np.float64), O.DS, num_neighbors=20,
                                                   num_threads=O.THREADS)
        if prev is not None:
            for c in chains:
                c.step(j, cloud, prev, tree, t[j] - t[j - 1], (t[j - 1] - t[j - 2]) if j > 1 else 0.0)
        prev = cloud
    res = dict(data=a.data, seq=a.seq, scans=n, s=time.perf_counter() - t0)
    for c in chains:
        w = windows(c.rel, G)
        res[c.name] = dict(windows=int(len(w)), bad=int((w > 2).sum()), median_off=float(np.median(w)),
                           p99_off=float(np.percentile(w, 99)))
    print(json.dumps(res), flush=True)
    with (O.OUT / 'car_check.jsonl').open('a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
