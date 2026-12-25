"""Short timing of two code versions on the same 200 KITTI 13 queries (docs/proof/branches_verification.md, step 5).

  branch_time.py scans --out F.npz                      read the 200 query scans once (no GPU)
  branch_time.py time --repo R --scans F.npz --out DIR  one version: map load, 20 warm-up queries, 200 timed queries
                                                        (single scan, whole localize call incl. the front-end; fresh
                                                        landmark cache, so the front-end runs live)
Run ``time`` for both versions inside one exclusive GPU lock hold; the load average is printed at the start and end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MAIN = Path('/home/leonard/git/ellipse-recog')
PARTS = MAIN / 'data' / 'work' / 'demos' / 'scale_lookup' / 'parts'
GRP, NAME = 'ours_u_kitti', 'ours_u_kitti_own_k13'
N, WARM = 200, 20


def paths(R):
    for p in ('scripts/kitti_baselines', 'scripts/lidar_benchmarks', 'src'):
        sys.path.insert(0, str(Path(R) / p))


def cmd_scans(a):
    paths(MAIN)
    import data as Dm
    import kitti as K
    D = Dm.dataset('kitti')
    q = K.query_frames('13')
    q = q[np.linspace(0, len(q) - 1, N + WARM).astype(int)]
    np.savez(a.out, frames=q, **{f's{i}': D.scan('13', int(i)) for i in q},
             uids=np.array([D.uid('13', i) for i in q]))


def cmd_time(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ['WORK_ROOT'] = str(out / 'work')
    paths(a.repo)
    import lc as L
    import ellipse_recog
    assert str(Path(ellipse_recog.__file__).resolve()).startswith(str(Path(a.repo).resolve()))
    wd = Path(a.mirror) / GRP / NAME / 'map'
    wd.mkdir(parents=True, exist_ok=True)
    for f in (PARTS / GRP / NAME / 'map').iterdir():
        (wd / f.name).unlink(missing_ok=True)
        (wd / f.name).symlink_to(f)
    eng = Path(a.mirror) / 'demos' / 'boreas' / 'engine'
    eng.mkdir(parents=True, exist_ok=True)
    for f in (PARTS / 'demos' / 'boreas' / 'engine').glob(f'{NAME}-*'):
        (eng / f.name).unlink(missing_ok=True)
        (eng / f.name).symlink_to(f)
    z = np.load(a.scans)
    fr, uids = z['frames'], z['uids']
    m = L.unified('ours_uf', 'kitti')
    m.load(wd)
    load0 = os.getloadavg()
    wall, front = [], []
    for k, i in enumerate(fr):
        f = L._frame(str(uids[k]), z[f's{i}'])
        t0 = time.perf_counter()
        est = m.m.localize(f, None)
        dt = time.perf_counter() - t0
        if k >= WARM:
            wall.append(dt)
            front.append(est.timing.get('frontend_s', np.nan))
    load1 = os.getloadavg()
    w, fe = 1e3 * np.asarray(wall), 1e3 * np.asarray(front, float)
    row = dict(repo=str(a.repo), queries=len(w), wall_median_ms=float(np.median(w)), wall_p90_ms=float(np.percentile(w, 90)),
               frontend_median_ms=float(np.nanmedian(fe)), load_start=load0, load_end=load1,
               threads=os.environ.get('OMP_NUM_THREADS'))
    print(json.dumps(row), flush=True)
    with open(out.parent / 'timing.jsonl', 'a') as fh:
        fh.write(json.dumps(row) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['scans', 'time'])
    ap.add_argument('--repo', default='')
    ap.add_argument('--scans', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--mirror', default='')
    a = ap.parse_args()
    cmd_scans(a) if a.cmd == 'scans' else cmd_time(a)


if __name__ == '__main__':
    main()
