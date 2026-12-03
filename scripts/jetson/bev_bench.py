"""BEVPlace++ and our chain, per query, from the exported inputs of bev_export.py (docs/jetson_bevplace.md).
Runs the same way on the workstation and on the Jetson (no data set, no ground truth).

    WORK_ROOT=... BEVPLACE_UPSTREAM=<clone> python scripts/jetson/bev_bench.py bev  --set sub|scan|kitti [--tag ws]
    WORK_ROOT=... python scripts/jetson/bev_bench.py ours --set sub|scan|kitti [--tag ws]
    WORK_ROOT=... python scripts/jetson/bev_bench.py compare --tag jetson   # answers against the tag ws
    WORK_ROOT=... python scripts/jetson/bev_bench.py table

Per query: one warm-up run, then --reps timed runs; the median per query; reported median and 90th percentile over
the queries. GPU synchronised inside each method before its clocks stop (bevplace.py, ours_gpu).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from common import BENCH, WORK  # noqa: F401  (Python 3.10 shim, src on the path)

IN = BENCH / 'bev'
OUT = IN / 'out'


def load(s):
    meta = json.loads((IN / f'{s}.json').read_text())
    z = np.load(IN / f'{s}.npz')
    return meta, z


def scans_of(z, i):
    ns = int(z[f'q{i}_ns'])
    R = z[f'q{i}_R'] if f'q{i}_R' in z.files else None
    return [z[f'q{i}_s{j}'] for j in range(ns)], z[f'q{i}_T'], R


def stats(rows, cols):
    return {c: (1e3 * float(np.median([r[c] for r in rows])), 1e3 * float(np.quantile([r[c] for r in rows], .9)))
            for c in cols}


def save(label, rows, cols, load0):
    OUT.mkdir(parents=True, exist_ok=True)
    st = stats(rows, cols)
    rec = dict(label=label, n=len(rows), load_before=load0, load_after=os.getloadavg(), stats=st)
    (OUT / f'{label}.json').write_text(json.dumps(dict(rec, rows=rows)))
    print(json.dumps(rec), flush=True)


def cmd_bev(a):
    import torch
    from ellipse_recog.api import Frame
    from ellipse_recog.methods import bevplace as bp
    bp.UPSTREAM = Path(os.environ['BEVPLACE_UPSTREAM'])
    meta, z = load(a.set)
    m = bp.BEVPlace(top_k=1, log_top=50)
    m.load_map(WORK / meta['bev_map'])
    load0 = os.getloadavg()
    rows = []
    for i, name in enumerate(meta['names']):
        p = z[f'q{i}_bev']                       # float32, as run.py _frame gives it
        n = len(p)
        f = Frame(name, p, np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros((1, 1, 3), np.uint8), np.eye(3),
                  np.eye(4))
        ts = []
        for rep in range(a.reps + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            est = m.localize(f)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if rep:
                ts.append(dict(est.timing, total_s=t1 - t0))
        r = {k: float(np.median([t[k] for t in ts])) for k in ('bev_s', 'network_s', 'retrieve_s', 'verify_s', 'total_s')}
        r.update(name=name, est=None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist())
        rows.append(r)
    save(f'bev_{a.set}_{a.tag}', rows, ('bev_s', 'network_s', 'retrieve_s', 'verify_s', 'total_s'), load0)


def cmd_ours(a):
    import cupy as cp
    from ellipse_recog.api import make_method
    meta, z = load(a.set)
    p = json.loads(json.dumps(meta['ours']['params']))
    m = make_method(meta['ours']['method'], p)
    m.load_map(WORK / meta['ours']['wd'])
    load0 = os.getloadavg()
    rows = []
    for i, name in enumerate(meta['names']):
        scans, T, R = scans_of(z, i)
        ts = []
        for rep in range(a.reps + 1):
            t0 = time.perf_counter()
            est = m.localize_scans(name, scans, T, R)
            t1 = time.perf_counter()
            if rep:
                ts.append(dict(frontend_s=est.timing['frontend_s'],
                               engine_s=est.timing['backend_s'] - est.timing.get('lmrule_s', 0.0),
                               decision_s=est.timing.get('lmrule_s', 0.0), total_s=t1 - t0))
        r = {k: float(np.median([t[k] for t in ts])) for k in ts[0]}
        r.update(name=name, est=None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist())
        rows.append(r)
    del m
    cp.get_default_memory_pool().free_all_blocks()
    save(f'ours_{a.set}_{a.tag}', rows, ('frontend_s', 'engine_s', 'decision_s', 'total_s'), load0)


def cmd_compare(a):
    for f in sorted(OUT.glob(f'*_{a.tag}.json')):
        ref = OUT / f.name.replace(f'_{a.tag}.json', f'_{a.ref}.json')
        if not ref.exists():
            continue
        x = json.loads(f.read_text())['rows']
        y = {r['name']: r['est'] for r in json.loads(ref.read_text())['rows']}
        same = near = 0
        for r in x:
            e, g = r['est'], y[r['name']]
            if (e is None) == (g is None) and (e is None or np.allclose(e, g, rtol=0, atol=1e-6)):
                same += 1
            elif e is not None and g is not None and np.linalg.norm(np.subtract(e, g).reshape(4, 4)[:3, 3]) < 0.05:
                near += 1
        print(f'{f.stem}: same answer {same} of {len(x)} (pose within 1e-6); within 5 cm otherwise: {near}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['bev', 'ours', 'compare'])
    ap.add_argument('--set', default='sub', choices=['sub', 'scan', 'kitti'])
    ap.add_argument('--tag', default='ws')
    ap.add_argument('--ref', default='ws')
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
