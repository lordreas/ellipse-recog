"""GPU memory of the triple map structures of the kernel back-end (scale item S7, docs/scale_kernels.md).

For one map split and one lookup variant (``gpu.lookup`` spec of ``ours_gpu``: ``grid`` = the frozen layout,
``inplace[:options]``), in a fresh process: the map objects and map triples of the engine cache (frozen triples),
``TripleBackend`` built, then ``torch.cuda.memory_allocated`` (all map structures: objects, triples, descriptors,
cells, object grid), the parts of the lookup structure, bytes per map triple, MB per km of map drive, build time.

    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/kernel_map_bytes.py \
        --split outbound --lookup grid inplace inplace:sub=1 inplace:sub=1,fmt=f16
Output: appended to data/work/demos/scale/kernels/map_bytes.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

FROZEN = dict(take=8, vote_dof='gravity', accept_count=24.0, accept_slope=0.13,
              extra=dict(tuple='triple_gravity', regroup=1.5))


def one(split: str, spec: str) -> dict:
    import torch
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core.engine import config_from_dict
    from ellipse_recog.gpu.backend_tri import TripleBackend
    from ellipse_recog.gpu.lookup_inplace import parse_spec
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_gpu import engine_map
    workdir = work_root() / 'maps' / split / 'ours-681279b46ff1'
    cfg = config_from_dict(FROZEN)
    xm, tuples, hashes = engine_map(workdir, cfg)
    lm = LandmarkMap.load(workdir / 'landmarks.npz')
    km = float(np.linalg.norm(np.diff(lm.keyframes[:, :3, 3], axis=0), axis=1).sum()) / 1000
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    be = TripleBackend(xm, tuples, hashes, cfg, lookup=None if spec == 'grid' else parse_spec(spec))
    torch.cuda.synchronize()
    build = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    total = torch.cuda.memory_allocated() - m0
    T = len(tuples)
    r = dict(split=split, lookup=spec, triples=T, objects=len(xm), km=round(km, 3), gpu_bytes=total,
             bytes_per_triple=total / T, mb_per_km=total / 2 ** 20 / km, build_s=build, build_peak_mb=peak / 2 ** 20)
    if be.inplace:
        parts = be.grid.nbytes()
        r.update({f'part_{k}': v for k, v in parts.items()})
        r['lookup_bytes_per_triple'] = sum(parts.values()) / T
        if hasattr(be.grid, 'step'):
            r['step_m'] = be.grid.step
    else:
        g = be.grid
        lk = be.mtup.nbytes + g.h32.nbytes + g.rows.nbytes + g.ukeys.nbytes + g.start.nbytes + g.count.nbytes
        r['lookup_bytes_per_triple'] = lk / T
    o = be.objects
    r['objects_bytes'] = int(be.xm.nbytes + o.ox.nbytes + o.ids.nbytes + o.start.nbytes + o.count.nbytes
                             + (o.okeys.nbytes if o.okeys is not None else 0))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='outbound')
    ap.add_argument('--lookup', nargs='+', default=['grid'])
    ap.add_argument('--child', action='store_true')
    a = ap.parse_args()
    if a.child:
        print('RESULT ' + json.dumps(one(a.split, a.lookup[0])))
        return
    out = ROOT / 'data/work/demos/scale/kernels/map_bytes.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    rows = []
    for spec in a.lookup:                               # a fresh process per variant: clean GPU counters
        p = subprocess.run([sys.executable, __file__, '--child', '--split', a.split, '--lookup', spec],
                           capture_output=True, text=True)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith('RESULT ')]
        if not line:
            print(p.stdout[-2000:], p.stderr[-3000:])
            continue
        r = json.loads(line[0][7:])
        print(r)
        rows.append(r)
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df], ignore_index=True)
    df.to_csv(out, index=False)


if __name__ == '__main__':
    main()
