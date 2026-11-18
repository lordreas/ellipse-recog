"""GPU bytes of every map array of a kernel method (quads or triples), docs/scale_quads.md item 1.

For each variant (``config:method``), in a fresh process: the method's map is loaded with its own ``load_map``
(warm-up query included, as in the runs), then ``torch.cuda.memory_allocated`` gives the total, and every CUDA
tensor reachable from the back-end is listed once (by storage) with its bytes. Bytes per map tuple and MB per km of
map drive.

    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python \
        scripts/study/quad_map_bytes.py configs/boreas/freeway_gpu.toml:ours_gpu_quad_k
Output: printed, and appended to data/work/demos/scale/quads/map_bytes.csv (one row per array, column ``variant``).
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


def walk(obj, prefix: str, seen: dict, out: list, depth: int = 0) -> None:
    """Every CUDA tensor reachable from ``obj`` (attributes, tuples, lists; objects of this package), once."""
    import torch
    items = vars(obj).items() if hasattr(obj, '__dict__') else []
    for k, v in items:
        name = f'{prefix}{k}'
        vals = list(enumerate(v)) if isinstance(v, (tuple, list)) else [(None, v)]
        for j, w in vals:
            nm = name if j is None else f'{name}[{j}]'
            if torch.is_tensor(w):
                if w.is_cuda:
                    s = w.untyped_storage()
                    if s.data_ptr() not in seen:
                        seen[s.data_ptr()] = nm
                        out.append(dict(array=nm, bytes=int(s.nbytes()), dtype=str(w.dtype), shape=str(tuple(w.shape))))
            elif depth < 3 and hasattr(w, '__dict__') and (type(w).__module__.startswith('ellipse_recog')
                                                           or type(w).__name__ == 'SimpleNamespace'):
                walk(w, nm + '.', seen, out, depth + 1)


def one(spec: str) -> dict:
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import RunConfig, map_workdir
    from ellipse_recog.landmarks.map import LandmarkMap
    cfg_path, _, name = spec.partition(':')
    run = RunConfig.load(ROOT / cfg_path)
    params = dict(run.methods[name])
    m = make_method(params.pop('method'), params)
    m.name = name
    wd = map_workdir(m, run.map_split, work_root())
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    m.load_map(wd)
    torch.cuda.synchronize()
    build = time.perf_counter() - t0
    total = torch.cuda.memory_allocated() - m0
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    km = float(np.linalg.norm(np.diff(lm.keyframes[:, :3, 3], axis=0), axis=1).sum()) / 1000
    be = m.backend
    T = int(getattr(be, 'n_tuples', 0) or getattr(be, 'T', 0))
    rows = []
    walk(be, '', {}, rows)
    return dict(variant=name, config=cfg_path, map_split=run.map_split, tuples=T, objects=len(lm.xyz), km=km,
                gpu_bytes=total, bytes_per_tuple=total / max(T, 1), mb_per_km=total / 2 ** 20 / km, build_s=build,
                lookup=m.params['gpu'].get('lookup'), arrays=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variants', nargs='+')
    ap.add_argument('--child', action='store_true')
    a = ap.parse_args()
    if a.child:
        print('RESULT ' + json.dumps(one(a.variants[0])))
        return
    import pandas as pd
    out = ROOT / 'data/work/demos/scale/quads/map_bytes.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.variants:                             # a fresh process per variant: clean GPU counters
        p = subprocess.run([sys.executable, __file__, '--child', spec], capture_output=True, text=True)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith('RESULT ')]
        if not line:
            print(p.stdout[-2000:], p.stderr[-4000:])
            continue
        r = json.loads(line[0][7:])
        arrays = r.pop('arrays')
        listed = sum(x['bytes'] for x in arrays)
        print(f"\n{r['variant']} ({r['lookup']}): {r['gpu_bytes'] / 2 ** 20:.1f} MB allocated, {r['tuples']:,} tuples, "
              f"{r['bytes_per_tuple']:.1f} B per tuple, {r['mb_per_km']:.2f} MB per km ({r['km']:.2f} km), "
              f"build {r['build_s']:.1f} s; listed arrays {listed / 2 ** 20:.1f} MB")
        for x in sorted(arrays, key=lambda x: -x['bytes']):
            print(f"  {x['array']:<40} {x['bytes'] / 2 ** 20:9.2f} MB  {x['bytes'] / max(r['tuples'], 1):7.2f} B/tuple"
                  f"  {x['dtype']} {x['shape']}")
            rows.append(dict(r, **x))
        rows.append(dict(r, array='(allocated, total)', bytes=r['gpu_bytes']))
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df], ignore_index=True)
    df.to_csv(out, index=False)


if __name__ == '__main__':
    main()
