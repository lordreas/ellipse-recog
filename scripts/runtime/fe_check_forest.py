"""Forest objects of the GPU front-end against the processor (docs/runtime_cuda.md section 10): DigiForests
development pair C1 2023-03 and 2023-10 (the test session 2024-07 is not read), the frozen "trunks" values of
configs/forest/d2.toml, each scan levelled from its own ground (digiforests.level_transform, processor; unchanged).
Reference = ``objects.Objects``; GPU = ``FrontendCuda`` objects. No ground truth is read.

  fe_check_forest.py [--n 300]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'forest'))
MAIN = Path('/home/leonard/git/ellipse-recog')
OUT = MAIN / 'data' / 'work' / 'demos' / 'runtime'
SESSIONS = ('2023-03', '2023-10')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    a = ap.parse_args()
    import digiforests as DF
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
    from ellipse_recog.landmarks.objects import Objects
    params = tomllib.loads((REPO / 'configs' / 'forest' / 'd2.toml').read_text())['extract']['trunks']
    data = MAIN / 'data' / 'datasets' / 'digiforests' / 'c1' / 'raw'
    files = []
    for s in SESSIONS:
        f = sorted(data.glob(f'*/{s}/*/ground_clouds/*.pcd'))
        files += [f[k] for k in np.linspace(0, len(f) - 1, a.n // len(SESSIONS)).astype(int)]
    ref, fe = Objects(**params), FrontendCuda(objects=params)
    S = dict(scans=0, obj_ref=0, obj_gpu=0, equal=0, t_level=[], t_ref=[], t_gpu=[])
    for f in files:
        p = DF.load_xyz(f)
        t0 = time.perf_counter()
        L, _ = DF.level_transform(p)
        pl = (p @ L[:3, :3].T).astype(np.float32)
        t1 = time.perf_counter()
        x = ref.extract(Frame('f', pl, np.zeros(len(pl), np.float32), np.zeros(len(pl), np.uint8),
                              np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))).xyz
        t2 = time.perf_counter()
        g = fe.run([pl])['objects'][0]
        t3 = time.perf_counter()
        S['scans'] += 1
        S['obj_ref'] += len(x)
        S['obj_gpu'] += len(g)
        S['equal'] += int(np.asarray(x).shape == g.shape and np.array_equal(np.asarray(x, np.float32), g))
        S['t_level'].append(t1 - t0)
        S['t_ref'].append(t2 - t1)
        S['t_gpu'].append(t3 - t2)
    res = {k: v for k, v in S.items() if not isinstance(v, list)}
    res.update({f'ms_{k[2:]}': 1e3 * float(np.median(v)) for k, v in S.items() if isinstance(v, list)}, params=params)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fe_check_forest.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
