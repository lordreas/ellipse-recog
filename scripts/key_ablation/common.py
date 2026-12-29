"""Paths, query sets, maps and method loading of the key ablation (docs/key_ablation.md).

Query sets (development only): k13 and n0526 of the size bench (scripts/scale_lookup/bench.py; 1,000 queries each,
steps own / 100 / x100), r03 = MulRan Riverside03 against the Riverside01 map (across sessions, development; 1,000
queries evenly spread over the 5,301 of the stored run; own map only).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
for sub in ('scale_lookup', 'mapsize', 'lidar_benchmarks', 'kitti_baselines', 'spires_baselines'):
    p = str(REPO / 'scripts' / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
BIG = Path(os.environ.get('KA_BIG', '/media/leonard/T9/ellipse-recog/key_ablation'))
SMALL = Path(os.environ.get('KA_SMALL', str(MAIN / 'data' / 'work' / 'key_ablation')))
RO = Path(os.environ['KA_RO']) if os.environ.get('KA_RO') else None   # caches of an earlier run, read only
MULRAN_MAP = MAIN / 'data' / 'work' / 'demos' / 'lidar_benchmarks' / 'mulran_xs' / 'maps' / 'ours_u' / \
    'ours_u_Riverside01' / 'map'
MULRAN_RUN = MAIN / 'data' / 'work' / 'demos' / 'lidar_benchmarks' / 'mulran_xs' / 'runs' / 'ours_uf' / \
    'Riverside03_own.jsonl'
QSETS = ('k13', 'n0526', 'r03')


def bench():
    import bench as B
    return B


def lc_method(qs):
    import lc as L
    if qs == 'r03':
        return L.unified('ours_uf', 'mulran')
    return bench().method(qs)


def ecfg_and_rule(qs):
    m = lc_method(qs)
    return m.m.ecfg, dict(m.m.params['lmrule']), m.m._map_select()


def map_dir(qs, step):
    if qs == 'r03':
        assert step == 'own'
        return MULRAN_MAP
    return bench().step_dir(qs, step)


def r03_frames():
    import data as Dm
    D = Dm.dataset('mulran')
    f = D.sampled('Riverside03')
    return f[np.linspace(0, len(f) - 1, 1000).astype(int)]


def queries(qs):
    """(frames, landmarks) of the query set."""
    if qs != 'r03':
        return bench().load_queries(qs)
    import data as Dm
    from lc import _frame
    D = Dm.dataset('mulran')
    m = lc_method(qs)
    f = r03_frames()
    lms = []
    for i in f:
        uid = D.uid('Riverside03', int(i))
        if not m.m.extract.path(uid).exists():
            raise SystemExit(f'{uid}: no landmark cache')
        lms.append(m.m.extract(_frame(uid, np.zeros((0, 3), np.float32))))
    return f, lms


def truth(qs):
    """Evaluation only: true poses (Q, 4, 4) and distance to the nearest map keyframe / frame (Q,)."""
    if qs != 'r03':
        B = bench()
        z = np.load(B.OUT / 'queries' / f'{qs}_eval.npz')
        return z['T'], z['dist']
    import data as Dm
    from scipy.spatial import cKDTree
    D = Dm.dataset('mulran')
    f = r03_frames()
    P = D.poses('Riverside03')[f]
    M = D.poses('Riverside01')
    kf = Dm.keyframes(M, np.arange(D.n('Riverside01')), 2.0)
    return P, cKDTree(M[kf, :3, 3]).query(P[:, :3, 3])[0]


def stored_rows(qs, step):
    """The stored rows of the final design (row 3 check), by frame."""
    if qs == 'r03':
        f = MULRAN_RUN
    else:
        f = bench().OUT / 'runs' / qs / step / 'member=65536+ccap=256_subf.jsonl'
    rows = {}
    for ln in f.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows[int(r['frame'])] = r
    return rows


def upload(arr, dtype, chunk=1 << 22):
    """A (memory-mapped) array to the GPU in chunks."""
    import torch
    from ellipse_recog.gpu.mapload import read_rows
    out = torch.empty(arr.shape, dtype=dtype, device='cuda')
    npdt = {torch.float32: np.float32, torch.int32: np.int32}[dtype]
    for a in range(0, len(arr), chunk):
        out[a:a + chunk] = torch.as_tensor(np.ascontiguousarray(read_rows(arr, a, a + chunk)).astype(npdt),
                                           device='cuda')
    return out


def method_from_cache(qs, step, radius, cap, take=8):
    """Reference key on the stored engine cache of the map (tuples and float64 descriptors of the final design)."""
    import torch
    from ellipse_recog.gpu.mapload import npz_mmap
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import engine_cache_path
    from engine import KeyEngine, KeyMethod
    ecfg, rule, sel = ecfg_and_rule(qs)
    wd = map_dir(qs, step)
    cache = engine_cache_path(wd, ecfg, sel)
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    mm = npz_mmap(cache, ('tuples', 'hashes'))
    tup = upload(mm['tuples'], torch.int32)
    h32 = upload(mm['hashes'], torch.float32)
    eng = KeyEngine(lm.xyz, tup, h32, 'tri5', ecfg, radius, cap, take)
    del h32
    torch.cuda.empty_cache()
    info = dict(qs=qs, step=step, cache=str(cache), tuples=int(len(tup)), landmarks=int(len(lm.xyz)),
                grid_s=eng.grid_s, sub_cells=eng.grid.nsub, table_bytes=eng.table_bytes())
    return KeyMethod(eng, lm, rule), info
