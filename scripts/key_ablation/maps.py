"""Map tables of the key ablation (docs/key_ablation.md): for every map folder (own maps, parts of the joint maps)
the tuples of the views (the rule of ``core/tuples.map_tuples``: each landmark with every n-1 of its ``take``
nearest inside one view, neighbours within 25 m, span 4-40 m, union over the views), then per key and radius the
canonical order, the descriptor and the stop list (``select_map_tuples``, cap_random, 20%, cell 2 r). Joint maps
are the blocks (own map first, then the parts of the plan, as ``mapsize.union`` and ``bench.union2``) with object
offsets; descriptors do not change under the yaw and offset of a part (no mirrored part in the 100 km steps).

  maps.py enum  --qset Q --step S --n N --take K [--workers W]
  maps.py table --qset Q --step S --key KEY --take K --radius R
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import keys as KY  # noqa: E402


def blocks(qs, step):
    """Map folders of a step, in the order of the joint landmark map: own, then the parts of the plan."""
    if step == 'own':
        return [C.map_dir(qs, 'own')]
    B = C.bench()
    import mapsize as Ms
    q = B.QSETS[qs]
    pre = f'ours_u_{q["data"]}'
    out = [] if step.startswith('x') else [C.map_dir(qs, 'own')]
    for p in B.plan(qs)['steps'][step.lstrip('x')]:
        assert not p['mirror']
        kf = Ms.part_frames(p)
        out.append(B.MS / 'parts' / pre / Ms.uname(pre, Ms.part_name(dict(p, mirror=False), kf)) / 'map')
    return out


def name_of(wd: Path) -> str:
    return wd.parent.name


def _ro(p: Path) -> Path:
    """A cache file of this run (C.BIG), or the same file of the stored ablation (C.RO, read only) if only that exists."""
    if not p.exists() and C.RO is not None:
        q = C.RO / p.relative_to(C.BIG)
        if q.exists():
            return q
    return p


def enum_path(wd, n, take):
    return _ro(C.BIG / 'enum' / f'{name_of(wd)}_n{n}_t{take}.npy')


def table_path(wd, key, take, radius):
    if key.startswith('astro'):                   # the scale kappa is part of the table
        return C.BIG / 'tables' / f'{name_of(wd)}_{key}_k{KY.ASTRO_KAPPA["value"]:.4f}_t{take}_r{radius:g}.npz'
    return _ro(C.BIG / 'tables' / f'{name_of(wd)}_{key}_t{take}_r{radius:g}.npz')


def enumerate_map(wd: Path, n: int, take: int, ecfg, batch: int = 400) -> np.ndarray:
    """Sorted unique landmark index tuples (T, n) int32 of the map's views."""
    from types import SimpleNamespace
    from ellipse_recog.core.tuples import spatial_config
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours import wide_pool
    from ellipse_recog.methods.ours_engine import boreas_views
    out = enum_path(wd, n, take)
    if out.exists():
        return np.load(out, mmap_mode='r')
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    x = np.asarray(lm.xyz, np.float64)
    views = boreas_views(lm)
    desc, scfg = SimpleNamespace(points=n), spatial_config(ecfg)
    acc, part = None, []
    for k, ids in enumerate(views):
        ids = np.unique(np.asarray(ids, np.int64))
        if len(ids) >= n:
            local = wide_pool(x[ids], desc, scfg, take)
            if len(local):
                part.append(ids[local].astype(np.int32))
        if part and (len(part) >= batch or k == len(views) - 1):
            u = np.unique(np.sort(np.concatenate(part), axis=1), axis=0)
            acc = u if acc is None else np.unique(np.concatenate([acc, u]), axis=0)
            part = []
    acc = np.zeros((0, n), np.int32) if acc is None else acc.astype(np.int32)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.npy')
    np.save(tmp, acc)
    tmp.replace(out)
    return acc


def build_table(wd: Path, key: str, take: int, radius: float, ecfg, chunk: int = 1 << 20, cache: bool = True):
    """(tuples int32 in canonical order, descriptors float32, info) after the stop list; cached (cache=False: built
    in memory and not written, for the large quad tables of the joint maps)."""
    from ellipse_recog.core.tuples import select_map_tuples
    from ellipse_recog.landmarks.map import LandmarkMap
    out = table_path(wd, key, take, radius)
    if out.exists():
        z = np.load(out, mmap_mode='r')
        return z['tuples'], z['h'], json.loads(str(z['info']))
    t0 = time.perf_counter()
    n = KY.npoints(key)
    pool = np.asarray(enumerate_map(wd, n, take, ecfg))
    x = np.asarray(LandmarkMap.load(wd / 'landmarks.npz').xyz, np.float64)
    hs, ts = [], []
    for s in range(0, len(pool), chunk):
        tt = pool[s:s + chunk].astype(np.int64)
        h, order, valid = KY.canonical(key, x[tt])
        hs.append(h[valid])
        ts.append(np.take_along_axis(tt, order, axis=1)[valid])
    tup = np.concatenate(ts) if ts else np.zeros((0, n), np.int64)
    h = np.concatenate(hs) if hs else np.zeros((0, KY.width(key)))
    del hs, ts, pool
    rows, info = select_map_tuples(tup, h, dict(rule='cap_random', drop=0.2), radius)
    info = dict({k: v for k, v in info.items() if np.isscalar(v) or v is None}, enumerated=int(len(tup)),
                kept=int(len(rows)), build_s=time.perf_counter() - t0)
    tup, h = tup[rows].astype(np.int32), h[rows].astype(np.float32)
    if not cache:
        return tup, h, info
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, tuples=tup, h=h, info=json.dumps(info))
    tmp.replace(out)
    return tup, h, info


def cmd_enum(a):
    ecfg = C.ecfg_and_rule(a.qset)[0]
    todo = [wd for wd in blocks(a.qset, a.step) if not enum_path(wd, a.n, a.take).exists()]
    print(f'{a.qset} {a.step} n{a.n} t{a.take}: {len(todo)} maps to enumerate', flush=True)
    if a.workers > 1 and len(todo) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn')) as ex:   # no CUDA in a fork
            for wd, r in zip(todo, ex.map(_enum_one, [(str(wd), a.n, a.take, a.qset) for wd in todo])):
                print(f'  {name_of(wd)}: {r}', flush=True)
    else:
        for wd in todo:
            print(f'  {name_of(wd)}: {_enum_one((str(wd), a.n, a.take, a.qset))}', flush=True)


def _enum_one(arg):
    wd, n, take, qs = arg
    t0 = time.perf_counter()
    ecfg = C.ecfg_and_rule(qs)[0]
    t = enumerate_map(Path(wd), n, take, ecfg)
    return f'{len(t)} tuples, {time.perf_counter() - t0:.0f} s'


def cmd_table(a):
    ecfg = C.ecfg_and_rule(a.qset)[0]
    for wd in blocks(a.qset, a.step):
        if table_path(wd, a.key, a.take, a.radius).exists():
            continue
        t0 = time.perf_counter()
        _, _, info = build_table(wd, a.key, a.take, a.radius, ecfg)
        print(f'  {name_of(wd)} {a.key} t{a.take} r{a.radius:g}: {info["enumerated"]} -> {info["kept"]} '
              f'(K {info.get("limit")}), {time.perf_counter() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['enum', 'table'])
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--step', default='own')
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--take', type=int, default=8)
    ap.add_argument('--key', default='tri5')
    ap.add_argument('--radius', type=float, default=0.8)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    {'enum': cmd_enum, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
