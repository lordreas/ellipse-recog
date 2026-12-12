"""Runs on a reduced landmark set (docs/synth_saturation.md, "Reduced landmark set"; plane world above R = 900).

The quota table of a map is built from the stream of the whole map (gbuild.py). The method then gets a landmark set
that holds (a) every landmark of a table entry and (b) every landmark of the tiles (50 m) that meet a disc of radius
D around each pose at which the run evaluates a count or a count check; the table's landmark ids are remapped to this
set (rank among the set's ids: the order of the ids is kept). The engine reads map landmarks only

- through the table entries (fits of the candidates, pooled fits, regroup: set (a));
- in the count of every group at its pooled pose (``kernels_tri.group_solve`` -> ``group_solve3``: per moved query
  landmark the nearest map landmark within the count radius 0.8 m, ``count_near_local``), and the final fit on these
  matches;
- in the count check of the first 5 groups at their final pose and 8 moved copies (``LmGrid.assign``: nearest map
  landmark within the gate 1.5 m, density within 3.0 m).

A moved query landmark R x + t lies within |x| of t (3-D norm of the landmark in the query frame), so the count of a
pose needs the map landmarks within rho + 0.8 m of t and the check rho + 3.0 m, rho = the largest |x| of the query.
The poses are recorded during the run (wrappers around ``kernels_tri.group_solve`` and ``LmGrid.assign`` that only
read). Per cell (map, sigma): run 1 on (a) and the tiles around the true query poses, then the tiles around every
recorded pose are added (radius rho + 3.0 + MARGIN), and the cell is run again until every recorded pose of a run has
its tiles (radius rho + 0.8 for a count pose, rho + 3.0 for a check pose) in the set: in that run every count and every
check saw all map landmarks it reads, so its answers are those of the whole map.

  reduced.py run --R R --sigmas a,b,... [--control] [--tag red] [--stop-min 25]
  reduced.py compare --R R --tag red [--ref main]      the reduced runs against the runs on the whole map
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402
import common as C  # noqa: E402
import run as RN  # noqa: E402
import world as W  # noqa: E402

COUNT_R, CHECK_R = 0.8, 3.0          # count radius; largest radius of the count check (density radius > gate 1.5 m)
MARGIN = 8.0                         # added around a recorded pose (moved copies 6 m, final fit): fewer reruns only
SHIFT = 1 << 20


class Recorder:
    """Translations of the pooled poses (counts) and of the check poses of every call; reads only."""

    def __init__(self):
        import ellipse_recog.gpu.kernels_tri as KT
        from ellipse_recog.gpu.lmrule_kernels import LmGrid
        self.pool, self.check = [], []
        self._gs, self._as = KT.group_solve, LmGrid.assign
        rec = self

        def group_solve(t, bestq, bestm, ng, groups, xq, xm, grid, radii, final_radius):
            out, matches = rec._gs(t, bestq, bestm, ng, groups, xq, xm, grid, radii, final_radius)
            n = int(ng.reshape(-1)[0].item()) if hasattr(ng, 'reshape') else int(ng)
            rec.pool.append(out[:n, 12:15].cpu().numpy().copy())
            return out, matches

        def assign(self_, P, x, qtag, two_d=True, count_radius=None):
            rec.check.append(np.asarray(P, np.float64)[:, :, 3].copy())
            return rec._as(self_, P, x, qtag, two_d=two_d, count_radius=count_radius)
        KT.group_solve = group_solve
        LmGrid.assign = assign

    def take(self):
        p = np.concatenate(self.pool) if self.pool else np.zeros((0, 3))
        c = np.concatenate(self.check) if self.check else np.zeros((0, 3))
        self.pool, self.check = [], []
        return p, c


def disc_tiles(t: np.ndarray, rad: np.ndarray, R: int) -> np.ndarray:
    """Keys of the tiles of the map that meet the discs (horizontal) of radius rad around t (n, 2+)."""
    out = []
    t = np.asarray(t, np.float64)
    rad = np.broadcast_to(np.asarray(rad, np.float64), (len(t),))
    if not len(t):
        return np.zeros(0, np.int64)
    span = int(math.ceil(float(rad.max()) / W.TILE)) + 1
    off = np.arange(-span, span + 1)
    ci, cj = np.floor(t[:, 0] / W.TILE).astype(np.int64), np.floor(t[:, 1] / W.TILE).astype(np.int64)
    for dj in off:
        for di in off:
            i, j = ci + di, cj + dj
            dx = np.maximum(np.maximum(i * W.TILE - t[:, 0], t[:, 0] - (i + 1) * W.TILE), 0.0)
            dy = np.maximum(np.maximum(j * W.TILE - t[:, 1], t[:, 1] - (j + 1) * W.TILE), 0.0)
            ok = (dx * dx + dy * dy <= rad * rad) & (i >= -R) & (i < R) & (j >= -R) & (j < R)
            out.append((j[ok] + SHIFT) << 21 | (i[ok] + SHIFT))
    return np.unique(np.concatenate(out))


def tile_ij(keys: np.ndarray):
    return (keys & ((1 << 21) - 1)) - SHIFT, (keys >> 21) - SHIFT


def _tile(args):
    seed, i, j, height = args
    return W.tile_points(seed, i, j, height=height)


class World:
    """Landmarks of the map of radius R by id or by tile (generated from the tile seeds)."""

    def __init__(self, R: int, pool):
        self.R = R
        self.L = B.layout_of(R)
        self.pool = pool
        flat = self.L.tile_off.ravel()
        nz = np.flatnonzero(self.L.counts.ravel() > 0)                 # tiles with landmarks: distinct starts
        self.order = nz[np.argsort(flat[nz], kind='stable')]
        self.starts = flat[self.order]

    def tile_xyz(self, keys: np.ndarray):
        """(ids, positions) of all landmarks of the tiles ``keys``."""
        i, j = tile_ij(keys)
        pts = self.pool.map(_tile, [(self.L.seed, int(a), int(b), self.L.height) for a, b in zip(i, j)], chunksize=256)
        ids = [self.L.tile_off[b + self.R, a + self.R] + np.arange(len(p), dtype=np.int64) for a, b, p in zip(i, j, pts)]
        if not ids:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        ids, pts = np.concatenate(ids), np.concatenate(pts)
        o = np.argsort(ids, kind='stable')                             # id order (tiles are not in id order)
        return ids[o], pts[o]

    def id_xyz(self, ids: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        """Positions of the landmarks ``ids`` (sorted unique); the tiles are made ``chunk`` at a time (the tiles of the
        table landmarks of a large map hold several hundred million landmarks)."""
        n = 2 * self.R
        t = self.order[np.searchsorted(self.starts, ids, 'right') - 1]     # flat tile index (j + R) * n + (i + R)
        jr, ir = t // n, t % n
        keys = (jr - self.R + SHIFT) << 21 | (ir - self.R + SHIFT)
        uk = np.unique(keys)
        out = np.full((len(ids), 3), np.nan)
        for a in range(0, len(uk), chunk):
            tid, txyz = self.tile_xyz(uk[a:a + chunk])
            pos = np.searchsorted(tid, ids).clip(max=max(len(tid) - 1, 0))
            hit = tid[pos] == ids
            out[hit] = txyz[pos[hit]]
        assert np.isfinite(out).all()
        return out


def write_map(wd: Path, R: int, ids: np.ndarray, xyz: np.ndarray, layout: dict, p_chance: float) -> None:
    """Map files of the reduced set: landmarks, thin engine cache, the table with ids remapped, the chance file."""
    from ellipse_recog.gpu.layout_cache import _source
    from ellipse_recog.gpu.mapload import NpzWriter
    B.write_landmarks(wd, xyz)
    cache = B.write_thin_cache(wd, xyz, int(layout['M']))
    path = C.layout_file(wd)
    mt = np.searchsorted(ids, layout['mtup'].astype(np.int64))
    assert np.array_equal(ids[mt], layout['mtup'])
    tmp = path.with_name(path.stem + f'.tmp{os.getpid()}.npz')
    w = NpzWriter(tmp)
    for k, v in layout.items():
        if k == 'source':
            w.add(k, json.dumps(_source(cache)))
        elif k == 'mtup':
            w.add(k, mt.astype(np.int32))
        else:
            w.add(k, v)
    w.close()
    tmp.replace(path)
    B.write_chance(wd, R, p_chance)


def run_cell(a, R, kind, sigma, out: Path, world: World, ids_a, xyz_a, layout, p_chance, log=print):
    import torch
    from ellipse_recog.api import make_method
    Q = RN.load_queries(kind)
    nq = len(Q['yaw'])
    xs = [W.query_landmarks(Q, k, sigma) for k in range(nq)]
    rho = np.array([float(np.linalg.norm(x, axis=1).max()) for x in xs])
    wd = C.OUT / 'maps' / f'synth_{C.PREFIX}red{R:03d}' / 'map'
    covered = np.zeros(0, np.int64)
    if kind == 'map':
        covered = disc_tiles(Q['centre'], rho + CHECK_R + MARGIN, R)
    info = dict(R=R, kind=kind, sigma=sigma, rho_max=float(rho.max()), iterations=[])
    rec = Recorder()
    for it in range(1, 9):
        tid, txyz = world.tile_xyz(covered)
        ids = np.union1d(ids_a, tid)
        xyz = np.empty((len(ids), 3))
        xyz[np.searchsorted(ids, ids_a)] = xyz_a
        xyz[np.searchsorted(ids, tid)] = txyz
        t0 = time.perf_counter()
        write_map(wd, R, ids, xyz, layout, p_chance)
        p = C.params(gpu_gb=10.0)
        m = make_method(p.pop('method'), p)
        torch.zeros(1, device='cuda')
        m.load_map(wd)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        rec.take()                                                     # poses of the warm-up
        rows, need = [], []
        for k in range(nq):
            x = xs[k]
            est = m._localize_vote(np.ascontiguousarray(x, np.float64), SimpleNamespace(xyz=x, tag=None), {})
            rows.append(RN.row_of(k, sigma, x, est, W.truth(Q, k)))
            pp, cc = rec.take()
            need.append(disc_tiles(pp, rho[k] + COUNT_R, R))
            need.append(disc_tiles(cc, rho[k] + CHECK_R, R))
            need.append(disc_tiles(np.r_[pp, cc], rho[k] + CHECK_R + MARGIN, R))    # for the next set only
        t2 = time.perf_counter()
        exact = np.unique(np.concatenate(need[0::3] + need[1::3]))
        missing = np.setdiff1d(exact, covered)
        info['iterations'].append(dict(landmarks=int(len(ids)), tiles=int(len(covered)), table_landmarks=int(len(ids_a)),
                                       missing_tiles=int(len(missing)), load_s=t1 - t0, queries_s=t2 - t1))
        log(f'R {R} {kind} sigma {sigma}: iteration {it}, {len(ids)} landmarks, {len(covered)} tiles, '
            f'{len(missing)} tiles missing, load {t1 - t0:.0f} s, queries {t2 - t1:.0f} s')
        del m, est
        import gc
        gc.collect()                                                   # the method's GPU arrays go with it
        torch.cuda.empty_cache()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:                                              # noqa: BLE001
            pass
        if not len(missing):
            break
        covered = np.union1d(covered, np.unique(np.concatenate(need[2::3] + [missing])))
    else:
        raise RuntimeError(f'R {R} {kind} sigma {sigma}: not covered after 8 iterations')
    tmp = out.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    tmp.replace(out)
    info['rss_peak_gib'] = RN.rss_gb().get('VmHWM')                    # peak of this process so far (GiB)
    C.write_json(out.with_suffix('.cover.json'), info)


def cmd_run(a):
    import multiprocessing as mp
    os.environ.setdefault('WORK_ROOT', str(C.MAIN / 'data' / 'work'))
    t_stop = time.time() + 60 * a.stop_min
    R = a.R
    od = C.OUT / 'runs' / a.tag / f's{R:03d}'
    od.mkdir(parents=True, exist_ok=True)
    todo = [('map', float(s), od / f's{round(1000 * float(s)):04d}.jsonl') for s in a.sigmas.split(',') if s]
    if a.control:
        todo.append(('control', RN.CONTROL_SIGMA, od / 'control.jsonl'))
    todo = [t for t in todo if not t[2].exists()]
    if not todo:
        print(f'{od}: all levels exist')
        return
    lf = C.layout_file(C.map_dir(R))
    with np.load(lf) as z:
        layout = {k: z[k] for k in z.files}
    p_chance = B.chance_value(a)
    with mp.get_context('spawn').Pool(a.workers) as pool:
        world = World(R, pool)
        af = C.map_dir(R).parent / 'table_landmarks.npz'
        if af.exists():
            with np.load(af) as z:
                ids_a, xyz_a = z['ids'], z['xyz']
        else:
            ids_a = np.unique(layout['mtup'].astype(np.int64))
            xyz_a = world.id_xyz(ids_a)
            np.savez(af, ids=ids_a, xyz=xyz_a)
        print(f'R {R}: {len(ids_a)} landmarks of table entries', flush=True)
        for kind, s, out in todo:
            if time.time() > t_stop:
                print('stop time reached', flush=True)
                return
            run_cell(a, R, kind, s, out, world, ids_a, xyz_a, layout, p_chance, log=lambda t: print(t, flush=True))
    remove_map(R)                                                      # every cell done: the temporary map files


def remove_map(R: int) -> None:
    """The files of the reduced set of map R (written again for every run)."""
    import shutil
    wd = C.OUT / 'maps' / f'synth_{C.PREFIX}red{R:03d}' / 'map'
    for f in (C.layout_file(wd), C.cache_path(wd), C.chance_file(wd)):
        f.unlink(missing_ok=True)
    shutil.rmtree(wd.parent, ignore_errors=True)


def cmd_compare(a):
    """Every row of the reduced runs against the run of the whole map (the fields of checks.FIELDS)."""
    import checks as CK
    lv = CK.compare_dirs(C.OUT / 'runs' / a.tag / f's{a.R:03d}', C.OUT / 'runs' / a.ref / f's{a.R:03d}')
    detail = {}
    for name, v in lv.items():
        if v['differ']:
            ra = CK.rows(C.OUT / 'runs' / a.tag / f's{a.R:03d}' / f'{name}.jsonl')
            rb = CK.rows(C.OUT / 'runs' / a.ref / f's{a.R:03d}' / f'{name}.jsonl')
            detail[name] = [dict(q=x['q'], fields=[k for k in CK.FIELDS if x.get(k) != y.get(k)])
                            for x, y in zip(ra, rb) if any(x.get(k) != y.get(k) for k in CK.FIELDS)][:50]
    out = dict(world=C.WORLD, R=a.R, runs=[a.tag, a.ref], files=len(lv), queries=sum(v['queries'] for v in lv.values()),
               differ=sum(v['differ'] for v in lv.values()), levels=lv, detail=detail)
    out['all_equal'] = bool(lv) and out['differ'] == 0
    C.write_json(C.OUT / 'checks' / f'reduced_R{a.R}.json', out)
    print(json.dumps({k: v for k, v in out.items() if k not in ('levels', 'detail')}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'compare'])
    ap.add_argument('--R', type=int, required=True)
    ap.add_argument('--sigmas', default='')
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--tag', default='red')
    ap.add_argument('--ref', default='main')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--stop-min', type=float, default=25.0)
    a = ap.parse_args()
    os.environ.setdefault('WORK_ROOT', str(C.MAIN / 'data' / 'work'))
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
