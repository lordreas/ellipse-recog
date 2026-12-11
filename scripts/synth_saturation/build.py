"""Map build of the saturation study (docs/synth_saturation.md): map triples streamed per block, the map triple
selection of the design over the whole map, the quota table, the map files of the method. No triple set is held whole
in memory or on disk.

  build.py counts                          tile counts of the largest map (world seed; 3.2 M tiles, once)
  build.py select --R R [--workers 9]      selection passes 1 and 2; landmarks.npz, thin engine cache, select.npz
  build.py table --R R [--workers 9]       quota table (layout_cache.build_layout_quota, 3 passes, GPU), chance file,
                                           build.json
  build.py stock --R R                     stock path of one map (check 2): map_tuples of the whole landmark set,
                                           select_map_tuples, full engine cache; the table is built at its first load
  build.py nested --R 9 --R2 13            check 4: the triples of the inner tiles are equal in both maps

Selection (``core.tuples.select_map_tuples``, rule cap_random, drop 0.2, cell 2 x hash radius): K = the smallest cap per
cell that removes at most 20% of the map triples; in a cell with more than K triples the K with the smallest
``stable_random`` number stay (ties by map row). Streamed: pass 1 counts the triples per cell (K, the cells above K);
pass 2 counts per such cell the triples below a window of numbers that holds the K-th one and keeps the (number, row)
pairs inside it, so the K-th pair of every cell is known; the table passes keep a triple of such a cell iff its
(number, row) is not above that pair. The kept rows are those of the stock selection, in the stock order.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import world as W  # noqa: E402

COUNTS = C.BASE / 'world' / 'tile_counts_R900.npy'      # the tile counts are those of every world (first draw)
R_BIG = 2830                                              # the largest map of part 2 (1.0e9 landmarks)
COUNTS_BIG = C.BASE / 'world' / f'tile_counts_R{R_BIG}.npy'      # the maps above R = 900 (centre: COUNTS)
WINDOW_SIGMAS = 10.0
_E = None                    # (ecfg, sel) of a worker


def _init():
    global _E
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _E = C.ecfg_sel()


def _ecfg():
    global _E
    if _E is None:
        _E = C.ecfg_sel()
    return _E


def cell_size(ecfg, sel) -> float:
    return float(sel.get('cell') or 2 * ecfg.hash_radius)


# ---- workers (one block each) ----------------------------------------------------------------------------------------
def layout_of(R: int, c=None) -> W.MapLayout:
    """Ids of the map of radius R in the world of SYNTH_WORLD (heights world.HEIGHT)."""
    return W.MapLayout(R, np.asarray(counts(R) if c is None else c), height=W.HEIGHT)


def dz_mismatch(task, t, h) -> int:
    """Check 3 (worlds with heights): descriptor entries dz_B, dz_C that differ from z_B - z_A, z_C - z_A of the
    landmarks of the triple in canonical order (count of entries; 0 expected)."""
    x, g = W.block_points(task)
    P = x[np.searchsorted(g, t)]
    return int(np.count_nonzero(h[:, 3] != P[:, 1, 2] - P[:, 0, 2]) + np.count_nonzero(h[:, 4] != P[:, 2, 2] - P[:, 0, 2]))


def w_count(task):
    """Pass 1: map triples of the block, counts per selection cell, the block's landmarks, z checks."""
    ecfg, sel = _ecfg()
    t, h = W.block_triples(task, ecfg)
    key = W.cell_keys(h, cell_size(ecfg, sel))
    u, n = np.unique(key, return_counts=True)
    x, _ = W.block_points(task, own_only=True)
    return dict(T=len(t), u=u, n=n.astype(np.int64), x=x, dz=int(np.count_nonzero(h[:, 3:])),
                nan=int(np.count_nonzero(~np.isfinite(h))), xz=int(np.count_nonzero(x[:, 2])),
                dzbad=dz_mismatch(task, t, h))


def _over_rows(t, h, over, ecfg, sel):
    key = W.cell_keys(h, cell_size(ecfg, sel))
    if not len(over):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    ci = np.minimum(np.searchsorted(over, key), len(over) - 1)
    rows = np.flatnonzero(over[ci] == key)
    return rows, ci[rows]


def w_window(task):
    """Pass 2: per cell above K, the triples below the window and the (number, map row) pairs inside it."""
    from ellipse_recog.core.tuples import stable_random
    ecfg, sel = _ecfg()
    t, h = W.block_triples(task, ecfg)
    rows, c = _over_rows(t, h, task['over'], ecfg, sel)
    z = stable_random(t[rows])
    lo, hi = task['zlo'][c], task['zhi'][c]
    below = np.bincount(c[z < lo], minlength=len(task['over'])).astype(np.int64)
    win = (z >= lo) & (z <= hi)
    return dict(T=len(t), below=below, wc=c[win].astype(np.int32), wz=z[win], wr=task['row0'] + rows[win])


def w_select(task):
    """Table passes: the selected map triples of the block (int32 ids, float32 descriptors: the table build reads them
    as float32), in map-row order."""
    from ellipse_recog.core.tuples import stable_random
    ecfg, sel = _ecfg()
    t, h = W.block_triples(task, ecfg)
    keep = np.ones(len(t), bool)
    rows, c = _over_rows(t, h, task['over'], ecfg, sel)
    if len(rows):
        z = stable_random(t[rows])
        r = task['row0'] + rows
        tz, tr = task['thr_z'][c], task['thr_r'][c]
        keep[rows] = (z < tz) | ((z == tz) & (r <= tr))
    if int(keep.sum()) != task['expect']:
        raise RuntimeError(f'block {task["block"]}: {int(keep.sum())} triples kept, {task["expect"]} expected')
    return t[keep].astype(np.int32), h[keep].astype(np.float32)


# ---- selection (in-process or with a pool) ----------------------------------------------------------------------------
def cap_k(n: np.ndarray, budget: float) -> int:
    """K of select_map_tuples (cap_random): the smallest cap that removes at most ``budget`` triples (same loop)."""
    lo, hi = 1, int(n.max())
    while lo < hi:
        mid = (lo + hi) // 2
        if np.maximum(n - mid, 0).sum() <= budget:
            hi = mid
        else:
            lo = mid + 1
    return lo


def select_state(L: W.MapLayout, imap=map, log=print) -> tuple[dict, np.ndarray]:
    """Passes 1 and 2 over the blocks of map layout L. Returns the selection state and the map landmarks (id order)."""
    ecfg, sel = _ecfg()
    if sel.get('rule') != 'cap_random' or sel.get('seed') or sel.get('weight'):
        raise ValueError(f'streamed selection implements cap_random without seed or weight, not {sel}')
    tasks = [L.task(bj, bi) for bj, bi in L.blocks()]
    nb = len(tasks)
    t0 = time.perf_counter()
    xyz = np.empty((L.N, 3))
    T_b = np.zeros(nb, np.int64)
    us, ns = [], []
    z_checks = dict(dz=0, nan=0, xz=0, dzbad=0)
    for k, r in enumerate(imap(w_count, tasks)):
        a = tasks[k]['lo']
        xyz[a:a + len(r['x'])] = r['x']
        assert len(r['x']) == tasks[k]['hi'] - a
        T_b[k] = r['T']
        us.append(r['u'])
        ns.append(r['n'])
        for q in z_checks:
            z_checks[q] += r[q]
    t1 = time.perf_counter()
    keys, inv = np.unique(np.concatenate(us), return_inverse=True)
    n_all = np.bincount(inv, weights=np.concatenate(ns), minlength=len(keys)).astype(np.int64)
    T = int(T_b.sum())
    assert int(n_all.sum()) == T
    drop = float(sel['drop'])
    K = cap_k(n_all, drop * T)
    over_m = n_all > K
    over, over_n = keys[over_m], n_all[over_m]
    nonover_b = np.array([int(n[~np.isin(u, over)].sum()) for u, n in zip(us, ns)], np.int64)
    del us, ns
    w = int(WINDOW_SIGMAS * math.sqrt(K) + 100)
    zlo = np.array([(max(K - w, 0) << 64) // int(m) for m in over_n], dtype=np.uint64) if len(over) else \
        np.zeros(0, np.uint64)
    zhi = np.array([min(-((-min(K + w, int(m)) << 64) // int(m)), (1 << 64) - 1) for m in over_n],
                   dtype=np.uint64) if len(over) else np.zeros(0, np.uint64)
    row_off = np.r_[0, np.cumsum(T_b)[:-1]].astype(np.int64)
    log(f'pass 1: {L.N} landmarks, {T} map triples, {len(keys)} cells, K {K}, {len(over)} cells above K, '
        f'{t1 - t0:.0f} s')
    for k, task in enumerate(tasks):
        task.update(over=over, zlo=zlo, zhi=zhi, row0=int(row_off[k]))
    below_c = np.zeros(len(over), np.int64)
    below_b = np.zeros(nb, np.int64)
    wcs, wzs, wrs = [], [], []
    for k, r in enumerate(imap(w_window, tasks)):
        if r['T'] != T_b[k]:
            raise RuntimeError(f'block {k}: {r["T"]} triples in pass 2, {T_b[k]} in pass 1')
        below_c += r['below']
        below_b[k] = int(r['below'].sum())
        wcs.append(r['wc'])
        wzs.append(r['wz'])
        wrs.append(r['wr'])
    t2 = time.perf_counter()
    wc, wz, wr = np.concatenate(wcs), np.concatenate(wzs), np.concatenate(wrs)
    del wcs, wzs, wrs
    o = np.lexsort((wr, wz, wc))
    wc, wz, wr = wc[o], wz[o], wr[o]
    cid = np.arange(len(over))
    st, en = np.searchsorted(wc, cid, 'left'), np.searchsorted(wc, cid, 'right')
    idx = K - 1 - below_c
    if len(over) and ((idx < 0) | (idx >= en - st)).any():
        raise RuntimeError('the K-th triple of a cell lies outside its window: widen WINDOW_SIGMAS')
    thr_z, thr_r = wz[st + idx], wr[st + idx]
    kw = (wz < thr_z[wc]) | ((wz == thr_z[wc]) & (wr <= thr_r[wc]))
    blk = np.searchsorted(row_off, wr, 'right') - 1
    win_b = np.bincount(blk[kw], minlength=nb).astype(np.int64)
    kept_b = nonover_b + below_b + win_b
    M = int(kept_b.sum())
    assert M == int(n_all[~over_m].sum()) + K * len(over), 'kept count'
    log(f'pass 2: {len(wz)} window entries, {M} triples kept ({100 * M / T:.1f}%), {t2 - t1:.0f} s')
    state = dict(R=L.R, N=L.N, T=T, M=M, K=K, cells=len(keys), over=over, thr_z=thr_z, thr_r=thr_r, T_b=T_b,
                 kept_b=kept_b, row_off=row_off, removed_share=1 - M / T,
                 occupancy_mean=float((n_all.astype(float) ** 2).sum() / T), occupancy_median=weighted_median(n_all),
                 pass1_s=t1 - t0, pass2_s=t2 - t1, **{f'z_{k}': v for k, v in z_checks.items()})
    return state, xyz


def weighted_median(n: np.ndarray) -> float:
    """np.median of the cell occupancy seen by every triple (np.repeat(n, n)) without the repeated array."""
    v = np.sort(np.asarray(n, np.int64))
    cw = np.cumsum(v)
    T = int(cw[-1])
    a, b = v[np.searchsorted(cw, (T - 1) // 2, 'right')], v[np.searchsorted(cw, T // 2, 'right')]
    return float((a + b) / 2)


def select_tasks(L: W.MapLayout, st: dict) -> list[dict]:
    tasks = [L.task(bj, bi) for bj, bi in L.blocks()]
    for k, task in enumerate(tasks):
        task.update(over=st['over'], thr_z=st['thr_z'], thr_r=st['thr_r'], row0=int(st['row_off'][k]),
                    expect=int(st['kept_b'][k]))
    return tasks


# ---- lazy blocks for layout_cache.build_layout_quota ------------------------------------------------------------------
class Feed:
    """Selected triples of the blocks, made by a worker pool in block order, at most ``ahead`` blocks in advance; the
    last block is kept (the table pass reads its descriptors, then its triples)."""

    def __init__(self, pool, tasks, ahead: int):
        self.pool, self.tasks, self.ahead = pool, tasks, int(ahead)
        self.q = collections.deque()
        self.next = 0
        self.last = (None, None)
        self.made = 0

    def _fill(self):
        while self.next < len(self.tasks) and len(self.q) < self.ahead:
            self.q.append((self.next, self.pool.apply_async(w_select, (self.tasks[self.next],))))
            self.next += 1

    def get(self, k: int):
        if self.last[0] == k:
            return self.last[1]
        if not self.q or self.q[0][0] != k:                # a new pass (or a jump): start at k
            self.q.clear()
            self.next = k
        self._fill()
        kk, r = self.q.popleft()
        assert kk == k
        out = r.get()
        self.made += 1
        self._fill()
        self.last = (k, out)
        return out


class _Ptr:
    data = 0                 # not the address of a memory map of mapload.npz_mmap: read_rows slices the object


class LazyRows:
    """Rows of one block (0: triples, 1: descriptors), made on first access; ``mapload.read_rows`` slices it."""

    def __init__(self, feed: Feed, k: int, which: int, n: int, width: int, dtype):
        self.feed, self.k, self.which = feed, k, which
        self.shape, self.size, self.dtype = (int(n), int(width)), int(n) * int(width), np.dtype(dtype)
        self.ctypes = _Ptr()

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, s):
        return self.feed.get(self.k)[self.which][s]


# ---- files --------------------------------------------------------------------------------------------------------
def write_landmarks(wd: Path, xyz: np.ndarray) -> None:
    """landmarks.npz of the method (LandmarkMap): positions, type 0 (objects), one map view (unused fields small)."""
    from ellipse_recog.landmarks.map import LandmarkMap
    n = len(xyz)
    wd.mkdir(parents=True, exist_ok=True)
    LandmarkMap(xyz, np.zeros(n, np.float16), np.zeros(n, np.float16), np.ones(n, np.uint8), {}, np.eye(4)[None],
                'objects', np.zeros(1, np.int32), np.zeros(1, np.int32), np.zeros(n, np.int8)).save(wd / 'landmarks.npz')


def write_thin_cache(wd: Path, xyz: np.ndarray, M: int) -> Path:
    """Engine cache with the map objects only (as scale_lookup/bench.py union2 thin): the lookup reads the quota table."""
    from ellipse_recog.core.engine import config_to_dict
    from ellipse_recog.gpu.mapload import NpzWriter
    ecfg, sel = _ecfg()
    path = C.cache_path(wd)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    w = NpzWriter(tmp)
    w.add('x', xyz)
    w.add('scale_sigma', 0.0)
    w.add('has_views', False)
    w.add('tuples', np.zeros((0, 3), np.int32))
    w.add('hashes', np.zeros((0, 5), np.float64))
    w.add('cfg', json.dumps(config_to_dict(ecfg), default=str))
    w.add('meta', json.dumps(dict(source=str(wd), thin=True, tuples=int(M), synth=True, map_select=sel)))
    w.add('version', 1)
    w.close()
    tmp.replace(path)
    return path


def write_chance(wd: Path, R: int, p: float) -> Path:
    """The chance table file that the method reads at load: one value for every place (the synthetic world is uniform;
    the count check test2 does not read it, checked on the smallest map: docs/synth_saturation.md)."""
    path = C.chance_file(wd)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, key=np.zeros(0, np.int64), p=np.zeros(0), cell=40.0, origin=np.array([-R * W.TILE, -R * W.TILE]),
             default=float(p))
    return path


def layout_stats(path: Path) -> dict:
    z = np.load(path)
    sub = np.diff(z['substart'].astype(np.int64))
    occ = sub[sub > 0]
    q = int(z['quota'])
    return dict(table_entries=int(z['M']), table_input=int(z['M_full']), table_share=int(z['M']) / max(int(z['M_full']), 1),
                subcells=int(len(occ)), subcells_at_quota=int((occ >= q).sum()),
                subcells_at_quota_share=float((occ >= q).mean()) if len(occ) else 0.0, table_cells=int(len(z['ukeys'])))


def counts(R: int | None = None) -> np.ndarray:
    """Tile counts of the largest map that holds R (R None: the map of R = 900)."""
    return np.load(COUNTS_BIG if R is not None and R > 900 else COUNTS, mmap_mode='r')


def _count_rows(R: int, j0: int, j1: int) -> np.ndarray:
    out = np.zeros((j1 - j0, 2 * R), np.int32)
    for jr in range(j0, j1):
        for ir in range(2 * R):
            out[jr - j0, ir] = W.tile_count(W.SEED_WORLD, ir - R, jr - R)
    return out


# ---- commands ------------------------------------------------------------------------------------------------------
def pool_of(workers: int):
    return mp.get_context('spawn').Pool(workers, initializer=_init)


def cmd_counts(a):
    if COUNTS.exists():
        print(f'{COUNTS} exists')
        return
    R = max(W.R_LIST)
    t0 = time.perf_counter()
    with pool_of(a.workers) as pool:
        parts = pool.starmap(W.tile_counts, [(W.SEED_WORLD, R, range(j, min(j + 50, 2 * R))) for j in range(0, 2 * R, 50)])
    c = np.sum(parts, axis=0)
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    np.save(COUNTS, c.astype(np.int32))
    print(f'tile counts of R {R}: {c.sum()} landmarks, {time.perf_counter() - t0:.0f} s')


def cmd_counts_big(a):
    """Tile counts of the map of R_BIG (32 M tiles), in row pieces; its centre equals the counts of R = 900."""
    if COUNTS_BIG.exists():
        print(f'{COUNTS_BIG} exists')
        return
    R = R_BIG
    t0 = time.perf_counter()
    with pool_of(a.workers) as pool:
        parts = pool.starmap(_count_rows, [(R, j, min(j + 20, 2 * R)) for j in range(0, 2 * R, 20)])
    c = np.concatenate(parts)
    small = np.load(COUNTS)
    k = (len(c) - len(small)) // 2
    assert np.array_equal(c[k:k + len(small), k:k + len(small)], small), 'centre differs from the counts of R 900'
    np.save(COUNTS_BIG.with_suffix('.tmp.npy'), c)
    COUNTS_BIG.with_suffix('.tmp.npy').replace(COUNTS_BIG)
    print(f'tile counts of R {R}: {int(c.sum())} landmarks, {time.perf_counter() - t0:.0f} s')


def cmd_select(a):
    wd = C.map_dir(a.R)
    out = wd.parent / 'select.npz'
    if out.exists():
        print(f'{out} exists')
        return
    L = layout_of(a.R)
    t0 = time.perf_counter()
    with pool_of(a.workers) as pool:
        st, xyz = select_state(L, lambda f, it: pool.imap(f, it, chunksize=1), log=lambda s: print(s, flush=True))
    t1 = time.perf_counter()
    write_landmarks(wd, xyz)
    write_thin_cache(wd, xyz, st['M'])
    st['files_s'] = time.perf_counter() - t1
    st['select_s'] = t1 - t0
    np.savez(out.with_suffix('.tmp.npz'), **{k: np.asarray(v) for k, v in st.items()})
    out.with_suffix('.tmp.npz').replace(out)
    print(f'select R {a.R}: {st["N"]} landmarks, {st["T"]} -> {st["M"]} triples, {t1 - t0:.0f} s + files '
          f'{st["files_s"]:.0f} s', flush=True)


def chance_value(a) -> float:
    """The median chance of the stock table of the smallest map (core.decision.chance_table), computed once."""
    f = C.WOUT / 'world' / 'chance_const.json'
    if f.exists():
        return float(json.loads(f.read_text())['p'])
    from ellipse_recog.core.decision import chance_table
    from ellipse_recog.landmarks.map import LandmarkMap
    ecfg, _ = _ecfg()
    xyz = LandmarkMap.load(C.map_dir(min(W.R_LIST)) / 'landmarks.npz').xyz
    t = chance_table(xyz, float(ecfg.count_radius))
    p = float(np.median(t['p']))
    C.write_json(f, dict(p=p, cells=int(len(t['p'])), p_min=float(t['p'].min()), p_max=float(t['p'].max()),
                         map=f'R{min(W.R_LIST)}'))
    return p


def cmd_table(a):
    import torch
    from ellipse_recog.gpu.layout_cache import _source, build_layout_quota
    wd = C.map_dir(a.R)
    info_f = wd.parent / 'build.json'
    if info_f.exists():
        print(f'{info_f} exists')
        return
    st = dict(np.load(wd.parent / 'select.npz'))
    L = layout_of(a.R)
    ecfg, _ = _ecfg()
    cache, path = C.cache_path(wd), C.layout_file(wd)
    tasks = select_tasks(L, st)
    tmpdir = C.OUT / 'tmp'
    tmpdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    lines = []
    with pool_of(a.workers) as pool:
        feed = Feed(pool, tasks, 2 * a.workers)
        blocks = [(LazyRows(feed, k, 0, n, 3, np.int32), LazyRows(feed, k, 1, n, 5, np.float32), 0, False)
                  for k, n in enumerate(st['kept_b'])]
        build_layout_quota(blocks, path, ecfg.hash_radius, C.QUOTA, 'even', source=json.dumps(_source(cache)),
                           tmpdir=tmpdir, device='cuda', log=lambda s: (lines.append(s), print(s, flush=True)))
    t1 = time.perf_counter()
    p = chance_value(a)
    write_chance(wd, a.R, p)
    info = dict(R=a.R, landmarks=int(st['N']), area_km2=W.area_km2(a.R), map_triples=int(st['T']),
                selected=int(st['M']), select_cap=int(st['K']), select_cells=int(st['cells']),
                select_removed_share=float(st['removed_share']), occupancy_mean=float(st['occupancy_mean']),
                occupancy_median=float(st['occupancy_median']), **layout_stats(path),
                select_s=float(st['select_s']), files_s=float(st['files_s']), table_s=t1 - t0,
                build_s=float(st['select_s']) + float(st['files_s']) + t1 - t0, table_log=lines, blocks=len(tasks),
                blocks_made=feed.made, z_dz_nonzero=int(st["z_dz"]), z_nan=int(st["z_nan"]), z_x_nonzero=int(st["z_xz"]),
                z_dz_mismatch=int(st.get("z_dzbad", -1)), world=C.WORLD,
                chance_p=p, workers=a.workers)
    C.write_json(info_f, info)
    print(json.dumps({k: v for k, v in info.items() if k != 'table_log'}), flush=True)


def stock_xyz(L: W.MapLayout) -> np.ndarray:
    return np.concatenate([W.block_points(L.task(bj, bi), own_only=True)[0] for bj, bi in L.blocks()])


def cmd_stock(a):
    from ellipse_recog.core.tuples import map_tuples, select_map_tuples
    from ellipse_recog.core.types import LandmarkSet
    from ellipse_recog.methods.ours_engine import _cache_only
    wd = C.map_dir(a.R, 'stock')
    if (wd.parent / 'stock.json').exists():
        print(f'{wd} exists')
        return
    ecfg, sel = _ecfg()
    L = layout_of(a.R)
    x = stock_xyz(L)
    t0 = time.perf_counter()
    tuples, hashes = map_tuples(x, None, ecfg)
    rows, info = select_map_tuples(tuples, hashes, sel, ecfg.hash_radius)
    write_landmarks(wd, x)
    _cache_only(LandmarkSet(x), ecfg, tuples[rows], hashes[rows]).save(C.cache_path(wd))
    C.write_json(wd.parent / 'stock.json', dict(R=a.R, landmarks=len(x), map_triples=len(tuples), selected=len(rows),
                                                info=info, s=time.perf_counter() - t0))
    print(f'stock R {a.R}: {len(x)} landmarks, {len(tuples)} -> {len(rows)} triples, {info}', flush=True)


def inner_triples(L: W.MapLayout, Rin: int, ecfg) -> np.ndarray:
    """Map triples of layout L whose three landmarks lie at least one tile inside the map of radius Rin, as rows of their
    canonical positions (T, 9), sorted; only the blocks that meet that map are built."""
    lim = (Rin - 1) * W.TILE
    out = []
    for bj, bi in L.blocks():
        j0, j1, i0, i1 = L.block_range(bj, bi)
        if j1 <= -Rin or j0 >= Rin or i1 <= -Rin or i0 >= Rin:
            continue
        task = L.task(bj, bi)
        x, g = W.block_points(task)
        t, _ = W.block_triples(task, ecfg)
        P = x[np.searchsorted(g, t)]                           # (T, 3, 3) positions in canonical order
        ok = (np.abs(P[..., :2]) < lim).all((1, 2))
        out.append(P[ok].reshape(-1, 9))
    P = np.concatenate(out)
    return P[np.lexsort(P.T[::-1])]


def cmd_nested(a):
    ecfg, _ = _ecfg()
    c = np.asarray(counts())
    A = inner_triples(layout_of(a.R, c), a.R, ecfg)
    B = inner_triples(layout_of(a.R2, c), a.R, ecfg)
    res = dict(R=a.R, R2=a.R2, triples_small=len(A), triples_large=len(B), equal=bool(A.shape == B.shape and
                                                                                         np.array_equal(A, B)))
    C.write_json(C.OUT / 'checks' / f'nested_R{a.R}_R{a.R2}.json', res)
    print(json.dumps(res), flush=True)


def w_points(task):
    return W.block_points(task, own_only=True)[0]


def cmd_probe(a):
    """Map folder for the load test of a map that is not built (memory of ``load_map`` only, no query is run): the
    landmarks and the thin engine cache of the map, a quota table of the first block's map triples (not the map's
    table). ``--remove`` deletes the folder and its engine cache, layout and chance files."""
    import shutil
    from ellipse_recog.gpu.layout_cache import _source, build_layout_quota
    wd = C.map_dir(a.R, 'probe')
    if a.remove:
        for f in (C.layout_file(wd), C.cache_path(wd), C.chance_file(wd)):
            f.unlink(missing_ok=True)
        shutil.rmtree(wd.parent, ignore_errors=True)
        print(f'{wd.parent} removed')
        return
    ecfg, _ = _ecfg()
    L = layout_of(a.R)
    tasks = [L.task(bj, bi) for bj, bi in L.blocks()]
    xyz = np.empty((L.N, 3))
    with pool_of(a.workers) as pool:
        for task, x in zip(tasks, pool.imap(w_points, tasks, chunksize=4)):
            xyz[task['lo']:task['hi']] = x
    write_landmarks(wd, xyz)
    cache = write_thin_cache(wd, xyz, 0)
    del xyz
    t, h = W.block_triples(tasks[0], ecfg)
    build_layout_quota([(t, h, 0, False)], C.layout_file(wd), ecfg.hash_radius, C.QUOTA, 'even',
                       source=json.dumps(_source(cache)), device='cpu', log=print)
    write_chance(wd, a.R, chance_value(a))
    print(f'probe map R {a.R}: {L.N} landmarks', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['counts', 'counts_big', 'select', 'table', 'stock', 'nested', 'probe'])
    ap.add_argument('--R', type=int, default=9)
    ap.add_argument('--R2', type=int, default=13)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--remove', action='store_true')
    ap.add_argument('--gpu-gb', type=float, default=None, help='ignored (the GPU limit that big.sh passes)')
    a = ap.parse_args()
    os.environ.setdefault('WORK_ROOT', str(C.MAIN / 'data' / 'work'))
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
