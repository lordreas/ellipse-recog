"""Map build of the saturation study on the GPU stream (docs/synth_saturation.md, "Faster map triple stream").

The steps of build.py (selection of the design, quota table of ``layout_cache.build_layout_quota``, map files of the
method) with the map triples of ``gstream.block_triples_gpu`` (bit-equal to ``world.block_triples``) and every per-triple
step on the GPU. Passes over the blocks (block points made ahead by worker processes):

  1. map triples per selection cell (K, the cells above K), the landmarks, z checks;
  2. per cell above K the triples below the window and the (number, map row) pairs inside it (the K-th pair of every
     such cell, as build.select_state); the minimum and maximum of the float32 descriptors of the selected triples (the
     grid origin of the table: rows of the cells below K and rows below the window are selected, the window rows are
     decided after the pass);
  3. selected triples per sub-cell of the table (``layout_cache._sub_comb``: the same function);
  4. the kept entries (``layout_cache.quota_keep``, place in the sub-cell in map-row order), in buckets of sub-cells,
     then sorted by (sub-cell, map row) and written in the layout format of ``build_layout_quota``.

  gbuild.py build --R R [--kind s] [--workers 4]   all map files (select.npz, landmarks.npz, thin engine cache, layout,
                                                   chance file, build.json), as build.py select + table
  gbuild.py build --R R --table-only --orig rank   selection and table only (no landmark files; reduced runs)
  gbuild.py stats --R R [--workers 4]              passes 1 to 3 only: table statistics without layout or map files
                                                   (OUT/stats/stats_R<R>.json)
  gbuild.py compare --R R --kind g                 the layout and selection of map kind g against those of build.py
                                                   (kind s): every array equal

Rows above 2^31: the map rows are int64 here; the layout file holds the original row of each entry as int32
(``orig``), as the method reads it. With ``--orig rank`` (needed above 2^31 selected triples) ``orig`` holds the rank of
the entry's map row among the kept entries (the same order; the method uses ``orig`` only to order candidates).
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
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402
import common as C  # noqa: E402
import gstream as G  # noqa: E402
import world as W  # noqa: E402

DEV = 'cuda'
I64MIN = -(1 << 63)
SR1, SR2 = 0x9E3779B97F4A7C15 - (1 << 64), 0xBF58476D1CE4E5B9 - (1 << 64)
BUCKET = 1 << 24                 # kept entries per bucket of sub-cells (pass 4)


def peak_gib() -> float:
    """Peak resident memory of this process (VmHWM, GiB); the worker processes of the block points are small."""
    for ln in Path('/proc/self/status').read_text().splitlines():
        if ln.startswith('VmHWM'):
            return int(ln.split()[1]) / 2 ** 20
    return float('nan')


# ---- block points ahead, in block order -----------------------------------------------------------------------------
def _points(task):
    return W.block_points(task)


class Tasks:
    """The block tasks of a map layout, made on access (a list of all tasks of the 1e9 map would take gigabytes)."""

    def __init__(self, L: W.MapLayout):
        self.L, self.b = L, L.blocks()

    def __len__(self):
        return len(self.b)

    def __getitem__(self, k):
        return self.L.task(*self.b[k])


class Points:
    """(k, task, (x, g)) of every block in order, made by ``workers`` processes at most ``ahead`` blocks in advance."""

    def __init__(self, tasks, workers: int = 4, ahead: int = 32):
        self.tasks, self.ahead = tasks, int(ahead)
        self.pool = mp.get_context('spawn').Pool(workers) if workers else None

    def __iter__(self):
        if self.pool is None:
            for k, t in enumerate(self.tasks):
                yield k, t, _points(t)
            return
        q = collections.deque()
        nxt = 0
        while nxt < len(self.tasks) or q:
            while nxt < len(self.tasks) and len(q) < self.ahead:
                q.append(self.pool.apply_async(_points, (self.tasks[nxt],)))
                nxt += 1
            k = nxt - len(q)
            r = q.popleft().get()
            yield k, self.tasks[k], r

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


# ---- GPU helpers ----------------------------------------------------------------------------------------------------
class Counter:
    """Counts of int64 keys over many blocks (merged on the GPU)."""

    def __init__(self):
        self.k = torch.zeros(0, dtype=torch.long, device=DEV)
        self.n = torch.zeros(0, dtype=torch.long, device=DEV)
        self.buf, self.size = [], 0

    def add(self, keys: torch.Tensor):
        u, n = torch.unique(keys, return_counts=True)
        self.buf.append((u.clone(), n.clone()))          # unique's outputs keep the storage of the whole input
        self.size += len(u)
        if self.size > (1 << 25):
            self.flush()

    def flush(self):
        if not self.buf:
            return
        k = torch.cat([self.k] + [b[0] for b in self.buf])
        n = torch.cat([self.n] + [b[1] for b in self.buf])
        self.k, inv = torch.unique(k, return_inverse=True)
        self.n = torch.zeros(len(self.k), dtype=torch.long, device=DEV).index_add_(0, inv, n)
        self.buf, self.size = [], 0

    def result(self):
        self.flush()
        return self.k.cpu().numpy(), self.n.cpu().numpy()


def cell_keys(h: torch.Tensor, cell: float) -> torch.Tensor:
    """world.cell_keys on the GPU (floor(h / cell) per dimension in float64, 12 bits each)."""
    k = torch.floor(h / cell).long() + W.CELL_OFF
    if len(k) and (int(k.min()) < 0 or int(k.max()) >= 1 << W.CELL_BITS):
        raise ValueError('selection cell index outside the packed range')
    key = torch.zeros(len(k), dtype=torch.long, device=h.device)
    for d in range(k.shape[1]):
        key = (key << W.CELL_BITS) | k[:, d]
    return key


def _shr(z: torch.Tensor, s: int) -> torch.Tensor:
    """Logical right shift of the 64 bits of z (int64 holding a uint64)."""
    return (z >> s) & ((1 << (64 - s)) - 1)


def stable_random(t: torch.Tensor) -> torch.Tensor:
    """core.tuples.stable_random (seed 0) on the GPU: the uint64 numbers as the bits of int64."""
    t = torch.sort(t, dim=1).values
    z = torch.zeros(len(t), dtype=torch.long, device=t.device)
    for j in range(t.shape[1]):
        z = (z ^ t[:, j]) * SR1
        z = z ^ _shr(z, 31)
        z = z * SR2
        z = z ^ _shr(z, 27)
    return z


def u2s(z):
    """Order of uint64 values (as int64 bits) as signed int64 (for comparisons)."""
    return z ^ I64MIN


def np_u2s(z: np.ndarray) -> np.ndarray:
    return (np.asarray(z, np.uint64) ^ np.uint64(1 << 63)).view(np.int64)


def over_index(key: torch.Tensor, over: torch.Tensor):
    """Rows whose key is a cell above K, and the cell's index in ``over`` (sorted)."""
    if not len(over):
        e = torch.zeros(0, dtype=torch.long, device=key.device)
        return e, e
    ci = torch.searchsorted(over, key).clamp(max=len(over) - 1)
    rows = torch.nonzero(over[ci] == key).flatten()
    return rows, ci[rows]


# ---- selection (passes 1 and 2) -------------------------------------------------------------------------------------
def select_state(L: W.MapLayout, workers: int, keep_xyz: bool = True, log=print) -> tuple[dict, np.ndarray | None]:
    """build.select_state on the GPU stream, and the minimum and maximum of the float32 descriptors of the selected
    triples (``hmin``, ``hmax``)."""
    ecfg, sel = B._ecfg()
    if sel.get('rule') != 'cap_random' or sel.get('seed') or sel.get('weight'):
        raise ValueError(f'streamed selection implements cap_random without seed or weight, not {sel}')
    cell = B.cell_size(ecfg, sel)
    tasks = Tasks(L)
    nb = len(tasks)
    t0 = time.perf_counter()
    xyz = np.empty((L.N, 3)) if keep_xyz else None
    T_b = np.zeros(nb, np.int64)
    cnt = Counter()
    zc = dict(dz=0, nan=0, xz=0, dzbad=0)
    zmin, zmax = np.inf, -np.inf
    pts = Points(tasks, workers)
    for k, task, (x, g) in pts:
        t, h = G.block_triples_gpu(task, ecfg, pts=(x, g))
        T_b[k] = len(t)
        cnt.add(cell_keys(h, cell))
        a, b = np.searchsorted(g, [task['lo'], task['hi']])
        own = x[a:b]
        assert len(own) == task['hi'] - task['lo']
        if keep_xyz:
            xyz[task['lo']:task['hi']] = own
        if len(own):
            zmin, zmax = min(zmin, float(own[:, 2].min())), max(zmax, float(own[:, 2].max()))
        zc['xz'] += int(np.count_nonzero(own[:, 2]))
        if len(t):
            X = torch.as_tensor(x, device=DEV)
            loc = torch.searchsorted(torch.as_tensor(g, device=DEV), t)
            zc['dz'] += int(torch.count_nonzero(h[:, 3:]))
            zc['nan'] += int(torch.count_nonzero(~torch.isfinite(h)))
            zc['dzbad'] += int(torch.count_nonzero(h[:, 3] != X[loc[:, 1], 2] - X[loc[:, 0], 2]) +
                               torch.count_nonzero(h[:, 4] != X[loc[:, 2], 2] - X[loc[:, 0], 2]))
        if k % 2000 == 0:
            log(f'  pass 1: block {k} of {nb}, {time.perf_counter() - t0:.0f} s')
    keys, n_all = cnt.result()
    t1 = time.perf_counter()
    T = int(T_b.sum())
    assert int(n_all.sum()) == T
    K = B.cap_k(n_all, float(sel['drop']) * T)
    over_m = n_all > K
    over, over_n = keys[over_m], n_all[over_m]
    w = int(B.WINDOW_SIGMAS * math.sqrt(K) + 100)
    zlo = np.array([(max(K - w, 0) << 64) // int(m) for m in over_n], dtype=np.uint64) if len(over) else \
        np.zeros(0, np.uint64)
    zhi = np.array([min(-((-min(K + w, int(m)) << 64) // int(m)), (1 << 64) - 1) for m in over_n],
                   dtype=np.uint64) if len(over) else np.zeros(0, np.uint64)
    row_off = np.r_[0, np.cumsum(T_b)[:-1]].astype(np.int64)
    log(f'pass 1: {L.N} landmarks, {T} map triples, {len(keys)} cells, K {K}, {len(over)} cells above K, '
        f'{t1 - t0:.0f} s')
    over_g = torch.as_tensor(over, device=DEV)
    zlo_g, zhi_g = torch.as_tensor(np_u2s(zlo), device=DEV), torch.as_tensor(np_u2s(zhi), device=DEV)
    below_c = torch.zeros(len(over), dtype=torch.long, device=DEV)
    below_b = np.zeros(nb, np.int64)
    nonover_b = np.zeros(nb, np.int64)
    wcs, wzs, wrs = [], [], []
    hmin = torch.full((5,), float('inf'), dtype=torch.float32, device=DEV)
    hmax = torch.full((5,), float('-inf'), dtype=torch.float32, device=DEV)
    wmin, wmax = hmin.clone(), hmax.clone()                       # range of all window rows (kept or not)

    def mm(hf):
        nonlocal hmin, hmax
        if len(hf):
            hmin = torch.minimum(hmin, hf.min(0).values)
            hmax = torch.maximum(hmax, hf.max(0).values)
    for k, task, (x, g) in pts:
        t, h = G.block_triples_gpu(task, ecfg, pts=(x, g))
        if len(t) != T_b[k]:
            raise RuntimeError(f'block {k}: {len(t)} triples in pass 2, {T_b[k]} in pass 1')
        key = cell_keys(h, cell)
        rows, c = over_index(key, over_g)
        isover = torch.zeros(len(t), dtype=torch.bool, device=DEV)
        isover[rows] = True
        nonover_b[k] = len(t) - len(rows)
        mm(h[~isover].float())
        z = u2s(stable_random(t[rows]))
        lo_, hi_ = zlo_g[c], zhi_g[c]
        bl = z < lo_
        bc = torch.bincount(c[bl], minlength=len(over))
        below_c += bc
        below_b[k] = int(bl.sum())
        mm(h[rows[bl]].float())
        win = (z >= lo_) & (z <= hi_)
        wcs.append(c[win].int().cpu().numpy())
        wzs.append(z[win].cpu().numpy())
        wrs.append(int(row_off[k]) + rows[win].cpu().numpy())
        if bool(win.any()):
            hw = h[rows[win]].float()
            wmin = torch.minimum(wmin, hw.min(0).values)
            wmax = torch.maximum(wmax, hw.max(0).values)
        if k % 2000 == 0:
            log(f'  pass 2: block {k} of {nb}, {time.perf_counter() - t0:.0f} s')
    pts.close()
    t2 = time.perf_counter()
    below_c = below_c.cpu().numpy()
    wc, wz, wr = np.concatenate(wcs), np.concatenate(wzs), np.concatenate(wrs)
    del wcs, wzs, wrs
    o = np.lexsort((wr, wz, wc))                                  # wz: signed order of the uint64 numbers
    wc, wz, wr = wc[o], wz[o], wr[o]
    del o
    cid = np.arange(len(over))
    st, en = np.searchsorted(wc, cid, 'left'), np.searchsorted(wc, cid, 'right')
    idx = K - 1 - below_c
    if len(over) and ((idx < 0) | (idx >= en - st)).any():
        raise RuntimeError('the K-th triple of a cell lies outside its window: widen WINDOW_SIGMAS')
    thr_s, thr_r = wz[st + idx], wr[st + idx]
    kw = (wz < thr_s[wc]) | ((wz == thr_s[wc]) & (wr <= thr_r[wc]))
    # the kept window rows lie inside the range of all window rows: if that range lies inside the range of the rows
    # kept for sure, the range of the selected rows is the latter; else one more pass (minmax_pass = 1)
    inside = bool(((wmin >= hmin) & (wmax <= hmax)).all())
    blk = np.searchsorted(row_off, wr, 'right') - 1
    win_b = np.bincount(blk[kw], minlength=nb).astype(np.int64)
    kept_b = nonover_b + below_b + win_b
    M = int(kept_b.sum())
    assert M == int(n_all[~over_m].sum()) + K * len(over), 'kept count'
    log(f'pass 2: {len(wz)} window entries, {M} triples kept ({100 * M / T:.1f}%), {t2 - t1:.0f} s')
    thr_z = (thr_s.view(np.uint64) ^ np.uint64(1 << 63)) if len(over) else np.zeros(0, np.uint64)
    state = dict(R=L.R, N=L.N, T=T, M=M, K=K, cells=len(keys), over=over, thr_z=thr_z, thr_r=thr_r, T_b=T_b,
                 kept_b=kept_b, row_off=row_off, removed_share=1 - M / T,
                 occupancy_mean=float((n_all.astype(float) ** 2).sum() / T), occupancy_median=B.weighted_median(n_all),
                 pass1_s=t1 - t0, pass2_s=t2 - t1, hmin=hmin.cpu().numpy(), hmax=hmax.cpu().numpy(),
                 window_entries=int(len(wz)), minmax_pass=0,
                 z_min=zmin, z_max=zmax, **{f'z_{k}': v for k, v in zc.items()})
    if not inside:                                                # the selected rows once more (rare)
        lo_, hi_ = None, None
        for _, _, hf, _ in Selected(L, state, workers):
            if len(hf):
                a_, b_ = hf.min(0).values, hf.max(0).values
                lo_ = a_ if lo_ is None else torch.minimum(lo_, a_)
                hi_ = b_ if hi_ is None else torch.maximum(hi_, b_)
        state.update(hmin=lo_.cpu().numpy(), hmax=hi_.cpu().numpy(), minmax_pass=1)
        log(f'minimum and maximum of the selected rows: one more pass, {time.perf_counter() - t2:.0f} s')
    return state, xyz


# ---- selected triples of a block (passes 3 and 4) -------------------------------------------------------------------
class Selected:
    """The selected triples of every block (global ids, float32 descriptors, selected map row), in map-row order."""

    def __init__(self, L, st, workers):
        self.ecfg, sel = B._ecfg()
        self.cell = B.cell_size(self.ecfg, sel)
        self.tasks = Tasks(L)
        self.st = st
        self.over = torch.as_tensor(st['over'], device=DEV)
        self.thr = torch.as_tensor(np_u2s(st['thr_z']), device=DEV)
        self.thr_r = torch.as_tensor(np.asarray(st['thr_r'], np.int64), device=DEV)
        self.sel_off = np.r_[0, np.cumsum(st['kept_b'])[:-1]].astype(np.int64)
        self.workers = workers

    def __iter__(self):
        pts = Points(self.tasks, self.workers)
        try:
            for k, task, (x, g) in pts:
                t, h = G.block_triples_gpu(task, self.ecfg, pts=(x, g))
                keep = torch.ones(len(t), dtype=torch.bool, device=DEV)
                rows, c = over_index(cell_keys(h, self.cell), self.over)
                if len(rows):
                    z = u2s(stable_random(t[rows]))
                    r = int(self.st['row_off'][k]) + rows
                    tz, tr = self.thr[c], self.thr_r[c]
                    keep[rows] = (z < tz) | ((z == tz) & (r <= tr))
                n = int(keep.sum())
                if n != int(self.st['kept_b'][k]):
                    raise RuntimeError(f'block {k}: {n} triples kept, {self.st["kept_b"][k]} expected')
                yield k, t[keep], h[keep].float(), int(self.sel_off[k])
        finally:
            pts.close()


def grid_of(st, radius: float):
    """Grid origin and key width of build_layout_quota pass (1) from the float32 minimum and maximum."""
    c = 2.0 * float(radius)
    lo = torch.as_tensor(st['hmin'], device=DEV) - c
    hi = torch.as_tensor(st['hmax'], device=DEV)
    imax = int(torch.floor((hi.reshape(1, -1) - lo) / c).long().max().item())
    bits = int(imax + 2).bit_length()
    assert bits * 5 + 5 <= 62
    return lo, bits


def subcell_counts(sel: Selected, lo, bits, radius: float, log=print):
    """Pass 3: (sorted sub-cell keys, counts) of the selected triples (build_layout_quota pass (2))."""
    from ellipse_recog.gpu.layout_cache import _sub_comb
    c, half = 2.0 * float(radius), float(radius)
    mask, lo64 = (1 << bits) - 1, lo.double()
    cnt = Counter()
    t0 = time.perf_counter()
    for k, t, hf, _ in sel:
        if len(t):
            cnt.add(_sub_comb(hf, lo, lo64, bits, 5, half, c, mask, torch, DEV))
        if k % 2000 == 0:
            log(f'  pass 3: block {k}, {time.perf_counter() - t0:.0f} s')
    return cnt.result()


def table_stats(st: dict, gk: np.ndarray, gn: np.ndarray, quota: int = C.QUOTA) -> dict:
    kept = np.minimum(gn, quota)
    return dict(table_entries=int(kept.sum()), table_input=int(st['M']), table_share=float(kept.sum() / max(st['M'], 1)),
                subcells=int(len(gk)), subcells_at_quota=int((gn >= quota).sum()),
                subcells_at_quota_share=float((gn >= quota).mean()) if len(gn) else 0.0,
                table_cells=int(len(np.unique(gk >> 5))))


def write_layout(sel: Selected, path: Path, lo, bits, gk, gn, radius: float, source: str, tmpdir: Path,
                 orig: str = 'row', log=print) -> None:
    """Pass 4 and the layout file of build_layout_quota (the same arrays): kept entries in buckets of sub-cells (temporary
    files), each bucket sorted by (sub-cell, map row)."""
    from ellipse_recog.gpu.layout_cache import VERSION, _sub_comb, quota_keep
    from ellipse_recog.gpu.mapload import NpzWriter
    quota = C.QUOTA
    c, half = 2.0 * float(radius), float(radius)
    mask, lo64 = (1 << bits) - 1, lo.double()
    D = 5
    kept_n = np.minimum(gn, quota)
    K = int(kept_n.sum())
    M = int(sel.st['M'])
    if orig == 'row' and M >= 1 << 31:
        raise ValueError(f'{M} selected triples: the int32 original rows of the layout do not hold them (--orig rank)')
    cum = np.cumsum(kept_n)
    nbk = max(1, int(np.ceil(K / BUCKET)))
    edges = np.searchsorted(cum, np.linspace(0, K, nbk + 1)[1:-1])
    bounds = np.r_[gk[0] - 1 if len(gk) else 0, gk[edges], np.iinfo(np.int64).max]
    bounds_g = torch.as_tensor(bounds, device=DEV)
    gk_g, gn_g = torch.as_tensor(gk, device=DEV), torch.as_tensor(gn, device=DEV)
    seen = torch.zeros(len(gk), dtype=torch.long, device=DEV)
    rec = np.dtype([('comb', '<i8'), ('row', '<i8'), ('tup', '<i4', (3,))])
    tmpdir.mkdir(parents=True, exist_ok=True)
    files = [tmpdir / f'bucket_{os.getpid()}_{j:05d}.bin' for j in range(len(bounds) - 1)]
    handles = [open(f, 'wb') for f in files]
    written = 0
    t0 = time.perf_counter()
    try:
        for k, t, hf, off in sel:
            if not len(t):
                continue
            comb = _sub_comb(hf, lo, lo64, bits, D, half, c, mask, torch, DEV)
            o = torch.argsort(comb, stable=True)
            sc = comb[o]
            first = torch.ones(len(sc), dtype=torch.bool, device=DEV)
            first[1:] = sc[1:] != sc[:-1]
            gstart = torch.nonzero(first).flatten()
            glen = torch.diff(torch.cat([gstart, torch.tensor([len(sc)], device=DEV)]))
            rank = torch.arange(len(sc), device=DEV) - torch.repeat_interleave(gstart, glen)
            gi = torch.searchsorted(gk_g, sc)
            pos = seen[gi] + rank
            n0 = gn_g[gi]
            i = (pos * quota + n0 - 1) // n0
            keep = (n0 <= quota) | ((i < quota) & ((i * n0) // quota == pos))      # layout_cache.quota_keep 'even'
            seen.index_add_(0, gi[gstart], glen)
            s = o[keep]
            r = np.empty(len(s), rec)
            r['comb'] = comb[s].cpu().numpy()
            r['row'] = off + s.cpu().numpy()
            r['tup'] = t[s].int().cpu().numpy()
            bj = np.searchsorted(bounds, r['comb'], 'left') - 1
            ob = np.argsort(bj, kind='stable')
            r, bj = r[ob], bj[ob]
            cuts = np.searchsorted(bj, np.arange(len(files) + 1))
            for j in np.flatnonzero(np.diff(cuts)):
                handles[j].write(r[cuts[j]:cuts[j + 1]].tobytes())
            written += len(r)
            if k % 2000 == 0:
                log(f'  pass 4: block {k}, {written} kept, {time.perf_counter() - t0:.0f} s')
        for f in handles:
            f.close()
        assert written == K, (written, K)
        assert int((seen.cpu().numpy() != gn).sum()) == 0
        cells = gk >> D
        first = np.r_[True, cells[1:] != cells[:-1]]
        ukeys = cells[first]
        crank = np.cumsum(first) - 1
        NS = 1 << D
        sub_n = np.zeros(len(ukeys) * NS, np.int64)
        sub_n[crank * NS + (gk & (NS - 1))] = kept_n
        substart = np.zeros(len(sub_n) + 1, np.int64)
        substart[1:] = np.cumsum(sub_n)
        cstart = np.r_[substart[::NS][:len(ukeys)], K].astype(np.int64)
        assert substart[-1] == K and K < 2 ** 31
        rank_base = [0]

        def bucket(j, field):
            b = np.fromfile(files[j], dtype=rec)
            b = b[np.lexsort((b['row'], b['comb']))]
            if field == 'row':
                if orig == 'rank':                    # rank of the map row among the kept entries (same order)
                    return b['row']
                return b['row'].astype(np.int32)
            return b[field]
        rows_sorted = None
        if orig == 'rank':                            # global ranks: sort all kept rows once (int64)
            allrows = np.concatenate([np.fromfile(f, dtype=rec)['row'] for f in files])
            rows_sorted = np.sort(allrows)
            del allrows

        def orig_parts():
            for j in range(len(files)):
                r = bucket(j, 'row')
                if orig == 'rank':
                    r = np.searchsorted(rows_sorted, r).astype(np.int32)
                yield r
        tmpw = path.with_name(path.stem + f'.tmp{os.getpid()}.npz')
        w = NpzWriter(tmpw)
        try:
            w.add('version', VERSION)
            w.add('source', source)
            w.add('radius', float(radius))
            w.add('form', 'sub')
            w.add('dim', int(D))
            w.add('width', 3)
            w.add('M', int(K))
            w.add('lo', lo.cpu().numpy().astype(np.float32))
            w.add('bits', int(bits))
            w.add('ukeys', ukeys)
            w.add('cstart', cstart.astype(np.int32))
            w.add('substart', substart.astype(np.int32))
            w.add('quota', int(quota))
            w.add('quota_mode', 'even')
            w.add('M_full', int(M))
            if orig == 'rank':
                w.add('orig_rule', 'rank')
            w.stream('orig', (K,), np.int32, orig_parts())
            w.stream('mtup', (K, 3), np.int32, (bucket(j, 'tup') for j in range(len(files))))
            w.close()
            tmpw.replace(path)
        finally:
            if tmpw.exists():
                tmpw.unlink()
        del rank_base
    finally:
        for f in handles:
            if not f.closed:
                f.close()
        for f in files:
            f.unlink(missing_ok=True)
    log(f'layout {path.name}: {M} triples, kept {K} ({100 * K / max(M, 1):.1f}%), {len(ukeys)} cells, '
        f'pass 4 and write {time.perf_counter() - t0:.0f} s')


# ---- commands ------------------------------------------------------------------------------------------------------
def _state_np(st: dict) -> dict:
    return {k: np.asarray(v) for k, v in st.items()}


def cmd_build(a):
    from ellipse_recog.gpu.layout_cache import _source
    wd = C.map_dir(a.R, a.kind)
    info_f = wd.parent / 'build.json'
    if info_f.exists():
        print(f'{info_f} exists')
        return
    torch.set_num_threads(1)
    L = B.layout_of(a.R)
    ecfg, _ = B._ecfg()
    t0 = time.perf_counter()
    sf = wd.parent / 'select.npz'
    if sf.exists():
        st = dict(np.load(sf))
    else:
        st, xyz = select_state(L, a.workers, keep_xyz=not a.table_only, log=lambda s: print(s, flush=True))
        t1 = time.perf_counter()
        if not a.table_only:
            B.write_landmarks(wd, xyz)
            B.write_thin_cache(wd, xyz, st['M'])
        del xyz
        st['files_s'] = time.perf_counter() - t1
        st['select_s'] = t1 - t0
        sf.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sf.with_suffix('.tmp.npz'), **_state_np(st))
        sf.with_suffix('.tmp.npz').replace(sf)
    if a.stage == 'select':                      # resumable pieces: the selection state is kept in select.npz
        print(f'select R {a.R}: {int(st["N"])} landmarks, {int(st["T"])} -> {int(st["M"])} triples', flush=True)
        return
    t2 = time.perf_counter()
    lo, bits = grid_of(st, ecfg.hash_radius)
    sel = Selected(L, st, a.workers)
    gk, gn = subcell_counts(sel, lo, bits, ecfg.hash_radius, log=lambda s: print(s, flush=True))
    t3 = time.perf_counter()
    print(f'pass 3: {len(gk)} sub-cells, {t3 - t2:.0f} s', flush=True)
    cache, path = C.cache_path(wd), C.layout_file(wd)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = json.dumps({}) if a.table_only else json.dumps(_source(cache))     # table only: no engine cache
    # SYNTH_TABLE_DIR: the table and its temporary buckets on another disk, linked next to the engine cache
    tdir = Path(os.environ['SYNTH_TABLE_DIR']) if os.environ.get('SYNTH_TABLE_DIR') else None
    real = tdir / path.name if tdir else path
    if path.is_symlink():
        path.unlink()
    write_layout(sel, real, lo, bits, gk, gn, ecfg.hash_radius, source, (tdir if tdir else C.OUT) / 'tmp',
                 orig=a.orig, log=lambda s: print(s, flush=True))
    if tdir:
        path.symlink_to(real)
    t4 = time.perf_counter()
    p = B.chance_value(a)
    B.write_chance(wd, a.R, p)
    info = dict(R=a.R, landmarks=int(st['N']), area_km2=W.area_km2(a.R), map_triples=int(st['T']),
                selected=int(st['M']), select_cap=int(st['K']), select_cells=int(st['cells']),
                select_removed_share=float(st['removed_share']), occupancy_mean=float(st['occupancy_mean']),
                occupancy_median=float(st['occupancy_median']), **B.layout_stats(path),
                select_s=float(st['select_s']), files_s=float(st['files_s']), table_s=t4 - t2, pass3_s=t3 - t2,
                pass4_s=t4 - t3, build_s=float(st['select_s']) + float(st['files_s']) + t4 - t2, blocks=len(sel.tasks),
                z_dz_nonzero=int(st['z_dz']), z_nan=int(st['z_nan']), z_x_nonzero=int(st['z_xz']),
                z_dz_mismatch=int(st['z_dzbad']), z_min=float(st['z_min']), z_max=float(st['z_max']), world=C.WORLD,
                chance_p=p, workers=a.workers, stream='gpu', orig_rule=a.orig, table_only=bool(a.table_only),
                rss_peak_gib=peak_gib())
    C.write_json(info_f, info)
    print(json.dumps(info), flush=True)


def cmd_qtable(a):
    """The table of the quota SYNTH_QUOTA for a built map: passes 3 and 4 on the selection of the map (select.npz), with
    the grid origin and key width of the design table (they depend only on the selected triples); the layout file
    ``...layout-subq<Q>e-...`` next to the map's engine cache and the table statistics in table_q<Q>.json."""
    from ellipse_recog.gpu.layout_cache import _source
    if C.QUOTA == C.DESIGN_QUOTA:
        raise ValueError('qtable is for a quota other than the design quota (build makes that table)')
    wd = C.map_dir(a.R, a.kind)
    info_f = wd.parent / f'table_q{C.QUOTA}.json'
    path = C.layout_file(wd)
    if info_f.exists() and path.exists():
        print(f'{info_f} and {path.name} exist')
        return
    # SYNTH_TABLE_DIR: the table (and the temporary buckets) on another disk, linked next to the engine cache
    tdir = Path(os.environ['SYNTH_TABLE_DIR']) if os.environ.get('SYNTH_TABLE_DIR') else None
    real = tdir / path.name if tdir else path
    torch.set_num_threads(1)
    L = B.layout_of(a.R)
    ecfg, _ = B._ecfg()
    st = dict(np.load(wd.parent / 'select.npz'))
    dz = C.layout_file(wd, C.DESIGN_QUOTA)
    if dz.exists():
        with np.load(dz) as z:
            lo, bits = torch.as_tensor(z['lo'], device=DEV), int(z['bits'])
    else:                                       # design table removed: the grid from the selection state (the same)
        lo, bits = grid_of(st, ecfg.hash_radius)
    t0 = time.perf_counter()
    sel = Selected(L, st, a.workers)
    gk, gn = subcell_counts(sel, lo, bits, ecfg.hash_radius, log=lambda s: print(s, flush=True))
    t1 = time.perf_counter()
    # disk: the kept entries exactly (pass 3), 28 bytes each in the buckets and 16 in the table, before any write
    need = int(np.minimum(gn, C.QUOTA).sum()) * 44 / 1e9
    target = tdir if tdir else path.parent
    free = __import__('shutil').disk_usage(target).free / 1e9
    floor = float(os.environ.get('SYNTH_DISK_FLOOR_GB', 20 if tdir else 40))
    if free - need < floor:
        print(f'STOP: {target} has {free:.0f} GB free, the table needs {need:.1f} GB, the floor is {floor:.0f} GB',
              flush=True)
        sys.exit(4)
    print(f'disk {target}: {free:.0f} GB free, the table needs {need:.1f} GB', flush=True)
    if path.is_symlink():
        path.unlink()
    write_layout(sel, real, lo, bits, gk, gn, ecfg.hash_radius, json.dumps(_source(C.cache_path(wd))),
                 (tdir if tdir else C.OUT) / 'tmp', orig='row', log=lambda s: print(s, flush=True))
    if tdir:
        path.symlink_to(real)
    t2 = time.perf_counter()
    info = dict(R=a.R, quota=C.QUOTA, **B.layout_stats(path), pass3_s=t1 - t0, pass4_s=t2 - t1, table_s=t2 - t0,
                world=C.WORLD, workers=a.workers, table_file_bytes=int(real.stat().st_size), table_file=str(real),
                rss_peak_gib=peak_gib())
    C.write_json(info_f, info)
    print(json.dumps(info), flush=True)


def cmd_stats(a):
    """Passes 1 to 3: map triples, selected, table entries, share kept, sub-cells, share at the quota (no files)."""
    out_f = C.OUT / 'stats' / f'stats_R{a.R}.json'
    if out_f.exists():
        print(f'{out_f} exists')
        return
    torch.set_num_threads(1)
    L = B.layout_of(a.R)
    ecfg, _ = B._ecfg()
    t0 = time.perf_counter()
    sf = C.OUT / 'stats' / f'select_R{a.R}.npz'
    if sf.exists():
        st = dict(np.load(sf))
    else:
        st, _ = select_state(L, a.workers, keep_xyz=False, log=lambda s: print(s, flush=True))
        st['select_s'] = time.perf_counter() - t0
        sf.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sf.with_suffix('.tmp.npz'), **_state_np(st))
        sf.with_suffix('.tmp.npz').replace(sf)
    if a.stage == 'select':
        print(f'select R {a.R}: {int(st["N"])} landmarks, {int(st["T"])} -> {int(st["M"])} triples', flush=True)
        return
    t1 = time.perf_counter()
    lo, bits = grid_of(st, ecfg.hash_radius)
    gk, gn = subcell_counts(Selected(L, st, a.workers), lo, bits, ecfg.hash_radius, log=lambda s: print(s, flush=True))
    t2 = time.perf_counter()
    res = dict(R=a.R, world=C.WORLD, landmarks=int(st['N']), area_km2=W.area_km2(a.R), map_triples=int(st['T']),
               selected=int(st['M']), select_cap=int(st['K']), **table_stats(st, gk, gn),
               select_s=float(st['select_s']), pass1_s=float(st['pass1_s']), pass2_s=float(st['pass2_s']),
               pass3_s=t2 - t1, z_nan=int(st['z_nan']), z_dz_mismatch=int(st['z_dzbad']), workers=a.workers,
               rss_peak_gib=peak_gib())
    C.write_json(out_f, res)
    print(json.dumps(res), flush=True)


def cmd_compare(a):
    """The selection state and every array of the layout of map kind ``a.kind`` against kind s (build.py), and the
    landmarks; the source fields differ (other cache file)."""
    wa, wb = C.map_dir(a.R, 's'), C.map_dir(a.R, a.kind)
    sa, sb = dict(np.load(wa.parent / 'select.npz')), dict(np.load(wb.parent / 'select.npz'))
    keys = ('N', 'T', 'M', 'K', 'cells', 'over', 'thr_z', 'thr_r', 'T_b', 'kept_b', 'row_off')
    out = dict(R=a.R, world=C.WORLD, select_equal={k: bool(np.array_equal(sa[k], sb[k])) for k in keys})
    za, zb = np.load(C.layout_file(wa)), np.load(C.layout_file(wb))
    lk = ('mtup', 'orig', 'substart', 'cstart', 'ukeys', 'lo', 'bits', 'M', 'M_full', 'quota', 'quota_mode', 'dim',
          'width', 'form', 'radius', 'version')
    out['layout_equal'] = {k: bool(np.array_equal(za[k], zb[k])) for k in lk}
    out['layout_entries'] = int(za['M'])
    out['layout_input'] = int(za['M_full'])
    la, lb = np.load(wa / 'landmarks.npz')['xyz'], np.load(wb / 'landmarks.npz')['xyz']
    out['landmarks_equal'] = bool(np.array_equal(la, lb))
    out['all_equal'] = all(out['select_equal'].values()) and all(out['layout_equal'].values()) and out['landmarks_equal']
    C.write_json(C.OUT / 'checks' / f'gstream_build_R{a.R}.json', out)
    print(json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'stats', 'compare', 'qtable'])
    ap.add_argument('--R', type=int, required=True)
    ap.add_argument('--kind', default='s')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--orig', default='row', choices=['row', 'rank'])
    ap.add_argument('--table-only', action='store_true', help='no landmarks.npz and engine cache (reduced runs)')
    ap.add_argument('--stage', default='all', choices=['all', 'select'], help='select: passes 1 and 2 only (pieces)')
    a = ap.parse_args()
    os.environ.setdefault('WORK_ROOT', str(C.MAIN / 'data' / 'work'))
    # at most 10 GB of GPU memory (shared lock; the caching allocator otherwise keeps what the passes reserved)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 10 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
