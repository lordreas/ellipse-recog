"""Descriptor stores of the agent "desc" (docs/sat_desc.md): SuperPoint dense descriptors at 0.5 m per pixel, sampled
at the landmarks, reduced to 32 numbers by a PCA of MAP descriptors only and stored as 8-bit codes (32 bytes per
landmark). No query image and no truth is used for the map store or the PCA.

``pca``: the PCA (mean, basis, scale) from the map descriptors of the flight-area map (``ds_d2.py --map-raster``
output ``sp50r_h5k`` / ``_h12k``, map side only) -> desc/pca_sp50_m32.npz.
``map``: codes of the landmarks of the 2,460 km2 box inside a square around the map centre (``--half``), in blocks
of 1,024 m on a fixed grid (one raster window of the block plus 32 m and one dense map per block, several
processes), for both landmark sets: ``h5k`` (``pieces/landmarks_big_d_harris05_d5k_z19_h24800.npy``, the global ids
of the piece files) and ``h12k`` (the dense count set ``cache/g2/countset_harris05_d12k_ow4_h24800.npz``);
-> desc/map/sp50_m32_<set>.npy (int8, one row per landmark; rows never computed stay 0 = no descriptor) and the mask
of the done blocks desc/map/sp50_m32_done.npy.
``query``: codes of the tune query corners at R rotation banks (the drone image north-up for heading 2 pi b / R)
-> desc/query/sp50_m32_R<R>_<pset>.npz (per frame (R, n, 32) int8).

    $M scripts/aerial/ds_mapdesc.py pca
    DS_DEVICE=cpu OMP_NUM_THREADS=4 $M scripts/aerial/ds_mapdesc.py map --half 5600 --workers 3
    $M scripts/aerial/ds_mapdesc.py query --R 12
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

PCA = f'{D.DESC}/pca_sp50_m32.npz'
DIM = 32
GSD = 0.5
BLOCK = 512.0                                          # metres of a block core (1,024 pixels at 0.5 m)
MARGIN_PX = 64
SETS = {'h5k': '/home/leonard/git/ellipse-recog/data/work/demos/aerial/pieces/landmarks_big_d_harris05_d5k_z19_h24800.npy',
        'h12k': '/home/leonard/git/ellipse-recog/data/work/demos/aerial/cache/g2/countset_harris05_d12k_ow4_h24800.npz'}


def landmarks(name):
    p = SETS[name]
    if p.endswith('.npy'):
        return np.load(p, mmap_mode='r')
    return np.load(p)['x']


def fit_pca():
    X = []
    for ps in ('h5k', 'h12k'):
        z = np.load(f'{D.DESC}/d2/sp50r_{ps}.npz')
        X.append(z['fit_m'].astype(np.float64))
    X = np.concatenate(X)
    mu = X.mean(0)
    w, V = np.linalg.eigh((X - mu).T @ (X - mu) / len(X))
    o = np.argsort(-w)
    sd = np.sqrt(np.maximum(w[o][:DIM], 1e-12))
    np.savez(PCA, mu=mu.astype(np.float32), V=V[:, o][:, :DIM].astype(np.float32), scale=(127.0 / (4.0 * sd)).astype(np.float32),
             n=len(X), source='sp50r_h5k + sp50r_h12k map descriptors (flight-area map, raster at 0.5 m)')
    print(f'PCA from {len(X)} map descriptors; explained share of the first {DIM}: {w[o][:DIM].sum() / w.sum():.3f}')


class Coder:
    """L2-normalised SuperPoint descriptors (torch) -> int8 codes of the map PCA."""

    def __init__(self, dev):
        import torch
        z = np.load(PCA)
        self.mu = torch.as_tensor(z['mu'], device=dev)
        self.V = torch.as_tensor(z['V'], device=dev)
        self.s = torch.as_tensor(z['scale'], device=dev)

    def __call__(self, d):
        import torch
        return torch.clamp(torch.round(((d.float() - self.mu) @ self.V) * self.s), -127, 127).to(torch.int8)


CEN = np.array([285.4, 234.6])                         # centre of the piece box (lr_common.CENTRE)
GLO = CEN - 24800.0
NB = int(math.ceil(49600.0 / BLOCK))
_W = {}


class Grid:
    """The store of one map (``aerial/mapdef.py``): landmark sets, output files and the block grid. AMtown: the old
    files and the grid of the 2,460 km2 box (97 x 97 blocks from CEN - 24.8 km); another map: the files of its own
    folder (``<desc>/map/sp50_m32_<set>_<tag>.npy``) and blocks from the lower corner of its box."""

    def __init__(self, area=None, half=None):
        from ellipse_recog.aerial import mapdef as MD
        md = MD.get(area)
        self.md = md
        self.am = md.name == MD.AMTOWN.name                # AMtown (also with other product folders: checks)
        if self.am:
            self.sets = dict(SETS)
            self.out = {n: f'{md.desc}/map/sp50_m32_{n}.npy' for n in SETS}
            self.done = f'{md.desc}/map/sp50_m32_done.npy'
            self.glo, self.nb, self.cen = GLO, (NB, NB), CEN
            self.want_box = (CEN - half, CEN + half)
        else:
            t = md.tag(half)
            e0, n0, e1, n1 = md.box_for(half)
            self.sets = {'h5k': f'{md.pieces}/landmarks_big_d_harris05_d5k_z19_{t}.npy',
                         'h12k': f'{md.g2}/countset_harris05_d12k_ow4_{t}.npz'}
            self.out = {n: f'{md.desc}/map/sp50_m32_{n}_{t}.npy' for n in self.sets}
            self.done = f'{md.desc}/map/sp50_m32_done_{t}.npy'
            self.glo = np.array([e0, n0]) - md.shift()     # landmarks are in the truth frame (shift subtracted)
            self.nb = (int(math.ceil((e1 - e0) / BLOCK + 1e-9)) + 1, int(math.ceil((n1 - n0) / BLOCK + 1e-9)) + 1)
            self.cen = np.asarray(md.centre, np.float64)
            self.want_box = (self.glo - 1.0, self.glo + BLOCK * np.array(self.nb) + 1.0)

    def landmarks(self, name):
        p = self.sets[name]
        if p.endswith('.npy'):
            return np.load(p, mmap_mode='r')
        return np.load(p)['x']


def _init(area=None, half=None):
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    g = Grid(area, half)
    _W['grid'] = g
    _W['dsc'] = D.Describer('sp')
    _W['ras'] = D.Rasterizer(GSD, area=g.md)
    _W['cod'] = Coder(_W['dsc'].dev)
    _W['x'] = {n: g.landmarks(n) for n in g.sets}
    _W['out'] = {n: np.load(g.out[n], mmap_mode='r+') for n in g.sets}


def _block(job):
    """Codes of the landmarks of every set in block (i, j): one raster window (the block plus 32 m), one dense map."""
    i, j, rows = job
    dsc, ras, cod, glo = _W['dsc'], _W['ras'], _W['cod'], _W['grid'].glo
    e0 = glo[0] + i * BLOCK - MARGIN_PX * GSD
    n1 = glo[1] + (j + 1) * BLOCK + MARGIN_PX * GSD
    W = int(round(BLOCK / GSD)) + 2 * MARGIN_PX
    img, _ = ras.raster(e0, n1, W, W)
    f = dsc.dense(img[None])
    for name, r in rows.items():
        if not len(r):
            continue
        xb = np.asarray(_W['x'][name][r], np.float64)
        uv = np.c_[(xb[:, 0] - e0) / GSD - 0.5, (n1 - xb[:, 1]) / GSD - 0.5]
        _W['out'][name][r] = cod(dsc.sample(f, [uv], (W, W))[0]).cpu().numpy()
    for o in _W['out'].values():
        o.flush()
    return i, j


def build_map(half, workers, area=None, blocks=None):
    """Codes of every landmark of the map's sets, block by block (resumable through the mask of the done blocks).
    ``blocks``: only these (i, j) (identity checks; the mask is not written)."""
    g = Grid(area, half)
    NBx, NBy = g.nb
    os.makedirs(os.path.dirname(g.done), exist_ok=True)
    done = np.load(g.done) if os.path.exists(g.done) else np.zeros((NBx, NBy), bool)
    want = np.zeros((NBx, NBy), bool)
    c0 = np.floor((g.want_box[0] - g.glo) / BLOCK).astype(int)
    c1 = np.floor((g.want_box[1] - g.glo) / BLOCK).astype(int)
    want[max(c0[0], 0):min(c1[0], NBx - 1) + 1, max(c0[1], 0):min(c1[1], NBy - 1) + 1] = True
    if blocks is not None:
        want[:] = False
        done = np.zeros_like(done)
        for i, j in blocks:
            want[i, j] = True
    todo = [tuple(v) for v in np.argwhere(want & ~done)]
    # nearest the flight area (the map centre) first
    todo.sort(key=lambda ij: float(np.abs(g.glo + (np.array(ij) + 0.5) * BLOCK - g.cen).max()))
    index = {}
    for name in g.sets:
        x = np.asarray(g.landmarks(name), np.float64)
        out_path = g.out[name]
        if not os.path.exists(out_path):
            np.lib.format.open_memmap(out_path, mode='w+', dtype=np.int8, shape=(len(x), DIM)).flush()
        ij = np.floor((x - g.glo) / BLOCK).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < NBx) & (ij[:, 1] >= 0) & (ij[:, 1] < NBy)
        key = np.where(ok, ij[:, 0] * NBy + ij[:, 1], -1)
        order = np.argsort(key, kind='stable')
        index[name] = (key[order], order)
        print(f'{name}: {len(x)} landmarks ({int((~ok).sum())} outside the block grid)', flush=True)
        if (~ok).any() and not g.am:
            raise SystemExit(f'{name}: landmarks outside the block grid')
    jobs = []
    for i, j in todo:
        k = i * NBy + j
        rows = {}
        for name, (ks, order) in index.items():
            a, b = np.searchsorted(ks, k), np.searchsorted(ks, k, side='right')
            rows[name] = order[a:b]
        if not any(len(r) for r in rows.values()):    # no landmark in the block (sea, border): nothing to describe
            done[i, j] = True
            continue
        jobs.append((int(i), int(j), rows))
    print(f'{len(jobs)} blocks to do, {workers} workers', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(g.md, half)) as ex:
        for n, (i, j) in enumerate(ex.map(_block, jobs, chunksize=1)):
            done[i, j] = True
            if n % 25 == 0 or n == len(jobs) - 1:
                if blocks is None:
                    np.save(g.done, done)
                print(f'block {n + 1}/{len(jobs)} {time.time() - t0:.0f} s', flush=True)
    if blocks is None:
        np.save(g.done, done)
    print(f'done in {time.time() - t0:.0f} s', flush=True)
    return g


def build_query(R, psets):
    dsc = D.Describer('sp')
    cod = Coder(dsc.dev)
    frames = D.tune_frames()
    os.makedirs(f'{D.DESC}/query', exist_ok=True)
    for ps in psets:
        out = {}
        t0 = time.time()
        for fr in frames:
            img, valid, nad = D.load_drone(int(fr))
            S = D.canvas_size(valid, nad, GSD)
            q, _ = D.drone_points(ps, int(fr))
            angs = [2 * math.pi * b / R for b in range(R)]
            cv = np.stack([D.rotated_canvas(img, valid, nad, th, GSD, S)[0] for th in angs])
            codes = np.zeros((R, len(q), DIM), np.int8)
            for b0 in range(0, R, 12):
                f = dsc.dense(cv[b0:b0 + 12])
                smp = dsc.sample(f, [D.canvas_pixels(q, angs[b], GSD, S) for b in range(b0, min(R, b0 + 12))], (S, S))
                for n, d in enumerate(smp):
                    codes[b0 + n] = cod(d).cpu().numpy()
            out[f'f{int(fr)}'] = codes
        np.savez(f'{D.DESC}/query/sp50_m32_R{R}_{ps}.npz', **out)
        print(f'{ps}: {len(frames)} queries, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['pca', 'map', 'query'])
    ap.add_argument('--set', default='h5k')
    ap.add_argument('--area', default='amtown', help='map definition (aerial/mapdef.py); the PCA, network, resolution '
                                                     'and code format stay those of AMtown (nothing is fitted again)')
    ap.add_argument('--half', type=float, default=None,
                    help='AMtown: blocks within +-half (default 5600); another map: half width of its square box '
                         '(none: the fixed box)')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--R', type=int, default=12)
    ap.add_argument('--psets', nargs='+', default=['h5k'])
    a = ap.parse_args()
    if a.what == 'pca':
        fit_pca()
    elif a.what == 'map':
        if a.area == 'amtown' and a.half is None:
            a.half = 5600.0                            # the old default
        build_map(a.half, a.workers, a.area)
    else:
        build_query(a.R, a.psets)
