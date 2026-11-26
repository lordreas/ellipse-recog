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
BLOCK = 1024.0                                         # metres of a block core (2,048 pixels at 0.5 m)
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


def _init():
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    _W['dsc'] = D.Describer('sp')
    _W['ras'] = D.Rasterizer(GSD)
    _W['cod'] = Coder(_W['dsc'].dev)
    _W['x'] = {n: landmarks(n) for n in SETS}
    _W['out'] = {n: np.load(f'{D.DESC}/map/sp50_m32_{n}.npy', mmap_mode='r+') for n in SETS}


def _block(job):
    """Codes of the landmarks of every set in block (i, j): one raster window (the block plus 32 m), one dense map."""
    i, j, rows = job
    dsc, ras, cod = _W['dsc'], _W['ras'], _W['cod']
    e0 = GLO[0] + i * BLOCK - MARGIN_PX * GSD
    n1 = GLO[1] + (j + 1) * BLOCK + MARGIN_PX * GSD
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


def build_map(half, workers):
    os.makedirs(f'{D.DESC}/map', exist_ok=True)
    done_path = f'{D.DESC}/map/sp50_m32_done.npy'
    done = np.load(done_path) if os.path.exists(done_path) else np.zeros((NB, NB), bool)
    want = np.zeros((NB, NB), bool)
    c0 = np.floor((CEN - half - GLO) / BLOCK).astype(int)
    c1 = np.floor((CEN + half - GLO) / BLOCK).astype(int)
    want[max(c0[0], 0):min(c1[0], NB - 1) + 1, max(c0[1], 0):min(c1[1], NB - 1) + 1] = True
    todo = [tuple(v) for v in np.argwhere(want & ~done)]
    # nearest the flight area first
    todo.sort(key=lambda ij: float(np.abs(GLO + (np.array(ij) + 0.5) * BLOCK - CEN).max()))
    index = {}
    for name in SETS:
        x = np.asarray(landmarks(name), np.float64)
        out_path = f'{D.DESC}/map/sp50_m32_{name}.npy'
        if not os.path.exists(out_path):
            np.lib.format.open_memmap(out_path, mode='w+', dtype=np.int8, shape=(len(x), DIM)).flush()
        ij = np.floor((x - GLO) / BLOCK).astype(np.int64)
        ok = np.all((ij >= 0) & (ij < NB), 1)
        key = np.where(ok, ij[:, 0] * NB + ij[:, 1], -1)
        order = np.argsort(key, kind='stable')
        index[name] = (key[order], order)
        print(f'{name}: {len(x)} landmarks ({int((~ok).sum())} outside the block grid)', flush=True)
    jobs = []
    for i, j in todo:
        k = i * NB + j
        rows = {}
        for name, (ks, order) in index.items():
            a, b = np.searchsorted(ks, k), np.searchsorted(ks, k, side='right')
            rows[name] = order[a:b]
        jobs.append((int(i), int(j), rows))
    print(f'{len(jobs)} blocks to do, {workers} workers', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for n, (i, j) in enumerate(ex.map(_block, jobs, chunksize=1)):
            done[i, j] = True
            if n % 25 == 0 or n == len(jobs) - 1:
                np.save(done_path, done)
                print(f'block {n + 1}/{len(jobs)} {time.time() - t0:.0f} s', flush=True)
    np.save(done_path, done)
    print(f'done in {time.time() - t0:.0f} s', flush=True)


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
    ap.add_argument('--half', type=float, default=5600.0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--R', type=int, default=12)
    ap.add_argument('--psets', nargs='+', default=['h5k'])
    a = ap.parse_args()
    if a.what == 'pca':
        fit_pca()
    elif a.what == 'map':
        build_map(a.half, a.workers)
    else:
        build_query(a.R, a.psets)
