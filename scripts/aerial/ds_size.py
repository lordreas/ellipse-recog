"""Code-size ablation of the descriptor variant (agent "desc", docs/sat_desc.md section 9 "Code size"; AMtown01 tune
part only).

Every code is computed from the raw SuperPoint dense descriptor (256 numbers, L2-normalised, 0.5 m per pixel) by a
fixed transform ``T``; the similarity of two codes is the cosine of their vectors (for binary codes the cosine of the
+-1 vectors = 1 - 2 Hamming / bits; for product quantisation the cosine of the reconstructions). The PCA is the one of
the stores (map descriptors of the AMtown01 flight-area map, ``fit_pca`` of ``ds_mapdesc.py``), here with 128
components; its first 32 are those of the stored 32-byte codes.

Codes (bytes per corner): ``raw`` (256 numbers, 512 bytes as float16), ``pca64`` / ``pca32`` / ``pca16`` / ``pca8`` /
``pca4`` / ``pca2`` (the first M PCA numbers at 8 bits: M bytes), ``bin128`` / ``bin64`` / ``bin32`` / ``bin16``
(signs of the first N PCA numbers: N / 8 bytes), ``q4x16`` (the first 16 PCA numbers at 4 bits: 8 bytes), ``pq8``
(product quantisation of the first 32 PCA numbers: 8 sub-vectors of 4 numbers, 256 centres each: 8 bytes).

Steps:
- ``pca``      the PCA with 128 components and the product-quantisation code books -> desc/size/model.npz;
- ``select``   selectivity of every code on the D2 pairs (``desc/d2/sp50r_h12k.npz``; 12 banks; after the direction
               test): the thresholds at 1/8 and 1/64 of the chance pairs (the realised chance share where the code has
               ties), the share of true pairs kept, the bits at 80% kept -> results/ds-size-select.csv,
               desc/size/thr.json;
- ``rawmap``   raw descriptors of the dense map corners in the box of the 625 km2 runs and their control (pieces of
               ``sc_global.nested(25)`` and ``sc_r1_check.control_pieces(25)``, plus 600 m) -> desc/size/raw_h12k.npy
               (float16) and the count-set rows it holds; the box-order index of the dense pieces;
- ``rawquery`` raw descriptors of the tune query corners (dense) at 12 banks -> desc/size/raw_query_R12_h12k.npz.

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python"
    $M scripts/aerial/ds_size.py pca; $M scripts/aerial/ds_size.py select
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

SIZE = f'{D.DESC}/size'
CODES = {'raw': 512, 'pca64': 64, 'pca32': 32, 'pca16': 16, 'pca8': 8, 'pca4': 4, 'pca2': 2, 'bin128': 16,
         'bin64': 8, 'bin32': 4, 'bin16': 2, 'q4x16': 8, 'pq8': 8}


# ------------------------------------------------------------------------------------------------ model
def fit_model():
    from ds_mapdesc import PCA as PCA32
    X = np.concatenate([np.load(f'{D.DESC}/d2/sp50r_{ps}.npz')['fit_m'].astype(np.float64) for ps in ('h5k', 'h12k')])
    mu = X.mean(0)
    w, V = np.linalg.eigh((X - mu).T @ (X - mu) / len(X))
    o = np.argsort(-w)
    V, sd = V[:, o][:, :128], np.sqrt(np.maximum(w[o][:128], 1e-12))
    z32 = np.load(PCA32)
    s = np.sign((V[:, :32] * z32['V'].astype(np.float64)).sum(0))       # same signs as the stored basis
    V[:, :32] *= s
    assert np.allclose(V[:, :32], z32['V'], atol=1e-4), 'the first 32 components differ from the stored PCA'
    Z = (X - mu) @ V[:, :32]
    rng = np.random.default_rng(0)
    books = []
    for m in range(8):                                  # product quantisation: k-means, 256 centres per sub-vector
        sub = Z[:, 4 * m:4 * m + 4]
        C = sub[rng.choice(len(sub), 256, replace=False)].copy()
        for _ in range(25):
            lab = np.argmin(((sub[:, None] - C[None]) ** 2).sum(-1), 1)
            for k in range(256):
                if np.any(lab == k):
                    C[k] = sub[lab == k].mean(0)
        books.append(C)
    np.savez(f'{SIZE}/model.npz', mu=mu, V=V, sd=sd, books=np.stack(books), n_fit=len(X))
    print(f'PCA 128 from {len(X)} map descriptors; first 32 equal to the stored basis; code books 8 x 256')


_M = {}


def model():
    if not _M:
        z = np.load(f'{SIZE}/model.npz')
        _M.update({k: z[k] for k in z.files})
    return _M


def transform(x, code):
    """Code vectors (n, d) float32 of raw descriptors x (n, 256) (any float type; L2-normalised by the network)."""
    if code == 'raw':
        return np.asarray(x, np.float32)
    m = model()
    z = (np.asarray(x, np.float64) - m['mu']) @ m['V']
    if code.startswith('pca'):
        k = int(code[3:])
        return np.clip(np.round(z[:, :k] * (127.0 / (4.0 * m['sd'][:k]))), -127, 127).astype(np.float32)
    if code.startswith('bin'):
        k = int(code[3:])
        return np.where(z[:, :k] > 0, 1.0, -1.0).astype(np.float32)
    if code == 'q4x16':
        return np.clip(np.round(z[:, :16] * (7.0 / (4.0 * m['sd'][:16]))), -7, 7).astype(np.float32)
    if code == 'pq8':
        out = np.empty((len(z), 32), np.float32)
        for k in range(8):
            C = m['books'][k]
            sub = z[:, 4 * k:4 * k + 4]
            lab = np.argmin(((sub[:, None] - C[None]) ** 2).sum(-1), 1)
            out[:, 4 * k:4 * k + 4] = C[lab]
        return out
    raise ValueError(code)


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 0, v / np.maximum(n, 1e-12), np.nan).astype(np.float32)


# ------------------------------------------------------------------------------------------------ selectivity
def threshold(sc, keep):
    """The smallest value v with P(chance >= v) <= keep (ties: the realised share is kept, at most ``keep``)."""
    v = np.sort(sc)[::-1]
    n = int(math.floor(keep * len(v)))
    cand = v[n] if n < len(v) else v[-1]
    t = np.nextafter(cand, np.inf)                      # strictly above the (n+1)-th largest value
    return float(t), float(np.mean(sc >= t))


def cmd_select(a):
    import pandas as pd
    z = np.load(f'{D.DESC}/d2/sp50r_h12k.npz')
    mi = list(z['modes']).index('R12')
    T, C = z['T'], z['C']
    mt, mc = T[:, 4] > 0, C[:, 4] > 0
    rows, thr = [], {}
    for code, nb in CODES.items():
        st = (unit(transform(z['tq'][:, mi][mt], code)) * unit(transform(z['tm'][mt], code))).sum(1)
        sc = (unit(transform(z['cq'][:, mi][mc], code)) * unit(transform(z['cm'][mc], code))).sum(1)
        r = dict(code=code, bytes=nb, n_true=len(st), n_chance=len(sc))
        for k in (8, 64):
            t, ck = threshold(sc, 1.0 / k)
            r[f'thr{k}'], r[f'chance_kept{k}'], r[f'true_kept{k}'] = t, ck, float(np.mean(st >= t))
        tt = np.quantile(st, 0.2)
        frac = float(np.mean(sc >= tt))
        r['bits_at_80'] = float(-np.log2(max(frac, 0.5 / len(sc))))
        rows.append(r)
        thr[code] = {k: r[k] for k in ('thr8', 'thr64', 'chance_kept8', 'chance_kept64', 'true_kept8', 'true_kept64')}
        print(f"{code:7s} {nb:4d} B: kept at 1/8 {r['true_kept8']:.3f} (chance {r['chance_kept8']:.4f}), at 1/64 "
              f"{r['true_kept64']:.3f} (chance {r['chance_kept64']:.4f}), bits at 80% {r['bits_at_80']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(f'{D.RES}/ds-size-select.csv', index=False)
    json.dump(thr, open(f'{SIZE}/thr.json', 'w'), indent=1)


# ------------------------------------------------------------------------------------------------ raw stores
def area_box():
    from sc_global import nested
    from sc_r1_check import control_pieces
    from ellipse_recog.aerial.pieces import PieceGrid
    meta = json.load(open(f'{D.OUT}/pieces_runs/ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512/meta.json'))
    g = PieceGrid(meta['lo'], meta['hi'], meta['size'])
    ps = sorted(set(nested(25)) | set(control_pieces(25)))
    b = np.array([np.r_[g.box(p)[0], g.box(p)[1]] for p in ps])
    return b[:, :2].min(0) - 600.0, b[:, 2:].max(0) + 600.0, ps


_W = {}


def _init_raw():
    import torch
    torch.set_num_threads(2)
    from ds_mapdesc import SETS
    _W['dsc'] = D.Describer('sp')
    _W['ras'] = D.Rasterizer(0.5)
    _W['x'] = np.load(SETS['h12k'])['x']
    _W['out'] = np.load(f'{SIZE}/raw_h12k.npy', mmap_mode='r+')


def _raw_block(job):
    from ds_mapdesc import BLOCK, GLO, MARGIN_PX
    i, j, rows, pos = job
    dsc, ras = _W['dsc'], _W['ras']
    e0 = GLO[0] + i * BLOCK - MARGIN_PX * 0.5
    n1 = GLO[1] + (j + 1) * BLOCK + MARGIN_PX * 0.5
    W = int(round(BLOCK / 0.5)) + 2 * MARGIN_PX
    img, _ = ras.raster(e0, n1, W, W)
    f = dsc.dense(img[None])
    xb = np.asarray(_W['x'][rows], np.float64)
    uv = np.c_[(xb[:, 0] - e0) / 0.5 - 0.5, (n1 - xb[:, 1]) / 0.5 - 0.5]
    _W['out'][pos] = dsc.sample(f, [uv], (W, W))[0].cpu().numpy().astype(np.float16)
    return i, j


def cmd_rawmap(a):
    from concurrent.futures import ProcessPoolExecutor
    from ds_mapdesc import BLOCK, GLO, NB, SETS
    lo, hi, ps = area_box()
    x = np.load(SETS['h12k'])['x']
    rows = np.flatnonzero(np.all((x >= lo) & (x < hi), 1))
    print(f'area {lo} - {hi} ({len(ps)} pieces): {len(rows)} dense corners', flush=True)
    np.save(f'{SIZE}/raw_h12k_rows.npy', rows)
    np.lib.format.open_memmap(f'{SIZE}/raw_h12k.npy', mode='w+', dtype=np.float16, shape=(len(rows), 256)).flush()
    ij = np.floor((x[rows] - GLO) / BLOCK).astype(np.int64)
    key = ij[:, 0] * NB + ij[:, 1]
    order = np.argsort(key, kind='stable')
    ks = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]
    jobs = []
    for s0, s1 in zip(starts[:-1], starts[1:]):
        pos = order[s0:s1]
        jobs.append((int(ij[pos[0], 0]), int(ij[pos[0], 1]), rows[pos], pos))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init_raw) as ex:
        for n, _ in enumerate(ex.map(_raw_block, jobs, chunksize=1)):
            if n % 200 == 0:
                print(f'block {n + 1}/{len(jobs)} {time.time() - t0:.0f} s', flush=True)
    print(f'raw map descriptors: {time.time() - t0:.0f} s', flush=True)


def cmd_boxindex(a):
    """Index from the box rows of the dense pieces (h12kbox order) to the count-set rows (exact coordinates)."""
    from ds_mapdesc import SETS
    from ellipse_recog.aerial import pieces as PC
    xb = PC.box_landmarks('big_d_harris05_d12k_ow4_z19', 24800.0)
    xc = np.load(SETS['h12k'])['x']
    ob = np.lexsort((xb[:, 1], xb[:, 0]))
    oc = np.lexsort((xc[:, 1], xc[:, 0]))
    vb = np.ascontiguousarray(xb[ob]).view([('x', np.float64), ('y', np.float64)]).ravel()
    vc = np.ascontiguousarray(xc[oc]).view([('x', np.float64), ('y', np.float64)]).ravel()
    pos = np.clip(np.searchsorted(vc, vb), 0, len(xc) - 1)
    ok = (xc[oc][pos] == xb[ob]).all(1)
    idx = np.full(len(xb), -1, np.int64)
    idx[ob[ok]] = oc[pos[ok]]
    np.save(f'{SIZE}/box_to_count.npy', idx)
    print(f'box rows matched to count-set rows: {int(ok.sum())} of {len(xb)}')


def cmd_rawquery(a):
    dsc = D.Describer('sp')
    frames = D.tune_frames()
    out = {}
    for fr in frames:
        img, valid, nad = D.load_drone(int(fr))
        S = D.canvas_size(valid, nad, 0.5)
        q, _ = D.drone_points('h12k', int(fr))
        angs = [2 * math.pi * b / 12 for b in range(12)]
        res = []
        for b0 in range(0, 12, 6):
            ab = angs[b0:b0 + 6]
            f = dsc.dense(np.stack([D.rotated_canvas(img, valid, nad, th, 0.5, S)[0] for th in ab]))
            res += [d.cpu().numpy().astype(np.float16) for d in dsc.sample(f, [D.canvas_pixels(q, th, 0.5, S)
                                                                                for th in ab], (S, S))]
        out[f'f{int(fr)}'] = np.stack(res)
    np.savez(f'{SIZE}/raw_query_R12_h12k.npz', **out)
    print(f'raw query descriptors of {len(frames)} queries')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pca', 'select', 'rawmap', 'boxindex', 'rawquery'])
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    os.makedirs(SIZE, exist_ok=True)
    if a.cmd == 'pca':
        fit_model()
    else:
        globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
