"""Learned-retrieval baseline, B1: the reference database (one global descriptor per satellite tile), piece by piece.

    G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $G shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/lr_build.py \
        --pieces 44 [--all-pool] [--workers 5]

Per piece (5 km): the tile centres of ``lr_common.piece_tiles`` (100 x 100 per full piece), rasterised in blocks of
20 x 20 tiles by worker processes (``Rasterizer``: zoom-19 tiles, bilinear, map frame), described on the GPU by
MegaLoc and DINOv2 with GeM and mean pooling (``lr_common.Models``, float16). With ``--all-pool`` also the DINOv2
class token (the small test of piece 44). Output in data/work/demos/aerial/baselines/lr/db/:
<p>.npz (centres, valid share, times) and <model>/<p>.npy (float16, one row per tile). Resumable (a finished piece
is skipped). No truth is read.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402

DB = f'{L.LR}/db'
BLOCK = 20

_ras = None


def _init(area='amtown', half=None):
    global _ras
    import cv2
    cv2.setNumThreads(1)
    L.set_area(area, half)                              # spawned workers: the map of the main process
    _ras = L.Rasterizer()


def _block(args):
    cen, na, nb = args
    t0 = time.time()
    tiles, vs = L.block_tiles(_ras, cen, na, nb)
    return tiles, vs, time.time() - t0


def blocks_of(p: int):
    cen, (na, nb) = L.piece_tiles(p)
    idx = np.arange(na * nb).reshape(na, nb)
    out = []
    for a0 in range(0, na, BLOCK):
        for b0 in range(0, nb, BLOCK):
            sub = idx[a0:a0 + BLOCK, b0:b0 + BLOCK]
            out.append((sub.ravel(), sub.shape))
    return cen, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pieces', default='44', help="comma list, a range a-b, or 'all'")
    ap.add_argument('--area', default='amtown', help='map definition (aerial/mapdef.py)')
    ap.add_argument('--models', default='megaloc,dino', help='megaloc and/or dino (the frozen baseline needs megaloc)')
    ap.add_argument('--area-half', type=float, default=None, help='half width of a square map box (m)')
    ap.add_argument('--all-pool', action='store_true')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--batch', type=int, default=100)
    ap.add_argument('--gpu-gb', type=float, default=4.0)
    a = ap.parse_args()
    global DB
    L.set_area(a.area, a.area_half)
    DB = f'{L.LR}/db'
    os.makedirs(f'{DB}', exist_ok=True)
    if a.pieces == 'all':
        pieces = list(range(L.n_pieces()))
    elif '-' in a.pieces:
        x, y = a.pieces.split('-')
        pieces = list(range(int(x), int(y) + 1))
    else:
        pieces = [int(p) for p in a.pieces.split(',')]
    pieces = [p for p in pieces if not os.path.exists(f'{DB}/{p:03d}.npz')]
    if not pieces:
        print('all pieces done')
        return
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory
                                                                     / 2 ** 30)))
    torch.backends.cuda.matmul.allow_tf32 = True
    t_load = time.time()
    M = L.Models(tuple(a.models.split(',')))
    t_load = time.time() - t_load
    names = ['megaloc'] if 'megaloc' in a.models else []
    names += ['dino_gem', 'dino_mean'] + (['dino_cls'] if a.all_pool else []) if 'dino' in a.models else []
    for n in names:
        os.makedirs(f'{DB}/{n}', exist_ok=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.area, a.area_half)) as pool:
        for p in pieces:
            t0 = time.time()
            cen, blocks = blocks_of(p)
            n = len(cen)
            desc = {k: None for k in names}
            valid = np.zeros(n, np.float32)
            t_ras = 0.0
            t_gpu = 0.0
            jobs = [(cen[ix], sh[0], sh[1]) for ix, sh in blocks]
            for (ix, _), (tiles, vs, dt) in zip(blocks, pool.imap(_block, jobs)):
                t_ras += dt
                valid[ix] = vs
                for s in range(0, len(ix), a.batch):
                    torch.cuda.synchronize()
                    g0 = time.time()
                    out = M(tiles[s:s + a.batch], cls=a.all_pool)
                    torch.cuda.synchronize()
                    t_gpu += time.time() - g0
                    for k in names:
                        v = out[k].cpu().numpy()
                        if desc[k] is None:
                            desc[k] = np.zeros((n, v.shape[1]), np.float16)
                        desc[k][ix[s:s + a.batch]] = v
            for k in names:
                np.save(f'{DB}/{k}/{p:03d}.tmp.npy', desc[k])
                os.replace(f'{DB}/{k}/{p:03d}.tmp.npy', f'{DB}/{k}/{p:03d}.npy')
            wall = time.time() - t0
            np.savez(f'{DB}/{p:03d}.tmp.npz', centres=cen.astype(np.float32), valid=valid, t_raster_cpu=t_ras,
                     t_gpu=t_gpu, t_wall=wall, workers=a.workers, batch=a.batch, models=np.array(names),
                     loadavg=np.array(os.getloadavg()))
            os.replace(f'{DB}/{p:03d}.tmp.npz', f'{DB}/{p:03d}.npz')
            print(f'piece {p}: {n} tiles, valid {valid.mean():.3f}, wall {wall:.1f} s, raster (CPU sum) {t_ras:.1f} s, '
                  f'GPU {t_gpu:.1f} s ({n / max(t_gpu, 1e-9):.0f} tiles/s), model load {t_load:.1f} s', flush=True)
    json.dump(dict(models=names, tile_m=L.TILE_M, stride_m=L.STRIDE_M, tile_px=L.TILE_PX, gsd=L.GSD),
              open(f'{DB}/meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
