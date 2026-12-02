"""Inputs of the baselines (docs/spires_baselines.md, section 2), computed once and cached.

  vmap    [--sites ...]              virtual scans and virtual 1 s submaps of the 5 m grid of every site (graphics
                                     processor; the same function, cloud, range and viewpoints as round 2 of the
                                     TLS bench), stored as point arrays relative to the viewpoint
  queries --split tune|val [--workers 5]   query clouds: one scan (de-skewed) and the 1 s submap (GICP chain of the
                                     bench), in the scan frame, with the levelling rotation of the IMU gravity

No ground truth is read here.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

import common as C
from common import B


def cmd_vmap(a):
    import torch
    from ellipse_recog.spires_tls import virtual_scan_torch, virtual_submap
    (C.CACHE / 'vmap').mkdir(parents=True, exist_ok=True)
    for site in a.sites:
        todo = [k for k in ('scan', 'sub') if not (C.CACHE / 'vmap' / f'{site}_{k}_offsets.npy').exists()]
        if not todo:
            continue
        P = torch.as_tensor(B.tls_cloud(site, B.TLS_VOXEL).astype(np.float32), device='cuda')
        e = C.eyes(site)
        for kind in todo:
            t0 = time.time()
            clouds = [(virtual_scan_torch(P, x, max_range=C.VS_RANGE) if kind == 'scan'
                       else virtual_submap(P, x, max_range=C.VS_RANGE)).astype(np.float32) for x in e]
            off = np.r_[0, np.cumsum([len(c) for c in clouds])]
            f = C.CACHE / 'vmap' / f'{site}_{kind}'
            np.save(f'{f}_points.npy', np.concatenate(clouds))
            np.save(f'{f}_offsets.npy', off)
            print(f'{site} {kind}: {len(e)} views, median {np.median(np.diff(off)):.0f} points '
                  f'({time.time() - t0:.0f} s)', flush=True)
        del P
        torch.cuda.empty_cache()


def _query_job(row):
    out = {}
    for cloud in ('scan', 'sub'):
        f = C.CACHE / 'query' / cloud / f"{row['uid']}.npz"
        if f.exists():
            continue
        p, R = B.load_cloud(row, cloud)
        if cloud == 'sub':
            from ellipse_recog.spires_tls import voxel_thin
            p = voxel_thin(p, C.SUB_VOXEL)
        tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp.npz')
        np.savez(tmp, points=p.astype(np.float32), R=R)
        tmp.replace(f)
        out[cloud] = len(p)
    return out


def cmd_queries(a):
    for cloud in ('scan', 'sub'):
        (C.CACHE / 'query' / cloud).mkdir(parents=True, exist_ok=True)
    rows = C.queries(a.split).to_dict('records')
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_query_job, rows, chunksize=4)):
            if (i + 1) % 200 == 0:
                print(f'{a.split}: {i + 1} / {len(rows)} queries ({time.time() - t0:.0f} s)', flush=True)
    print(f'{a.split}: {len(rows)} queries cached ({time.time() - t0:.0f} s)', flush=True)


def _view_job(job):
    row, cloud = job
    f = C.CACHE / 'view' / cloud / f"{row['uid']}.npz"
    if f.exists():
        return 0
    p, _ = B.load_cloud(row, cloud)
    if cloud == 'sub':
        from ellipse_recog.spires_tls import voxel_thin
        p = voxel_thin(p, C.SUB_VOXEL)
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, points=p.astype(np.float32))
    tmp.replace(f)
    return 1


def cmd_views(a):
    """Round 2: the clouds of the earlier views that the accumulated queries use (accum.py), cached like queries."""
    import accum
    (C.CACHE / 'view' / a.cloud).mkdir(parents=True, exist_ok=True)
    need = {}
    for v in a.variants.split(','):
        for uid, h in accum.horizons(a.split, v).items():
            for vu, vs in h[1]:
                need[vu] = vs
    V = B.views_items(a.split).drop_duplicates('uid').set_index('uid')
    rows = [dict(uid=u, sequence=V.loc[u, 'sequence'], scan=int(V.loc[u, 'scan'])) for u in need]
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        n = sum(pool.imap_unordered(_view_job, [(r, a.cloud) for r in rows], chunksize=4))
    print(f'{a.split} {a.cloud}: {len(rows)} views needed, {n} new ({time.time() - t0:.0f} s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['vmap', 'queries', 'views'])
    ap.add_argument('--variants', default='acc60,dense10,dense20')
    ap.add_argument('--cloud', default='sub')
    ap.add_argument('--sites', nargs='+', default=list(C.SITES))
    ap.add_argument('--split', default='tune')
    ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args()
    {'vmap': cmd_vmap, 'queries': cmd_queries, 'views': cmd_views}[a.cmd](a)


if __name__ == '__main__':
    main()
