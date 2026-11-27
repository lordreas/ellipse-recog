"""Learned-retrieval baseline, B2 + B3: query descriptors at several headings, retrieval piece by piece, merged lists
of the nested maps, recall@K.

    G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    $G shared $M scripts/aerial/lr_query.py describe --tag test --nrot 72 --fills black,mean --all-pool
    $G shared $M scripts/aerial/lr_query.py retrieve --tag test --pieces 44 --sub 12,24,36,72
    $M scripts/aerial/lr_query.py recall --tag test --sizes 1

describe: per tune query and heading k * 360 / nrot, the north-up crop of ``lr_common.query_crop`` and its descriptors
(``lr_common.Models``); q/<tag>/<model>_<fill>.npy (queries, nrot, D) float16. No truth is read.

retrieve: per piece, the cosine similarity of every tile to every rotated query, the best heading per tile (max over
the rotations of a subset ``--sub``: every (nrot / sub)-th heading), and the 300 best tiles of the piece per query
(lists/<tag>/<model>_<fill>_r<sub>/<p>.npz). The CONTROL list of a piece (evaluation construct, as the not-in-map
control of our method) is the same without the tiles whose centre lies within 300 m of the true nadir point: the
truth is read only to remove these tiles, never to rank. Per-piece top lists merge exactly into the top list of any
union of pieces.

recall: merged list of every nested map (``lr_common.nested``) and recall@K (ORACLE: a tile is true if its centre
lies within 50 m of the true nadir point); results/lr-recall-<tag>.csv (per variant, map size, query) and a printed
table.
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
import lr_common as L  # noqa: E402

KEEP = 300
CTRL_M = 300.0
KS = (1, 5, 20, 100, 300)


def qdir(tag):
    return f'{L.LR}/q/{tag}'


def describe(a):
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory
                                                                     / 2 ** 30)))
    frames = L.part_frames(a.part)
    if a.check_frames:                                  # the frame list must equal that of a stored table
        import pandas as pd
        ref = pd.read_csv(a.check_frames).frame.to_numpy()
        assert np.array_equal(np.sort(ref), np.sort(frames)), (len(ref), len(frames))
        print(f'frame list equals {a.check_frames}: {len(frames)} of {len(ref)}', flush=True)
    M = L.Models(('megaloc', 'dino'))
    fills = a.fills.split(',')
    nrot = a.nrot
    th = np.arange(nrot) * 2 * math.pi / nrot
    out = {}
    t_crop = t_gpu = 0.0
    for qi, f in enumerate(frames):
        img, valid, nad = L.load_drone(int(f))
        for fill in fills:
            t0 = time.time()
            crops = np.stack([L.query_crop(img, valid, nad, t, fill)[0] for t in th])
            t_crop += time.time() - t0
            torch.cuda.synchronize()
            t0 = time.time()
            d = M(crops, cls=a.all_pool)
            torch.cuda.synchronize()
            t_gpu += time.time() - t0
            for k, v in d.items():
                key = f'{k}_{fill}'
                if key not in out:
                    out[key] = np.zeros((len(frames), nrot, v.shape[1]), np.float16)
                out[key][qi] = v.cpu().numpy()
        if qi % 50 == 0:
            print(f'query {qi}: crop {t_crop:.1f} s, GPU {t_gpu:.1f} s', flush=True)
    os.makedirs(qdir(a.tag), exist_ok=True)
    for k, v in out.items():
        np.save(f'{qdir(a.tag)}/{k}.npy', v)
    json.dump(dict(part=a.part, frames=[int(f) for f in frames], nrot=nrot, fills=fills, t_crop_s=t_crop, t_gpu_s=t_gpu,
                   per_query_ms=dict(crop=1e3 * t_crop / len(frames) / len(fills),
                                     gpu=1e3 * t_gpu / len(frames) / len(fills))),
              open(f'{qdir(a.tag)}/meta.json', 'w'), indent=1)
    print('done', list(out))


def retrieve(a):
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory
                                                                     / 2 ** 30)))
    meta = json.load(open(f'{qdir(a.tag)}/meta.json'))
    frames = np.array(meta['frames'])
    T, _ = L.truth(frames)                                  # CONTROL construction only
    nrot = meta['nrot']
    subs = [int(s) for s in a.sub.split(',')]
    keys = [k[:-4] for k in sorted(os.listdir(qdir(a.tag))) if k.endswith('.npy')]
    if a.models:
        keys = [k for k in keys if any(k.startswith(m + '_') for m in a.models.split(','))]
    if a.pieces == 'all':
        pieces = list(range(L.n_pieces()))
    elif a.pieces == 'built':                              # the pieces whose database is finished
        pieces = [p for p in range(100) if os.path.exists(f'{L.LR}/db/{p:03d}.npz')]
    else:
        pieces = [int(p) for p in a.pieces.split(',')]
    Tt = torch.tensor(T, device='cuda', dtype=torch.float32)
    for key in keys:
        model = key.rsplit('_', 1)[0]
        Qd = torch.from_numpy(np.load(f'{qdir(a.tag)}/{key}.npy')).cuda()        # (nq, nrot, D)
        nq, _, D = Qd.shape
        for sub in subs:
            od = f'{L.LR}/lists/{a.tag}/{key}_r{sub}'
            os.makedirs(od, exist_ok=True)
            step = nrot // sub
            Qs = Qd[:, ::step].reshape(nq * sub, D)
            for p in pieces:
                dst = f'{od}/{p:03d}.npz'
                if os.path.exists(dst):
                    continue
                db = torch.from_numpy(np.load(f'{L.LR}/db/{model}/{p:03d}.npy')).cuda()
                cen = torch.from_numpy(np.load(f'{L.LR}/db/{p:03d}.npz')['centres']).cuda()
                torch.cuda.synchronize()
                t0 = time.time()
                S = (Qs @ db.T).view(nq, sub, -1).float()           # (nq, sub, n)
                best, rot = S.max(1)
                k = min(KEEP, best.shape[1])
                sc, ix = best.topk(k, dim=1)
                torch.cuda.synchronize()
                ms = (time.time() - t0) * 1e3
                near = torch.cdist(Tt, cen) <= CTRL_M                # (nq, n): tiles removed in the control
                bc = best.masked_fill(near, -2.0)
                scc, ixc = bc.topk(k, dim=1)
                np.savez(dst, idx=ix.int().cpu().numpy(), score=sc.cpu().numpy(),
                         rot=torch.gather(rot, 1, ix).to(torch.int16).cpu().numpy() * step,
                         cidx=ixc.int().cpu().numpy(), cscore=scc.cpu().numpy(),
                         crot=torch.gather(rot, 1, ixc).to(torch.int16).cpu().numpy() * step, ms=ms, nrot=nrot)
                del db, S, best, rot
            print(f'{key} r{sub}: {len(pieces)} pieces', flush=True)


def merged(tag, var, pieces, k=KEEP, control=False):
    """Top-k list of the union of ``pieces``: (piece, tile index, score, rotation index of nrot) arrays (nq, k)."""
    P, I, S, R = [], [], [], []
    for p in pieces:
        z = np.load(f'{L.LR}/lists/{tag}/{var}/{p:03d}.npz')
        pre = 'c' if control else ''
        I.append(z[pre + 'idx'])
        S.append(z[pre + 'score'])
        R.append(z[pre + 'rot'])
        P.append(np.full_like(z['idx'], p))
    P, I, S, R = (np.concatenate(x, 1) for x in (P, I, S, R))
    o = np.argsort(-S, axis=1, kind='stable')[:, :k]
    g = lambda x: np.take_along_axis(x, o, 1)  # noqa: E731
    return g(P), g(I), g(S), g(R)


_cen = {}


def centres(P, I):
    out = np.zeros(P.shape + (2,))
    for p in np.unique(P):
        if p not in _cen:
            _cen[p] = np.load(f'{L.LR}/db/{p:03d}.npz')['centres'].astype(np.float64)
        m = P == p
        out[m] = _cen[p][I[m]]
    return out


def recall(a):
    import pandas as pd
    meta = json.load(open(f'{qdir(a.tag)}/meta.json'))
    frames = np.array(meta['frames'])
    nrot = meta['nrot']
    T, H = L.truth(frames)                                   # ORACLE (evaluation)
    sizes = [int(s) for s in a.sizes.split(',')]
    rows = []
    vars_ = sorted(os.listdir(f'{L.LR}/lists/{a.tag}'))
    for var in vars_:
        for P in sizes:
            Pi, Ii, Si, Ri = merged(a.tag, var, L.nested(P))
            C = centres(Pi, Ii)
            d = np.hypot(*(C - T[:, None, :]).transpose(2, 0, 1))
            true = d <= L.TRUE_TILE_M
            first = np.where(true.any(1), true.argmax(1), -1)
            for q in range(len(frames)):
                f = first[q]
                rerr = float(L.ang_diff(Ri[q, f] * 2 * math.pi / nrot, H[q])) if f >= 0 else np.nan
                rows.append(dict(variant=var, pieces=P, km2=L.KM2[P], frame=int(frames[q]), first_true=int(f),
                                 d_first=float(d[q, 0]), rot_err_first_true=rerr,
                                 **{f'r@{k}': bool(f >= 0 and f < k) for k in KS}))
    df = pd.DataFrame(rows)
    df.to_csv(f'{L.RES}/lr-recall-{a.tag}.csv', index=False)
    g = df.groupby(['variant', 'km2'])[[f'r@{k}' for k in KS]].sum().astype(int)
    print(g.to_string())
    print('\nheading error of the best rotation at the first true tile (deg; median, 90th pct, share <= 15 deg):')
    for (v, km2), x in df.groupby(['variant', 'km2']):
        r = x.rot_err_first_true.dropna()
        if len(r):
            print(f'  {v} {km2}: {r.median():.1f} / {r.quantile(0.9):.1f} / {(r <= 15).mean():.2f} (n {len(r)})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['describe', 'retrieve', 'recall'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--nrot', type=int, default=24)
    ap.add_argument('--fills', default='black')
    ap.add_argument('--all-pool', action='store_true')
    ap.add_argument('--pieces', default='44')
    ap.add_argument('--sub', default='24')
    ap.add_argument('--models', default='')
    ap.add_argument('--sizes', default='1,4,9,16,25,49,100')
    ap.add_argument('--gpu-gb', type=float, default=4.0)
    ap.add_argument('--part', default='tune', choices=['tune', 'report'])
    ap.add_argument('--check-frames', default='', help='describe: a CSV whose frame column must equal the frame list')
    a = ap.parse_args()
    {'describe': describe, 'retrieve': retrieve, 'recall': recall}[a.stage](a)


if __name__ == '__main__':
    main()
