"""Round 9, part 2, item 5: cost of the s1 check on the graphics processor (estimate for a later engine option; not
used by any result). Two map grids of a site, cell 0.1 m, "near" = the cell centre lies within tau (0.3 m) of an
occupied 0.1 m voxel of the TLS cloud (0.05 m voxels):

  sparse  sorted int64 keys of the near cells; lookup by binary search (torch.searchsorted)
  dense   one bit per cell of the bounding box of the site (int64 words)

Query: the K = 5 hypotheses of stored queries (tls_dense.py hyps/qpts), all query points above the ground within
60 m (as s1), and the 27 pose offsets of the tolerance variant (2,000 points). Compared with the processor s1
(nearest neighbour tree) on the same hypotheses.

  bench --site christ-church [--queries 200]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_dense as D  # noqa: E402

B = D.B
CELL, TAU = 0.1, 0.3


def _keys(ijk, dims):
    return (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]


def build(site: str, dev):
    import torch
    t0 = time.perf_counter()
    x = torch.as_tensor(np.load(B.OUT / 'tls' / f'{site}_005.npz')['xyz'], dtype=torch.float32, device=dev)
    lo = x.min(0).values - 1.0
    dims = ((x.max(0).values + 1.0 - lo) / CELL).ceil().long()
    occ = torch.unique(_keys(((x - lo) / CELL).floor().long(), dims))
    del x
    ijk = torch.stack([occ // (dims[1] * dims[2]), (occ // dims[2]) % dims[1], occ % dims[2]], 1)
    r = int(np.ceil(TAU / CELL))
    g = torch.arange(-r, r + 1, device=dev)
    off = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    off = off[(off.float() * CELL).norm(dim=1) <= TAU]
    keys = []
    for s in range(0, len(ijk), 2_000_000):                       # dilation in chunks
        k = (ijk[s:s + 2_000_000, None, :] + off[None]).reshape(-1, 3)
        ok = ((k >= 0) & (k < dims)).all(1)
        keys.append(torch.unique(_keys(k[ok], dims)))
    near = torch.unique(torch.cat(keys))
    torch.cuda.synchronize()
    t_sparse = time.perf_counter() - t0
    # dense grid of the same cells: one bit per cell (the keys are unique, so the sum of the bits is their union)
    t1 = time.perf_counter()
    dense = torch.zeros((int(dims.prod()) + 63) // 64, dtype=torch.int64, device=dev)
    dense.index_add_(0, near >> 6, torch.ones_like(near) << (near & 63))
    torch.cuda.synchronize()
    t_dense = time.perf_counter() - t1 + t_sparse
    return dict(lo=lo, dims=dims, near=near, dense=dense, n_occ=len(occ), t_sparse=t_sparse, t_dense=t_dense,
                mb_sparse=near.numel() * 8 / 2 ** 20, mb_dense=dense.numel() * 8 / 2 ** 20)


def lookup(m, q, dense: bool):
    import torch
    ijk = ((q - m['lo']) / CELL).floor().long()
    ok = ((ijk >= 0) & (ijk < m['dims'])).all(1)
    k = _keys(ijk.clamp(min=0), m['dims'])
    if dense:
        w = m['dense'][(k >> 6).clamp(max=m['dense'].numel() - 1)]
        hit = ((w >> (k & 63)) & 1).bool()
    else:
        pos = torch.searchsorted(m['near'], k).clamp(max=len(m['near']) - 1)
        hit = m['near'][pos] == k
    return hit & ok


def cmd_bench(a):
    import torch
    dev = torch.device('cuda')
    m = build(a.site, dev)
    print(f"{a.site}: occupied 0.1 m voxels {m['n_occ']}, near cells {len(m['near'])}; sparse {m['mb_sparse']:.0f} MB, "
          f"build {m['t_sparse']:.1f} s; dense {m['mb_dense']:.0f} MB, build {m['t_dense']:.1f} s", flush=True)
    H = pd.read_pickle(D.DENSE / 'tune_objects+topview@r03_g50_sub_B_hyps.pkl')
    H = H[(H['map_site'] == a.site) & H['t'].map(lambda v: isinstance(v, np.ndarray))].head(a.queries)
    S = pd.read_pickle(D.DENSE / 'tune_objects+topview@r03_g50_sub_B_dense.pkl')
    cpu = {(u, int(k)): float(s[1, 2, 1]) for u, k, s in zip(S['uid'], S['k'], S['s1'])}
    offs = torch.as_tensor(D.OFFS, dtype=torch.float32, device=dev)
    rows = []
    for r in H.to_dict('records'):
        z = np.load(D.QPTS / f"{r['uid']}.npz")
        p = z['sub'].astype(np.float64)
        Rlev = np.asarray(r['Rlev'])
        ev = D.evidence(p, Rlev)
        rr = np.linalg.norm(p, axis=1)
        ab = ((p @ Rlev.T)[:, 2] > ev['zg'] + 0.5) & (rr <= 60.0)
        P = torch.as_tensor(p[ab], dtype=torch.float32, device=dev)
        sel = torch.as_tensor(np.random.default_rng(0).choice(len(p[ab]), min(2000, int(ab.sum())), replace=False),
                              device=dev)
        Rm = torch.as_tensor(np.stack([R @ Rlev for R in r['R'][:5]]), dtype=torch.float32, device=dev)
        tt = torch.as_tensor(r['t'][:5], dtype=torch.float32, device=dev)
        for dense in (False, True):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            q = torch.einsum('kij,nj->kni', Rm, P) + tt[:, None, :]          # K x N x 3
            s1 = lookup(m, q.reshape(-1, 3), dense).reshape(len(tt), -1).float().mean(1)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            qs = q[:, sel] - tt[:, None, :]                                    # K x 2000 x 3, about the position
            c, s_ = torch.cos(torch.deg2rad(offs[:, 2])), torch.sin(torch.deg2rad(offs[:, 2]))
            Rz = torch.zeros((len(offs), 3, 3), device=dev)
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s_, s_, c, 1
            qo = torch.einsum('oij,knj->okni', Rz, qs)
            qo = qo + tt[None, :, None, :] + torch.cat([offs[:, :2], torch.zeros_like(offs[:, :1])], 1)[:, None, None]
            stol = lookup(m, qo.reshape(-1, 3), dense).reshape(len(offs), len(tt), -1).float().mean(2).max(0).values
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            for i in range(len(tt)):
                rows.append(dict(uid=r['uid'], k=i, dense=dense, s1=float(s1[i]), s1tol=float(stol[i]),
                                 cpu=cpu.get((r['uid'], i), np.nan), t_s1=t1 - t0, t_tol=t2 - t1, n=len(P)))
    d = pd.DataFrame(rows)
    for dense, g in d.groupby('dense'):
        g1 = g.drop_duplicates('uid')
        print(f"{'dense' if dense else 'sparse'}: per query (K = 5) s1 {1000 * g1['t_s1'].median():.2f} ms, 27 offsets "
              f"{1000 * g1['t_tol'].median():.2f} ms; query points {g1['n'].median():.0f}; s1 against the processor "
              f"tree: mean |diff| {np.nanmean(np.abs(g['s1'] - g['cpu'])):.3f}, correlation "
              f"{np.corrcoef(g['s1'], g['cpu'])[0, 1]:.3f}", flush=True)
    print(f'peak graphics memory {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['bench'])
    ap.add_argument('--site', default=B.CC)
    ap.add_argument('--queries', type=int, default=200)
    a = ap.parse_args()
    cmd_bench(a)


if __name__ == '__main__':
    main()
