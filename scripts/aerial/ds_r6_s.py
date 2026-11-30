"""Round 6, part S (agent "desc", docs/sat_desc.md section 14): the vote from single corners (brute force on the GPU).

Every query corner (30,000 per km2) against every map corner of the 625 km2 box (30,000 per km2) whose 8-byte code is
within Hamming 19 (1/1024 of the AMtown01 chance pairs); the o4 directions give 4 headings per pair, each compared
with the query code of its bank; each match votes for the pose bin (5 m, 10 deg) of t = m - R(psi) q, on two grids
(the second shifted by half a bin in x, y and heading). The box is cut into tiles of 2.5 km (map corners of the tile
plus 200 m, votes kept in the tile core), the best 40 bins of every tile and grid with 2 votes or more are kept, the
pose of a bin = the mean of its votes. List: the best 1,000 bins of the box by votes; control: the same without the map
corners of the flight pieces (``ds_devio.flight_pieces`` on the grid of the round-3 run). Then the code count and
the per-query rule of round 3 unchanged (``ds_r3.py rescore / decide / table``, run name ``r6s-<seq>``).

    gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r6_s.py --seq AMvalley01
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_r3 as R3  # noqa: E402

HAM, CELL, HEAD = 19, 5.0, math.radians(10.0)
TILE, OVER, KEEP, NLIST = 2500.0, 200.0, 40, 1000
M1, M2, M4, H01 = 0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F, 0x0101010101010101


def popcount(x):
    x = x - ((x >> 1) & M1)
    x = (x & M2) + ((x >> 2) & M2)
    x = (x + (x >> 4)) & M4
    return (x * H01) >> 56


def tile_bins(q, qd, qc, mxy, mdir, mc, core):
    """Bins (votes, x, y, head) of one tile: matches of all query corners against the given map corners."""
    nq, nm = len(q), len(mxy)
    out = []
    step = max(1, (1 << 24) // max(nq, 1))
    T, P = [], []
    for s in range(0, nm, step):
        J = slice(s, min(nm, s + step))
        psi0 = mdir[None, J] - qd[:, None]
        for k in range(4):
            psi = torch.remainder(psi0 + k * math.pi / 2, 2 * math.pi)
            b = torch.remainder(torch.round(psi / (math.pi / 6)).long(), 12)
            h = popcount(qc[b, torch.arange(nq, device=q.device)[:, None]] ^ mc[None, J])
            i, j = torch.nonzero(h <= HAM, as_tuple=True)
            if not len(i):
                continue
            ps = psi[i, j]
            c, sn = torch.cos(ps), torch.sin(ps)
            qi = q[i]
            t = mxy[J][j] - torch.stack([c * qi[:, 0] - sn * qi[:, 1], sn * qi[:, 0] + c * qi[:, 1]], 1)
            T.append(t)
            P.append(ps)
    if not T:
        return out
    t, ps = torch.cat(T), torch.cat(P)
    inc = (t[:, 0] >= core[0]) & (t[:, 0] < core[0] + TILE) & (t[:, 1] >= core[1]) & (t[:, 1] < core[1] + TILE)
    t, ps = t[inc], ps[inc]
    for off in (0.0, 0.5):
        ix = torch.floor(t[:, 0] / CELL + off).long()
        iy = torch.floor(t[:, 1] / CELL + off).long()
        ih = torch.remainder(torch.floor(ps / HEAD + off).long(), 36)
        key = (ix * 20000 + iy) * 64 + ih
        u, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        top = torch.argsort(cnt, descending=True)[:KEEP]
        top = top[cnt[top] >= 2]
        if not len(top):
            continue
        sel = torch.isin(inv, top)
        invs = inv[sel]
        sx = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, t[sel, 0])
        sy = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, t[sel, 1])
        sc = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, torch.cos(ps[sel]))
        ss = torch.zeros(len(u), device=t.device, dtype=t.dtype).index_add_(0, invs, torch.sin(ps[sel]))
        n = cnt[top].to(t.dtype)
        out.append(torch.stack([n, sx[top] / n, sy[top] / n, torch.atan2(ss[top], sc[top])], 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--every', type=int, default=1, help='every n-th query (time)')
    ap.add_argument('--name', default='r6s')
    a = ap.parse_args()
    from ellipse_recog.aerial import pieces as PC
    from ellipse_recog.aerial.pieces import PieceGrid
    det, mp, half = 'harris05_d30k_ow4', 'big_d_harris05_d30k_ow4_z19', 12500.0
    seq = DV.make_seq(a.seq)
    dev = 'cuda'
    mx = np.asarray(PC.box_landmarks(mp, half))[:, :2]
    md = np.asarray(PC.box_dirs(mp, half, det), np.float64)
    mc = np.load(R3.code_path(mp, half)).view(np.int64)[:, 0]
    meta = json.load(open(f'{D.OUT}/pieces_runs/ds-r3-{a.seq}-30k-h12500/meta.json'))
    g = PieceGrid(meta['lo'], meta['hi'], meta['size'])
    excl = np.zeros(len(mx), bool)
    for p in DV.flight_pieces(seq, meta):
        c0, c1 = g.box(p)
        excl |= np.all((mx >= np.asarray(c0) - 400.0) & (mx < np.asarray(c1) + 400.0), 1)
    ok = np.isfinite(md)
    lo = mx.min(0)
    tiles = [(e, n) for e in np.arange(lo[0], mx[:, 0].max(), TILE) for n in np.arange(lo[1], mx[:, 1].max(), TILE)]
    tix = []
    for core in tiles:
        m = ok & np.all((mx >= np.asarray(core) - OVER) & (mx < np.asarray(core) + TILE + OVER), 1)
        J = np.flatnonzero(m)
        tix.append((core, J, J[~excl[J]], bool(excl[J].any())))
    MX, MD, MC = (torch.as_tensor(v, device=dev) for v in (mx, md, mc))
    qcf = np.load(R3.qcode_path(a.seq, det))
    frames = seq.frames[::a.every]
    nq = len(frames)
    L = {suf: dict(count=np.full((nq, NLIST), -1, np.int32), votes=np.zeros((nq, NLIST), np.int32),
                   t=np.full((nq, NLIST, 3), np.nan), head=np.full((nq, NLIST), np.nan),
                   piece=np.zeros((nq, NLIST), np.int32), score=np.full((nq, NLIST), np.nan)) for suf in ('', '-nim')}
    rows, t0 = [], time.time()
    for k, f in enumerate(frames):
        tq = time.time()
        q80, qd = seq.points(int(f), det)
        q = q80 * seq.agl(int(f)) / 80.0
        good = np.isfinite(qd)
        Q = torch.as_tensor(q[good], device=dev)
        QD = torch.as_tensor(qd[good], device=dev)
        QC = torch.as_tensor(qcf[f'f{int(f)}'][:, good].copy().view(np.int64)[..., 0], device=dev)
        res = {'': [], '-nim': []}
        for core, J, Jc, has_ex in tix:
            if not len(J):
                continue
            Jt = torch.as_tensor(J, device=dev)
            b = tile_bins(Q, QD, QC, MX[Jt], MD[Jt], MC[Jt], core)
            res[''] += b
            if not has_ex:
                res['-nim'] += b
            elif len(Jc):
                Jt = torch.as_tensor(Jc, device=dev)
                res['-nim'] += tile_bins(Q, QD, QC, MX[Jt], MD[Jt], MC[Jt], core)
        torch.cuda.synchronize()
        ms = (time.time() - tq) * 1e3
        R, tt, _ = seq.truth(int(f))
        hq = DV.heading(np.asarray(R))
        rank = -1
        for suf, lst in res.items():
            B = torch.cat(lst).cpu().numpy() if lst else np.zeros((0, 4))
            B = B[np.argsort(-B[:, 0], kind='stable')[:NLIST]]
            n = len(B)
            L[suf]['count'][k, :n] = B[:, 0]
            L[suf]['votes'][k, :n] = B[:, 0]
            L[suf]['t'][k, :n, :2] = B[:, 1:3]
            L[suf]['t'][k, :n, 2] = 0.0
            L[suf]['head'][k, :n] = B[:, 3]
            L[suf]['score'][k, :n] = B[:, 0]
            if not suf and n:
                ist = (np.hypot(*(B[:, 1:3] - np.asarray(tt)[:2]).T) <= 10.0) & \
                    (np.degrees(np.abs((B[:, 3] - hq + np.pi) % (2 * np.pi) - np.pi)) <= 5.0)
                rank = int(np.flatnonzero(ist)[0]) if ist.any() else -1
        rows.append(dict(frame=int(f), agl=seq.agl(int(f)), rank_tail=rank, ms=ms, n_q=int(good.sum())))
        if k % 25 == 0:
            print(f'  {a.seq} {k}/{nq} {time.time() - t0:.0f} s, {ms:.0f} ms', flush=True)
    for suf in ('', '-nim'):
        np.savez(f'{D.RES}/ds-dev-hyp1000-{a.name}-{a.seq}{suf}.npz', frame=frames, **L[suf])
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-dev-{a.name}-{a.seq}-vote.csv', index=False)
    print(f'{a.seq}: true in the list {int((df.rank_tail >= 0).sum())}, first {int((df.rank_tail == 0).sum())}, '
          f'{df.ms.median():.0f} ms per query', flush=True)


if __name__ == '__main__':
    main()
