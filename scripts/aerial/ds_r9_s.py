"""Round 9 (agent "desc", docs/sat_desc.md section 17): the single-corner vote of ``ds_r6_s.py`` (its vote function
``tile_bins`` and constants, unchanged) on any map area: AMtown (h12500), hkisland (h11000), vpair (fixed box).
Control: the map corners of the flight pieces left out (per query for VPAIR), the grid of the round-3/4 tuple run
given by --grid-tag. Run name ``r9s-<seq>``; then ``ds_r3.py rescore / decide / table`` as round 8.

    gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r9_s.py \
        --seq HKisland01 --area hkisland --half 11000 --grid-tag ds-r4-HKisland01
"""
from __future__ import annotations

import argparse
import json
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
from ds_r6_s import NLIST, OVER, TILE, tile_bins  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--area', default='amtown')
    ap.add_argument('--half', type=float, default=None)
    ap.add_argument('--qdet', default='harris05_d30k_ow4')
    ap.add_argument('--grid-tag', required=True, help='pieces_runs tag whose meta gives the piece grid of the control')
    a = ap.parse_args()
    from ellipse_recog.aerial import pieces as PC
    from ellipse_recog.aerial.pieces import PieceGrid
    det, mp = 'harris05_d30k_ow4', 'big_d_harris05_d30k_ow4_z19'
    seq = DV.make_seq(a.seq)
    dev = 'cuda'
    mx = np.asarray(PC.box_landmarks(mp, a.half, a.area))[:, :2]
    md = np.asarray(PC.box_dirs(mp, a.half, det, a.area), np.float64)
    mc = np.load(R3.code_path(mp, a.half, a.area)).view(np.int64)[:, 0]
    meta = json.load(open(f'{D.OUT}/pieces_runs/{a.grid_tag}/meta.json'))
    g = PieceGrid(meta['lo'], meta['hi'], meta['size'])
    drop = DV.flight_pieces(seq, meta)
    ok = np.isfinite(md)
    lo, hi = mx.min(0), mx.max(0)
    tiles = []
    for e in np.arange(lo[0], hi[0], TILE):
        for n in np.arange(lo[1], hi[1], TILE):
            J = np.flatnonzero(ok & np.all((mx >= np.array([e, n]) - OVER) & (mx < np.array([e, n]) + TILE + OVER), 1))
            if len(J):
                tiles.append((np.array([e, n]), J))
    boxes = lambda ps: [(np.asarray(g.box(p)[0]) - 400.0, np.asarray(g.box(p)[1]) + 400.0) for p in ps]  # noqa: E731

    def control_tiles(ps):
        bx = boxes(ps)
        out = []
        for core, J in tiles:
            t0, t1 = core - OVER, core + TILE + OVER
            hit = [b for b in bx if np.all(b[0] < t1) and np.all(b[1] > t0)]
            if not hit:
                out.append((core, J, False))
                continue
            x = mx[J]
            ex = np.zeros(len(J), bool)
            for b0, b1 in hit:
                ex |= np.all((x >= b0) & (x < b1), 1)
            out.append((core, J[~ex], True))
        return out
    fixed = None if isinstance(drop, dict) else control_tiles(drop)
    MX, MD, MC = (torch.as_tensor(v, device=dev) for v in (mx, md, mc))
    qcf = np.load(R3.qcode_path(a.seq, a.qdet))
    frames = seq.frames
    nq = len(frames)
    L = {suf: dict(count=np.full((nq, NLIST), -1, np.int32), votes=np.zeros((nq, NLIST), np.int32),
                   t=np.full((nq, NLIST, 3), np.nan), head=np.full((nq, NLIST), np.nan),
                   piece=np.zeros((nq, NLIST), np.int32), score=np.full((nq, NLIST), np.nan)) for suf in ('', '-nim')}
    rows, t0 = [], time.time()
    for k, f in enumerate(frames):
        tq = time.time()
        q80, qd = seq.points(int(f), a.qdet)
        q = q80 * seq.agl(int(f)) / 80.0
        good = np.isfinite(qd)
        Q, QD = torch.as_tensor(q[good], device=dev), torch.as_tensor(qd[good], device=dev)
        QC = torch.as_tensor(qcf[f'f{int(f)}'][:, good].copy().view(np.int64)[..., 0], device=dev)
        ctl = fixed if fixed is not None else control_tiles(drop[k])
        res = {'': [], '-nim': []}
        for (core, J), (_, Jc, changed) in zip(tiles, ctl):
            b = tile_bins(Q, QD, QC, MX[torch.as_tensor(J, device=dev)], MD[torch.as_tensor(J, device=dev)],
                          MC[torch.as_tensor(J, device=dev)], core)
            res[''] += b
            if not changed:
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
        np.savez(f'{D.RES}/ds-dev-hyp1000-r9s-{a.seq}{suf}.npz', frame=frames, **L[suf])
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-dev-r9s-{a.seq}-vote.csv', index=False)
    print(f'{a.seq}: true in the list {int((df.rank_tail >= 0).sum())}, first {int((df.rank_tail == 0).sum())}, '
          f'{df.ms.median():.0f} ms per query', flush=True)


if __name__ == '__main__':
    main()
