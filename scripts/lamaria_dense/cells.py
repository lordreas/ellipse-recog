"""Hand-over of the dense wall cells per piece (for the vote over time), C1 causal odometry frame. No truth.

  cells.py --seqs ...   -> OUT/cells/<seq>.npz, OUT/cells/README.md

Pieces: handover.pieces (about 25 m of walk; the same pieces as lines/<seq>.csv). Points: depth points with >= 1
agreeing frame (consist.py), placed in W with the anchor = last keyframe of the piece. Ground plane as dstruct.plane.
Cells: 0.1 m top-down cells of the points 0.5-30 m above the plane and 1-25 m from the walk, with >= 2 points (loose:
the consumer filters).
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.spatial import cKDTree

import dcommon as D
import dstruct as S
import handover as H

README = """# Dense wall cells per piece of the walk (lamaria_dense)

One file per run: `<sequence>.npz` (numpy). Written by `scripts/lamaria_dense/cells.py` (branch `lamaria-dense`).
No truth was used.

Frame: the 2D top view of the C1 causal odometry frame W (`lamaria_colcfg/r1/<sequence>/C1`; gravity-aligned; metres).
A piece is about 25 m of walk (the same pieces as `../lines/<sequence>.csv`); its shape comes from the C1 final-BA
keyframe poses and it is placed in W with the causal pose of its last keyframe (t_end).

Arrays (one entry per cell; cells of 0.1 m x 0.1 m):

| Array | Meaning |
|---|---|
| piece | piece index |
| x, y | cell centre in W (m), float64 |
| n_points | dense points in the cell (0.5-30 m above the ground plane) |
| n_frames | different depth frames (reference frames, both cameras) with a point in the cell |
| n_hbins | occupied height bins of 0.5 m |
| h_min, h_max | lowest / highest point above the ground plane (m) |
| n_agree2 | points with >= 2 agreeing frames (all points have >= 1) |

Per piece (arrays of length = number of pieces): `p_id`, `p_t_start`, `p_t_end` (ns, dataset clock; the piece is known
at t_end), `p_walk_ptr` + `walk_xy` (keyframe positions of the walk in W, CSR layout: walk of piece i =
walk_xy[p_walk_ptr[i]:p_walk_ptr[i+1]]), `p_walk_t` (their times), `p_plane_h` (device height above the plane, m).

Filters applied: >= 2 points per cell; 0.5-30 m above the ground plane; 1-25 m from the walk. Suggested filters for a
vote (lamaria_dense development runs): n_frames >= 2, n_hbins >= 2, height 1-10 m (cells with h_max < 3 m are mostly
vans, people, awnings). Depth points have >= 1 agreeing frame (docs/lamaria_dense.md section 2).
"""


def piece_cells(R, t0, t1, seed):
    P, fid, uv, ft = R.points_F(t0, t1)
    na = np.concatenate(R.last_na) if R.last_na else np.zeros(0, np.int16)
    walk, wt = R.walk_F(t0, t1)
    if len(P) < 100 or len(walk) < 5:
        return None
    A = R.anchor_W(t1)
    PW = S.apply(A, P.astype(np.float64))
    WW = S.apply(A, walk)
    pl = S.plane(PW, WW, np.random.default_rng(seed))
    if pl is None:
        return None
    h = PW @ pl['n'] - pl['d']
    dw = cKDTree(WW[:, :2]).query(PW[:, :2])[0]
    m = (h >= 0.5) & (h <= 30) & (dw >= 1) & (dw <= 25)
    Q, f, hh, a2 = PW[m, :2], fid[m], h[m], na[m] >= 2
    c = np.floor(Q / 0.1).astype(np.int64)
    c0 = c.min(0) if len(c) else np.zeros(2, np.int64)
    key = (c[:, 0] - c0[0]) * 10_000_019 + (c[:, 1] - c0[1])
    o = np.argsort(key, kind='stable')
    key, c, f, hh, a2 = key[o], c[o], f[o], hh[o], a2[o]
    uk, st, cnt = np.unique(key, return_index=True, return_counts=True)
    good = cnt >= 2
    rows = []
    for s0, n in zip(st[good], cnt[good]):
        sl = slice(s0, s0 + n)
        rows.append((c[s0, 0], c[s0, 1], n, len(np.unique(f[sl])), len(np.unique(np.floor(hh[sl] / 0.5))),
                     hh[sl].min(), hh[sl].max(), int(a2[sl].sum())))
    r = np.array(rows, float).reshape(-1, 8)
    dev_h = float(np.median(WW @ pl['n'] - pl['d']))
    return dict(x=(r[:, 0] + 0.5) * 0.1, y=(r[:, 1] + 0.5) * 0.1, n_points=r[:, 2].astype(np.int32),
                n_frames=r[:, 3].astype(np.int16), n_hbins=r[:, 4].astype(np.int16), h_min=r[:, 5].astype(np.float32),
                h_max=r[:, 6].astype(np.float32), n_agree2=r[:, 7].astype(np.int32), walk=WW[:, :2], walk_t=wt,
                plane_h=dev_h)


def run_seq(seq):
    R = S.Run(seq, min_agree=1)
    out = {k: [] for k in ('piece', 'x', 'y', 'n_points', 'n_frames', 'n_hbins', 'h_min', 'h_max', 'n_agree2')}
    pid, pt0, pt1, wptr, wxy, wt, ph = [], [], [], [0], [], [], []
    for pi, (t0, t1) in enumerate(H.pieces(R)):
        c = piece_cells(R, t0, t1, pi)
        if c is None:
            continue
        n = len(c['x'])
        out['piece'].append(np.full(n, pi, np.int32))
        for k in out:
            if k != 'piece':
                out[k].append(c[k])
        pid.append(pi)
        pt0.append(t0)
        pt1.append(t1)
        wxy.append(c['walk'])
        wt.append(c['walk_t'])
        wptr.append(wptr[-1] + len(c['walk']))
        ph.append(c['plane_h'])
    arr = {k: np.concatenate(v) for k, v in out.items()}
    (D.OUT / 'cells').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(D.OUT / 'cells' / f'{seq}.npz', **arr, p_id=np.array(pid), p_t_start=np.array(pt0, np.int64),
                        p_t_end=np.array(pt1, np.int64), p_walk_ptr=np.array(wptr), walk_xy=np.concatenate(wxy),
                        p_walk_t=np.concatenate(wt), p_plane_h=np.array(ph))
    print(seq, 'pieces', len(pid), 'cells', len(arr['x']), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*', default=D.ALL)
    a = ap.parse_args()
    for s in a.seqs:
        run_seq(s)
    (D.OUT / 'cells' / 'README.md').write_text(README)


if __name__ == '__main__':
    main()
