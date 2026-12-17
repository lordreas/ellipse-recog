"""Hand-over files for the vote over time (agent lamaria_votetime): wall lines per piece of the walk, odometry frame.

  handover.py --seqs ...   -> OUT/lines/<seq>.csv, OUT/lines/README.md

Pieces: the walk (C1 final-BA keyframe positions) cut every PIECE_M metres of path (a last piece shorter than half of
it is joined to the one before). Points of the depth frames of a piece -> structure (dstruct.structure) in the C1
causal odometry frame W, placed rigidly with the anchor = last keyframe of the piece (X_W = T_causal(t_end)
T_F(t_end)^-1 X_F). No truth is read.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import dcommon as D
import dstruct as S

PIECE_M = json.loads((D.HERE / 'params_dense.json').read_text()).get('piece_m', 25.0)

README = """# Dense facade lines per piece of the walk (lamaria_dense)

One CSV per run: `<sequence>.csv`, one row per wall line. Written by `scripts/lamaria_dense/handover.py` (branch
`lamaria-dense`); parameters `scripts/lamaria_dense/params_dense.json`. No truth was used.

Frame: the 2D top view of the C1 causal odometry frame W (`lamaria_colcfg/r1/<sequence>/C1`, OKVIS world frame,
gravity-aligned; x, y in metres). The shape of a piece comes from the C1 final-BA keyframe poses (local geometry of the
depth step); the piece is placed in W rigidly with the causal pose of its last keyframe (t_end).

Columns:

| Column | Meaning |
|---|---|
| piece | index of the piece (pieces of about {piece} m of walk) |
| t_start, t_end | time span of the piece (ns, the dataset clock); the line is known at t_end |
| x1, y1, x2, y2 | end points of the wall line in W (m) |
| length | length (m) |
| n_points | dense points within 0.25 m of the line and inside its extent (1-30 m above the ground plane) |
| n_cells | not used (0) |
| eave_height | height of the upper end of the facade above the ground plane under the walker (m), only where the facade ends inside the view (top points >= 25 px inside the image); empty otherwise |
| eave_offset | top-down offset of the top points from the wall line, towards the walker positive (m); empty without eave |
| side | side of the line on which the walker is, seen along the line direction (x1, y1) -> (x2, y2): left / right |
| nx, ny | unit normal of the line pointing to the walker side |
| plane_h | device height above the ground plane (m) |

Lines are the wall lines of `dstruct.structure`: 0.1 m top-down cells with >= CMIN points from >= FMIN depth frames over
>= HBIN height bins (0.5 m) at 1-10 m above the ground plane, sequential RANSAC (band TOL, >= MINPTS cells, gaps 1.5 m,
length >= 2 m). Depth: plane sweep of the grey cameras with the agreement filter between frames (`docs/lamaria_dense.md`).
"""


def pieces(R: S.Run, piece_m=PIECE_M):
    p = R.TF[:, :3, 3]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    cuts = [0]
    while True:
        nxt = np.searchsorted(s, s[cuts[-1]] + piece_m)
        if nxt >= len(s):
            break
        cuts.append(int(nxt))
    if len(cuts) > 1 and s[-1] - s[cuts[-1]] < 0.5 * piece_m:
        cuts = cuts[:-1]
    cuts.append(len(s) - 1)
    return [(int(R.kf[a]), int(R.kf[b])) for a, b in zip(cuts[:-1], cuts[1:])]


def run_seq(seq, sp=None):
    R = S.Run(seq)
    rows = []
    for pi, (t0, t1) in enumerate(pieces(R)):
        P, fid, uv, ft = R.points_F(t0, t1)
        walk, wt = R.walk_F(t0, t1)
        if len(P) < 100 or len(walk) < 5:
            continue
        A = R.anchor_W(t1)
        PW = S.apply(A, P.astype(np.float64))
        WW = S.apply(A, walk)
        st = S.structure(PW, fid, uv, WW, seed=pi, sp=sp)
        if st is None:
            continue
        pl = st['plane']
        dev_h = float(np.median(WW @ pl['n'] - pl['d']))
        for s, inf, nr in zip(st['segs'], st['info'], st['side']):
            u = s[2:] - s[:2]
            left = (u[0] * nr[1] - u[1] * nr[0]) > 0
            sg = 1.0 if left else -1.0                 # eave_off is along the left normal of the line direction
            rows.append(dict(piece=pi, t_start=t0, t_end=t1, x1=s[0], y1=s[1], x2=s[2], y2=s[3], length=inf['len'],
                             n_points=inf['n_points'], n_cells=0,
                             eave_height=inf['eave'] if inf['eave_seen'] else np.nan,
                             eave_offset=inf['eave_off'] * sg if inf['eave_seen'] else np.nan,
                             side='left' if left else 'right', nx=nr[0], ny=nr[1], plane_h=dev_h))
    df = pd.DataFrame(rows)
    (D.OUT / 'lines').mkdir(parents=True, exist_ok=True)
    df.to_csv(D.OUT / 'lines' / f'{seq}.csv', index=False, float_format='%.3f')
    print(seq, 'pieces', df['piece'].nunique() if len(df) else 0, 'lines', len(df), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*', default=D.DEV)
    a = ap.parse_args()
    for s in a.seqs:
        run_seq(s)
    sp = dict(S.SP)
    (D.OUT / 'lines' / 'README.md').write_text(README.replace('{piece}', f'{PIECE_M:g}') + f'\nParameters: {sp}\n')


if __name__ == '__main__':
    main()
