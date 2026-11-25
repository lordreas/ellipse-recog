"""Relative motion between tune queries from the image motion chain, and its drift against the truth (brief "seq").

    env -u PYTHONPATH uv run python scripts/aerial/sq_motion.py [--gaps 1 2 3 4 5 6 7 8 16]

The image motion table (SIFT + RANSAC similarity between consecutive processed frames, 25 frames apart, on the
levelled images; ``scripts/aerial/drone_frontend.py``) is chained from query a to query b of the same block
(``seqcheck.image_motion``; scale from the measured height as the method's query). The truth (ORACLE: RTK, attitude
and mount, ``Frames.true_similarity``) gives the same motion for the evaluation. Per pair: position error of b's
nadir point (m), heading error (deg), scale of the chain. Writes results/sq-motion-tune.csv; prints quantiles per gap.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import seqcheck as SC  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

HEIGHT = 80.0
LIST = f'{OUT}/results/pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz'


def blocks_of(frames: np.ndarray, cached: np.ndarray) -> list[np.ndarray]:
    """Runs of tune frames that are consecutive processed frames (the blocks of the tune part)."""
    pos = np.searchsorted(cached, frames)
    assert (cached[pos] == frames).all()
    cut = np.flatnonzero(np.diff(pos) != 1) + 1
    return np.split(frames, cut)


def motion_inputs(frames):
    """Nadir pixels, height scale (measured height / assumed height) and gsd of the processed frames (no truth)."""
    F = Frames()
    nad, sc = {}, {}
    gsd = None
    for f in frames:
        d = Q._load(int(f))
        nad[int(f)] = np.asarray(d['nadir'], np.float64)
        sc[int(f)] = float(F.agl[int(f)]) / HEIGHT
        g = float(d['gsd'])
        assert gsd is None or gsd == g
        gsd = g
    return nad, sc, gsd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gaps', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 7, 8, 16])
    a = ap.parse_args()
    frames = np.load(LIST)['frame']
    cached = Q.cached_frames()
    motion = Q.motion_table()
    nad, sc, gsd = motion_inputs(cached)
    F, M = Frames(), Mount.load()
    truth = {int(f): F.true_similarity(int(f), M, HEIGHT) for f in frames}   # ORACLE: evaluation only
    rows = []
    for bi, blk in enumerate(blocks_of(frames, cached)):
        for g in a.gaps:
            for k in range(len(blk) - g):
                fa, fb = int(blk[k]), int(blk[k + g])
                chain = [int(x) for x in blk[k:k + g + 1]]
                im = SC.image_motion(chain, fa, fb, motion, nad, sc, gsd)
                Ra, ta, _ = truth[fa]
                Rb, tb, _ = truth[fb]
                phi_o, d_o = SC.oracle_motion(Ra, ta, Rb, tb)
                row = dict(block=bi, gap=g, frame_a=fa, frame_b=fb, dist_true=float(np.hypot(*d_o)),
                           phi_true_deg=math.degrees(phi_o), ok=im is not None,
                           min_inliers=min(motion[(c0, c1)][1] for c0, c1 in zip(chain[:-1], chain[1:])))
                if im is not None:
                    phi, d, s = im
                    row.update(dx=d[0], dy=d[1], phi_deg=math.degrees(phi), scale=s,
                               err_m=float(np.hypot(*(d - d_o))), err_deg=abs(math.degrees(SC.wrap(phi - phi_o))),
                               err_along=float(np.dot(d - d_o, d_o) / max(np.hypot(*d_o), 1e-9)),
                               dist_img=float(np.hypot(*d)))
                rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(f'{OUT}/results', exist_ok=True)
    out = f'{OUT}/results/sq-motion-tune.csv'
    df.to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    print('wrote', out, len(df), 'pairs')
    for g, d in df.groupby('gap'):
        ok = d[d.ok]
        q = lambda c: '/'.join(f'{x:.2f}' for x in np.percentile(ok[c], [50, 90, 99, 100]))  # noqa: E731
        print(f'gap {g} ({g * 2.5:.1f} s, median {d.dist_true.median():.1f} m): pairs {len(d)} chain ok {len(ok)}; '
              f'position error m 50/90/99/100% {q("err_m")}; heading error deg {q("err_deg")}; '
              f'|scale - 1| {q("scale") if False else "/".join(f"{x:.4f}" for x in np.percentile(np.abs(ok.scale - 1), [50, 90, 99, 100]))}; '
              f'along-track error median {ok.err_along.median():+.2f} m', flush=True)


if __name__ == '__main__':
    main()
