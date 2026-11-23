"""Image check, analysis only: does a search over heading and a larger shift raise the score of true hypotheses with a
pose error (the misses of the frozen rule), and how much does it raise the scores of wrong hypotheses (brief
"imgcheck", docs/sat_imgcheck.md section 9)? The frozen rule is not changed; no pose is refined in any result file.

    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_refine.py

Per hypothesis: the mean z of the three fields for heading offsets -6..6 deg (step 1.5 deg) and peak radius 3 m and
6 m (ring from 9 m for the 6 m radius); the best value over the offsets and the offset of the best.
Part 1: the misses (true hypothesis among the first 100, not accepted) and the near answer of 100 / 625 / 2,460 km2.
Part 2: the wrong hypotheses (beyond 50 m) of every 10th tune query at 100 km2 (single images): the noise of the
wider search. Output: data/work/demos/aerial/imgcheck/refine.csv.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic_eval as E  # noqa: E402

from ellipse_recog.aerial import imgcheck as IC  # noqa: E402

ROT = np.arange(-6.0, 6.01, 1.5)
FIELDS = ('ngc', 'goc', 'gou')


def search(S, T, nad, shape, head, t, marg, f=2, g=0.5):
    """Best mean z over the heading offsets for peak radius 3 m (ring 6 m) and 6 m (ring 9 m)."""
    out = {}
    for rp, rr in ((3.0, 6.0), (6.0, 9.0)):
        out[rp] = (-np.inf, np.nan)
    z0 = None
    for dr in ROT:
        sat, sv = S.sample(head + np.radians(dr), t, nad, shape, IC.G0, margin_px=marg * f)
        sg, svv = IC.downsample(sat, sv, f)
        Fs, ms = IC.fields(sg, svv, 1.0, erode=0)
        for rp, rr in ((3.0, 6.0), (6.0, 9.0)):
            r = IC.correlate(T, Fs, ms, g, rp, rr)
            z = float(np.mean([r[k][1] for k in FIELDS]))
            if dr == 0 and rp == 3.0:
                z0 = z
            if z > out[rp][0]:
                out[rp] = (z, dr)
    return z0, out


def main():
    cv2.setNumThreads(1)
    S = IC.SatSampler()
    marg = 32
    jobs = []                                          # (label, scores npz, csv of the frozen rule, rows)
    runs = [('100 km2', 'tune-B5km-single-dir-g512', 'tail0.001'),
            ('625 km2 per piece', 'tune-B12.5km-P5-dir-g512', 'thrall'),
            ('625 km2 global choose', 'tune-B12.5km-P5-dir-g512gc', 'thrall'),
            ('2,460 km2', 'tune-B24.8km-P5o200-dir-g512', 'thrall')]
    rows = []
    for lab, rid, suf in runs:
        for st in ('s0', 's3'):
            d = E.load(f'ic-scores-{rid}-{st}-grad05.npz')
            df = pd.read_csv(f'{E.RES}/ic-{rid}-{st}-grad05-mean_z-{suf}-n100.csv')
            sc = E.score_of(d, 'mean', 'z')
            for _, r in df[(df.true_in_N & ~df.found) | df.near].iterrows():
                k = int(np.flatnonzero(d['frame'] == r.frame)[0])
                cand = np.flatnonzero(d['is_true'][k, :100] | ((d['dist'][k, :100] <= 10) & d['valid'][k, :100]))
                j = int(cand[np.argmax(sc[k, cand])])   # the best true (or near, within 10 m) hypothesis
                jobs.append((lab, st, d, k, j, 'near' if r.near else 'missed', float(r.thr)))
    for lab, st, d, k, j, kind, thr in jobs:
        fr = int(d['frame'][k])
        gray, valid, nad = IC.load_drone(fr)
        dg, dv = IC.downsample(gray, valid, 2)
        Fd, md = IC.fields(dg, dv, 1.0)
        T = IC.Template(Fd, md, marg)
        z0, out = search(S, T, nad, gray.shape, float(d['head'][k, j]), d['t'][k, j, :2], marg)
        rows.append(dict(part=1, map=lab, strip=st, frame=fr, hyp=j, kind=kind, dist=float(d['dist'][k, j]),
                         ang=float(d['ang'][k, j]), thr=thr, z0=z0, z_r3=out[3.0][0], rot_r3=out[3.0][1],
                         z_r6=out[6.0][0], rot_r6=out[6.0][1]))
        print(rows[-1], flush=True)
    d = E.load('ic-scores-tune-B5km-single-dir-g512-s0-grad05.npz')
    for k in range(0, len(d['frame']), 10):
        fr = int(d['frame'][k])
        gray, valid, nad = IC.load_drone(fr)
        dg, dv = IC.downsample(gray, valid, 2)
        Fd, md = IC.fields(dg, dv, 1.0)
        T = IC.Template(Fd, md, marg)
        for j in np.flatnonzero(d['is_wrong'][k, :100]):
            z0, out = search(S, T, nad, gray.shape, float(d['head'][k, j]), d['t'][k, j, :2], marg)
            rows.append(dict(part=2, map='100 km2', strip='s0', frame=fr, hyp=int(j), kind='wrong',
                             dist=float(d['dist'][k, j]), ang=float(d['ang'][k, j]), thr=np.nan, z0=z0,
                             z_r3=out[3.0][0], rot_r3=out[3.0][1], z_r6=out[6.0][0], rot_r6=out[6.0][1]))
        print(f'noise sample: query {k}, {len(rows)} rows', flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(f'{IC.OUT}/imgcheck/refine.csv', index=False)
    w = out[out.part == 2]
    for c in ('z0', 'z_r3', 'z_r6'):
        print(f'wrong {c}: n {len(w)} q99 {w[c].quantile(0.99):.2f} q999 {w[c].quantile(0.999):.2f} max {w[c].max():.2f}')


if __name__ == '__main__':
    main()
