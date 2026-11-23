"""Image check, second stage with a dense learned matcher (RoMa v2), step 1: the pair list (brief "imgcheck",
docs/sat_imgcheck.md section 7). Images stay on this machine.

    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_roma_prep.py

Pairs (tune part; labels from the result files of the frozen gradient rule, i.e. from the evaluation; the second stage
itself never sees them):
- positives: the accepted true hypotheses of the frozen rule (N = 100) at 100 km2 (single images, strips) and at
  625 km2 (per-piece hypotheses);
- negatives: per control query the wrong hypothesis with the best gradient score among the first 100 (the look-alike):
  at 100 km2 the own control (hypotheses within 50 m of the truth removed), at 625 km2 the pieces agent's control
  (map without the flight-area piece); 204 single images and 204 strips each.
Image A = the drone image of the query (strips: the middle image), 0.25 m, as cached; image B = the satellite crop
(colour) on the drone grid at the hypothesis pose, extended by 16 m on every side. Output:
data/work/demos/aerial/imgcheck/roma/pairs.txt (name, A, B) and pairs.csv (name, set, frame, hypothesis, half, label,
gradient score, margin).
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd

from ellipse_recog.aerial import imgcheck as IC

RES = f'{IC.OUT}/results'
DIR = f'{IC.OUT}/imgcheck/roma'
MARGIN_M = 16.0

SETS = [  # (set name, per-query csv of the frozen rule, scores npz, which hypothesis, label)
    ('p100s0', 'ic-tune-B5km-single-dir-g512-s0-grad05-mean_z-tail0.001-n100.csv',
     'ic-scores-tune-B5km-single-dir-g512-s0-grad05.npz', 'found', 1),
    ('p100s3', 'ic-tune-B5km-single-dir-g512-s3-grad05-mean_z-tail0.001-n100.csv',
     'ic-scores-tune-B5km-single-dir-g512-s3-grad05.npz', 'found', 1),
    ('p625s0', 'ic-tune-B12.5km-P5-dir-g512-s0-grad05-mean_z-thrall-n100.csv',
     'ic-scores-tune-B12.5km-P5-dir-g512-s0-grad05.npz', 'found', 1),
    ('p625s3', 'ic-tune-B12.5km-P5-dir-g512-s3-grad05-mean_z-thrall-n100.csv',
     'ic-scores-tune-B12.5km-P5-dir-g512-s3-grad05.npz', 'found', 1),
    ('n100s0', 'ic-tune-B5km-single-dir-g512-s0-grad05-mean_z-tail0.001-n100.csv',
     'ic-scores-tune-B5km-single-dir-g512-s0-grad05.npz', 'nim', 0),
    ('n100s3', 'ic-tune-B5km-single-dir-g512-s3-grad05-mean_z-tail0.001-n100.csv',
     'ic-scores-tune-B5km-single-dir-g512-s3-grad05.npz', 'nim', 0),
    ('n625s0', 'ic-tune-B12.5km-P5-dir-g512-s0-nim-grad05-mean_z-thrall-n100.csv',
     'ic-scores-tune-B12.5km-P5-dir-g512-s0-nim-grad05.npz', 'chosen', 0),
    ('n625s3', 'ic-tune-B12.5km-P5-dir-g512-s3-nim-grad05-mean_z-thrall-n100.csv',
     'ic-scores-tune-B12.5km-P5-dir-g512-s3-nim-grad05.npz', 'chosen', 0),
]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='', help='suffix of the list files (pairs<tag>.txt / .csv)')
    ap.add_argument('--set', nargs=5, action='append', metavar=('NAME', 'CSV', 'NPZ', 'WHICH', 'LABEL'),
                    help="other sets instead of the tune sets; WHICH: found | nim | chosen | accepted (every hypothesis "
                         "the gradient rule accepts; label 1 if found, 0 if wrong place, -1 if near; LABEL is then "
                         "ignored unless the run is a control)")
    a = ap.parse_args()
    os.makedirs(f'{DIR}/img', exist_ok=True)
    S = IC.SatSampler()
    marg = int(round(MARGIN_M / IC.G0))
    rows, lines = [], []
    sets = [(n, c, z, w, int(lb)) for n, c, z, w, lb in a.set] if a.set else SETS
    for name, csv, npz, which, label in sets:
        df = pd.read_csv(f'{RES}/{csv}')
        z = np.load(f'{RES}/{npz}')
        col = 'chosen'
        if which == 'found':
            sel = df[df.found & df.accepted]
        elif which == 'nim':
            sel = df[df.nim_chosen >= 0]
            col = 'nim_chosen'
        elif which == 'accepted':
            sel = df[df.accepted].copy()
            sel['lab'] = np.where(sel.found, 1, np.where(sel.wrong_place, 0, -1))
        else:
            sel = df[df.chosen >= 0]
        for _, r in sel.iterrows():
            fr, j = int(r.frame), int(r[col])
            k = int(np.flatnonzero(z['frame'] == fr)[0])
            pn = f'{name}_{fr:06d}_{j:03d}'
            b = f'{DIR}/img/{pn}_sat.png'
            if not os.path.exists(b):
                img = cv2.imread(f'{IC.IMG}/{fr:06d}.png', cv2.IMREAD_COLOR)
                nad = np.load(f'{IC.IMG}/{fr:06d}.npz')['nadir']
                sat, _ = S.sample(float(z['head'][k, j]), z['t'][k, j, :2], nad, img.shape[:2], IC.G0, margin_px=marg,
                                  color=True)
                cv2.imwrite(b, sat)
            sc = float(z['z'][k, j].astype(float).mean())
            lab = int(r.lab) if which == 'accepted' else label
            rows.append(dict(name=pn, set=name, frame=fr, hyp=j, half=r.half, label=lab, grad_score=sc, margin_px=marg))
            lines.append(f'{pn} {IC.IMG}/{fr:06d}.png {b}')
        print(name, len(sel), flush=True)
    pd.DataFrame(rows).to_csv(f'{DIR}/pairs{a.tag}.csv', index=False)
    open(f'{DIR}/pairs{a.tag}.txt', 'w').write('\n'.join(lines) + '\n')
    print(len(rows), 'pairs')


if __name__ == '__main__':
    main()
