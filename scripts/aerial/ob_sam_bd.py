"""Night 2026-11-24 (agent "objects"): are large SAM segments more stable between drone and satellite than small ones?
Tune part, truth side (diagnosis). For each minimum segment area A (the partitions of ob_sam.py): the share of the
drone segment-boundary pixels that lie within --tol m of a satellite segment boundary at the true pose, against the
same share at random poses inside the map (chance). The satellite boundaries come from the chunk windows (160 m),
each kept inside its 120 m core, so the chunk edges make no boundary.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ob_sam_bd.py
Output: data/work/demos/aerial/diag/ob_sam_bd.json and a table on stdout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ob_agree import drone_to_mosaic, sample, shift_en  # noqa: E402
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

OBJ = f'{OUT}/cache/obj'
IMG = f'{OUT}/cache/img025'
G = 0.25


def boundary(lab, zero=False):
    b = np.zeros(lab.shape, bool)
    d = lab[:-1] != lab[1:]
    b[:-1] |= d
    b[1:] |= d
    d = lab[:, :-1] != lab[:, 1:]
    b[:, :-1] |= d
    b[:, 1:] |= d
    if not zero:                                   # a boundary between two segments, not to 'no segment'
        z = lab == 0
        zz = cv2.dilate(z.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        b &= ~zz
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--areas', nargs='+', type=int, default=[0, 100, 500, 2000])
    ap.add_argument('--tol', type=float, default=2.0)
    ap.add_argument('--samples', type=int, default=3)
    a = ap.parse_args()
    F, M = Frames(), Mount.load()
    frames = part_frames(F, 'tune', Q.cached_frames())
    zm = np.load(f'{OBJ}/seg_roads_030/sat_mosaic_z19.npz')
    mval, e0, n1 = zm['valid'], float(zm['e0']), float(zm['n1'])
    H, W = mval.shape
    chunks = sorted(glob.glob(f'{OBJ}/sam/sat_z19/*.npz'))
    out = {}
    rng = np.random.default_rng(0)
    ys, xs = np.nonzero(cv2.erode(mval.astype(np.uint8), np.ones((161, 161), np.uint8)))
    poses = {int(fr): [(rng.uniform(0, 2 * np.pi), np.array([e0 + (xs[j] + 0.5) * G, n1 - (ys[j] + 0.5) * G]) -
                        shift_en()) for j in rng.integers(len(xs), size=a.samples)] for fr in frames}
    for A in a.areas:
        mb = np.zeros((H, W), bool)
        mseg = np.zeros((H, W), bool)                 # covered by a segment (map)
        for f in chunks:
            z = np.load(f)
            lab = z['lab_%d' % A]
            we0, wn0, we1, wn1 = z['window']
            ce0, cn0, ce1, cn1 = z['core']
            c0, c1 = int(round((ce0 - we0) / G)), int(round((ce1 - we0) / G))
            r0, r1 = int(round((wn1 - cn1) / G)), int(round((wn1 - cn0) / G))
            oc, orr = int(round((ce0 - e0) / G)), int(round((n1 - cn1) / G))
            mb[orr:orr + r1 - r0, oc:oc + c1 - c0] = boundary(lab)[r0:r1, c0:c1]
            mseg[orr:orr + r1 - r0, oc:oc + c1 - c0] = lab[r0:r1, c0:c1] > 0
        dt = cv2.distanceTransform((~mb).astype(np.uint8), cv2.DIST_L2, 5) * G
        near = (dt <= a.tol).astype(np.uint8)
        acc = dict(true=[0, 0], chance=[0, 0])
        nseg_d, cover_d = [], []
        for fr in frames:
            d = np.load(f'{OBJ}/sam/drone/{int(fr):06d}.npz')
            m = np.load(f'{IMG}/drone/{int(fr):06d}.npz')
            lab = d['lab_%d' % A]
            valid = cv2.erode(m['valid'].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            bd = boundary(lab) & valid
            nseg_d.append(len(np.unique(lab[lab > 0])))
            cover_d.append(float((lab[m['valid']] > 0).mean()))
            for kind, ps in (('true', [(None, None)]), ('chance', poses[int(fr)])):
                for rot, cen in ps:
                    Aff = drone_to_mosaic(F, M, fr, m['nadir'], float(m['height']), e0, n1, rot, cen)
                    sv = sample(mval.astype(np.uint8), Aff, lab.shape) > 0
                    nr = sample(near, Aff, lab.shape) > 0
                    ok = bd & sv
                    acc[kind][0] += int((ok & nr).sum())
                    acc[kind][1] += int(ok.sum())
        r = dict(true=acc['true'][0] / max(acc['true'][1], 1), chance=acc['chance'][0] / max(acc['chance'][1], 1),
                 boundary_px_true=acc['true'][1], drone_segments_median=float(np.median(nseg_d)),
                 drone_cover_median=float(np.median(cover_d)), map_cover=float(mseg[mval].mean()),
                 map_boundary_share=float(mb[mval].mean()))
        out[str(A)] = r
        print(f"segments >= {A} m2: drone boundary within {a.tol:g} m of a map boundary {r['true']:.3f} (true pose) / "
              f"{r['chance']:.3f} (random pose); drone segments per image {r['drone_segments_median']:.0f}, covered "
              f"{r['drone_cover_median']:.2f} (map {r['map_cover']:.2f})", flush=True)
    json.dump(out, open(f'{OUT}/diag/ob_sam_bd.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
