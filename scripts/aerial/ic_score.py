"""Image check, step 1: score the hypotheses of a hypothesis file with the gradient correlation (brief "imgcheck",
docs/sat_imgcheck.md). No ground truth is read here.

    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/ic_score.py \
        --hyp data/work/demos/aerial/results/pc-hyp-pc-tune-B5km-single-dir-g512-s0.npz --tag grad05 [--N 100]
        [--factor 2] [--sigma 1.0] [--margin 16] [--r-peak 3] [--r-ring 6] [--limit 0]

Per query: the drone image of the query frame (for a strip: its middle image) at 0.25 m, the satellite crop of the same
footprint at each hypothesis pose (``aerial/imgcheck.py``), three gradient fields, the normalised correlation over
shifts up to ``--margin`` m; per field the peak within ``--r-peak`` m and its z value against the shifts beyond
``--r-ring`` m. Output: data/work/demos/aerial/results/ic-scores-<run>.npz with frame, count, votes, head, t (copied
from the hypothesis file), peak / z / dx / dy (Q, N, fields) and the time per hypothesis.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from ellipse_recog.aerial import imgcheck as IC

FIELDS = ('ngc', 'goc', 'gou')


def run_id_of(hyp_path: str, tag: str) -> str:
    b = os.path.basename(hyp_path)
    assert b.startswith('pc-hyp-pc-') and b.endswith('.npz'), b
    return f"ic-{b[len('pc-hyp-pc-'):-4]}-{tag}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hyp', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--factor', type=int, default=2, help='working gsd = 0.25 m times this factor')
    ap.add_argument('--sigma', type=float, default=1.0, help='Gaussian blur before the gradients (working pixels)')
    ap.add_argument('--margin', type=float, default=16.0, help='largest shift (m): the ring statistics need it')
    ap.add_argument('--r-peak', type=float, default=3.0)
    ap.add_argument('--r-ring', type=float, default=6.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--rot', type=float, nargs='+', default=[0.0], help='heading offsets (deg) tried per hypothesis')
    ap.add_argument('--mosaic', action='store_true', help='strip queries: all images of the strip (joint correlation '
                    'in the grid of the middle image, image-to-image motion of the front-end) instead of the middle one')
    a = ap.parse_args()
    cv2.setNumThreads(a.threads)
    rid = run_id_of(a.hyp, a.tag)
    hz = np.load(a.hyp)
    Qn = len(hz['frame']) if not a.limit else min(a.limit, len(hz['frame']))
    N = min(a.N, hz['count'].shape[1])
    g = IC.G0 * a.factor
    marg = int(round(a.margin / g))
    S = IC.SatSampler()
    K = len(FIELDS)
    peak = np.full((Qn, N, K), np.nan, np.float32)
    zval = np.full((Qn, N, K), np.nan, np.float32)
    dx = np.full((Qn, N, K), np.nan, np.float32)
    dy = np.full((Qn, N, K), np.nan, np.float32)
    ms_h = np.full((Qn, N), np.nan, np.float32)
    ms_q = np.zeros(Qn, np.float32)
    strip = 0
    if a.mosaic:                                       # strip of 2 k + 1 images: k from the json of the pieces run
        from ellipse_recog.aerial import queries as Qm
        pc = os.path.basename(a.hyp)[len('pc-hyp-'):-4]
        strip = int(json.load(open(f'{IC.OUT}/results/{pc}.json'))['strip'])
        allf = list(Qm.cached_frames())
        motion = Qm.motion_table()
    n_img = np.ones(Qn, np.int16)
    t_all = time.time()
    for k in range(Qn):
        tq = time.perf_counter()
        fr = int(hz['frame'][k])
        if strip:
            jf = allf.index(fr)
            fs = allf[max(0, jf - strip):jf + strip + 1]
            canvas, nad, used = IC.strip_canvas(fs, fr, motion)
            T, _ = IC.strip_template(canvas, a.factor, a.sigma, marg)
            shape = canvas[0][0].shape
            n_img[k] = len(used)
        else:
            gray, valid, nad = IC.load_drone(fr)
            dg, dv = IC.downsample(gray, valid, a.factor)
            Fd, md = IC.fields(dg, dv, a.sigma)
            T = IC.Template(Fd, md, marg)
            shape = gray.shape
        for j in range(N):
            if hz['count'][k, j] < 0:
                continue
            th = time.perf_counter()
            for dr in a.rot:                           # heading offsets (deg): per field the one with the best z
                sat, sv = S.sample(float(hz['head'][k, j]) + np.radians(dr), hz['t'][k, j, :2], nad, shape, IC.G0,
                                   margin_px=marg * a.factor)
                sg, svv = IC.downsample(sat, sv, a.factor)
                Fs, ms = IC.fields(sg, svv, a.sigma, erode=0)
                r = IC.correlate(T, Fs, ms, g, a.r_peak, a.r_ring)
                for i, f in enumerate(FIELDS):
                    if not np.isfinite(zval[k, j, i]) or r[f][1] > zval[k, j, i]:
                        peak[k, j, i], zval[k, j, i], dx[k, j, i], dy[k, j, i] = r[f]
            ms_h[k, j] = (time.perf_counter() - th) * 1e3
        ms_q[k] = (time.perf_counter() - tq) * 1e3
        if k % 20 == 0:
            print(f'{rid}: {k + 1}/{Qn} queries, {ms_q[k]:.0f} ms this query, {time.time() - t_all:.0f} s', flush=True)
    meta = dict(run=rid, hyp=os.path.abspath(a.hyp), N=N, factor=a.factor, gsd=g, sigma=a.sigma, margin_m=a.margin,
                r_peak=a.r_peak, r_ring=a.r_ring, fields=list(FIELDS), rot_deg=list(a.rot),
                image=(f'all images of the strip (k={strip}), joint correlation' if strip else
                       'the query image (strips: the middle image), img025 cache'),
                sat='google_sat zoom 19 tiles, georeference shift of sat_shift.json added', timing='under load',
                threads=a.threads, gpu_mb=0)
    import resource
    meta['host_peak_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out = f'{IC.OUT}/results/ic-scores-{rid[3:]}.npz'
    np.savez(out, frame=hz['frame'][:Qn], count=hz['count'][:Qn, :N], votes=hz['votes'][:Qn, :N],
             head=hz['head'][:Qn, :N], t=hz['t'][:Qn, :N], peak=peak, z=zval, dx=dx, dy=dy, ms_hyp=ms_h, ms_query=ms_q,
             n_img=n_img,
             meta=json.dumps(meta))
    print(f'{rid}: wrote {out}; median ms per hypothesis {np.nanmedian(ms_h):.1f}, per query {np.median(ms_q):.0f}',
          flush=True)


if __name__ == '__main__':
    sys.exit(main())
