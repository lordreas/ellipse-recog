"""Night 2026-11-24 (agent "objects", M3 idea 1 of the lead): road-mask agreement as a verification score of existing
pose hypotheses (tune lists only). No points: the road network (ob_seg.py, model ``roads``) runs on the drone image
and on the satellite crop at each hypothesis place, and the two road-probability maps are correlated.

Crops as the image check cuts them (``aerial/imgcheck.SatSampler``: zoom-19 tiles of the larger map at the hypothesis
pose, the georeference shift added, the drone pixel grid at 0.25 m extended by a 16 m margin). Scores (fields)
at 0.5 m over all shifts up to 16 m: ``zncc`` = the masked zero-mean normalised correlation of the two road
probability maps (Padfield's form: mean and energy over the overlap of each shift); ``iou`` = the IoU of the two road
masks (probability >= 0.5). Per field: ``peak`` = the best value within 3 m, ``z`` = (peak - mean) / std of the
values at shifts of 6-16 m (as the gradient score of docs/sat_imgcheck.md). The crop road maps (0.5 m) are kept in
cache/obj/roadcheck/<run>/<frame>.npz, so a new score needs no network run.

Runs in data/work/envs/objects (torch, the road network) with the repository's ``src`` on the path (numpy and
OpenCV code only). Images stay on this machine; the network sees only the drone image and the crops at the places of
the given hypotheses (no extraction over the map).

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 data/work/envs/objects/.venv/bin/python -I \
        scripts/aerial/ob_roadcheck.py --hyp data/work/demos/aerial/results/pc-hyp1000-<run>.npz --N 100
Output: data/work/demos/aerial/results/ob-roadcheck-<run>-n<N>.npz (frame, peak, z, dx, dy (Q, N, 2: zncc, iou),
road share of the drone image, ms per hypothesis, meta).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src'))
import ob_seg  # noqa: E402

from ellipse_recog.aerial import imgcheck as IC  # noqa: E402


_TCACHE = {}


def xcorr(t, s, n):
    """c[i, j] = sum_x t(x) s(x + (i, j)) for the shifts 0..n-1 (template t at the top left of the search grid s).
    The FFT of a template is kept while the same array object is used (one query)."""
    key = (id(t), s.shape)
    if key not in _TCACHE:
        if len(_TCACHE) > 16:
            _TCACHE.clear()
        tp = np.zeros(s.shape, np.float64)
        tp[:t.shape[0], :t.shape[1]] = t
        _TCACHE[key] = (t, np.conj(np.fft.rfft2(tp)))
    return np.fft.irfft2(_TCACHE[key][1] * np.fft.rfft2(s), s=s.shape)[:n, :n]


_TEMPL = {}


def template(D, Md):
    """Template-side arrays of one drone image (the same objects for every hypothesis of a query)."""
    key = id(D)
    if key not in _TEMPL:
        _TEMPL.clear()
        Mf = Md.astype(np.float64)
        Dz = np.where(Md, D, 0.0).astype(np.float64)
        _TEMPL[key] = dict(src=D, Md=Mf, D=Dz, MdD=Mf * Dz, MdDD=Mf * Dz * Dz, A=(Dz >= 0.5) * Mf)
    return _TEMPL[key]


def scores(D, Md, S, Ms, m, gsd, r_peak, r_ring):
    """Masked zero-mean normalised correlation (Padfield) and the IoU of the road masks (probability >= 0.5) over the
    shifts up to m pixels. Returns dict name -> (peak within r_peak, z against the ring r_ring..m, dx, dy)."""
    n = 2 * m + 1
    T = template(D, Md)
    Md, D = T['Md'], T['D']
    Ms = Ms.astype(np.float64)
    S = np.where(Ms > 0, S, 0.0)
    cnt = xcorr(Md, Ms, n)
    sD, sS = xcorr(T['MdD'], Ms, n), xcorr(Md, S, n)
    sDD, sSS, sDS = xcorr(T['MdDD'], Ms, n), xcorr(Md, S * S, n), xcorr(T['MdD'], S, n)
    c = np.maximum(cnt, 1.0)
    num = sDS - sD * sS / c
    den = np.sqrt(np.maximum(sDD - sD * sD / c, 1e-9) * np.maximum(sSS - sS * sS / c, 1e-9))
    zn = np.where(cnt > 0.5 * Md.sum(), num / den, 0.0)
    A, B = T['A'], (S >= 0.5) * Ms
    inter = xcorr(A, B, n)
    nA = xcorr(A, Ms, n)                    # template road pixels where the crop is valid
    nB = xcorr(Md, B, n)
    iou = np.where(cnt > 0.5 * Md.sum(), inter / np.maximum(nA + nB - inter, 1.0), 0.0)
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1] * gsd
    rr = np.hypot(xx, yy)
    near, ring = rr <= r_peak + 1e-9, rr >= r_ring
    out = {}
    for k, v in (('zncc', zn), ('iou', iou)):
        cn = np.where(near, v, -np.inf)
        i = int(np.argmax(cn))
        pk = float(cn.flat[i])
        rv = v[ring]
        iy, ix = divmod(i, n)
        out[k] = (pk, (pk - float(rv.mean())) / max(float(rv.std()), 1e-9), float(xx[iy, ix]), float(yy[iy, ix]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hyp', required=True)
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--res', type=float, default=0.3)
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--factor', type=int, default=2)
    ap.add_argument('--margin', type=float, default=16.0)
    ap.add_argument('--r-peak', type=float, default=3.0)
    ap.add_argument('--r-ring', type=float, default=6.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seg', default='seg_roads_030', help='cached drone road probabilities (ob_seg.py)')
    a = ap.parse_args()
    import torch
    cv2.setNumThreads(3)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4.0 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    net = ob_seg.Net('roads', torch.device('cuda'))
    hz = np.load(a.hyp)
    Qn = len(hz['frame']) if not a.limit else min(a.limit, len(hz['frame']))
    N = min(a.N, hz['count'].shape[1])
    g = IC.G0 * a.factor
    marg = int(round(a.margin / g))
    S = IC.SatSampler()
    K = ('zncc', 'iou')
    peak = np.full((Qn, N, 2), np.nan, np.float32)
    zval = np.full((Qn, N, 2), np.nan, np.float32)
    dx = np.full((Qn, N, 2), np.nan, np.float32)
    dy = np.full((Qn, N, 2), np.nan, np.float32)
    b = os.path.basename(a.hyp)
    rid = b[len('pc-hyp1000-'):-4] if b.startswith('pc-hyp1000-') else b[len('pc-hyp-'):-4]
    cdir = f'{ob_seg.OBJ}/roadcheck/{rid}'
    os.makedirs(cdir, exist_ok=True)
    ms_h = np.full((Qn, N), np.nan, np.float32)
    road_share = np.zeros(Qn, np.float32)
    t0 = time.time()
    for k in range(Qn):
        fr = int(hz['frame'][k])
        gray, valid, nad = IC.load_drone(fr)
        z = np.load(f'{ob_seg.OBJ}/{a.seg}/drone/{fr:06d}.npz')
        pd_ = z['prob'][0].astype(np.float32) / 255.0
        road_share[k] = float((pd_[valid] >= 0.5).mean())
        dp, dv = IC.downsample(pd_, valid, a.factor)
        cpath = f'{cdir}/{fr:06d}.npz'
        saved = dict(np.load(cpath)) if os.path.exists(cpath) else None
        crops = np.zeros((N, dp.shape[0] + 2 * marg, dp.shape[1] + 2 * marg), np.uint8)
        cvals = np.zeros(crops.shape, bool)
        for j in range(N):
            if hz['count'][k, j] < 0:
                continue
            th = time.perf_counter()
            if saved is not None:
                sp, sv = saved['prob'][j].astype(np.float32) / 255.0, saved['valid'][j]
            else:
                crop, cv = S.sample(float(hz['head'][k, j]), hz['t'][k, j, :2], nad, gray.shape, IC.G0,
                                    margin_px=marg * a.factor, color=True)
                if cv.mean() < 0.2:
                    continue
                ps = ob_seg.segment(net, crop, cv, a.res, a.tile, batch=16)[0]
                sp, sv = IC.downsample(ps.astype(np.float32), cv, a.factor)
                crops[j, :sp.shape[0], :sp.shape[1]] = np.round(sp * 255).astype(np.uint8)
                cvals[j, :sv.shape[0], :sv.shape[1]] = sv
            r = scores(dp, dv, sp, sv, marg, g, a.r_peak, a.r_ring)
            for i_, key in enumerate(K):
                peak[k, j, i_], zval[k, j, i_], dx[k, j, i_], dy[k, j, i_] = r[key]
            ms_h[k, j] = (time.perf_counter() - th) * 1e3
        if saved is None:
            np.savez_compressed(cpath, prob=crops, valid=cvals)
        if k % 20 == 0:
            print(f'{k + 1}/{Qn} queries, {time.time() - t0:.0f} s, median ms per hypothesis {np.nanmedian(ms_h[k]):.1f}',
                  flush=True)
    meta = dict(fields=list(K), hyp=os.path.abspath(a.hyp), N=N, res=a.res, factor=a.factor, margin_m=a.margin, r_peak=a.r_peak,
                r_ring=a.r_ring, seg=a.seg, model='Rafael990/unet-roads', timing='under load',
                gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
    dst = f'{IC.OUT}/results/ob-roadcheck-{rid}-n{N}.npz'
    np.savez(dst, frame=hz['frame'][:Qn], peak=peak, z=zval, dx=dx, dy=dy, ms_hyp=ms_h, road_share=road_share,
             meta=json.dumps(meta))
    print(f'wrote {dst}; median ms per hypothesis {np.nanmedian(ms_h):.1f}', flush=True)


if __name__ == '__main__':
    main()
