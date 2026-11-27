"""Round 3, S1 (agent "desc", docs/sat_desc.md section 10): ORACLE evidence per image against the corner density.

For one flight: Harris corners (the settings of ``harris05_d12k_ow4``: scale 0.5 m, o4 edge direction, window 4 m) at
12,000 / 30,000 / 60,000 / 100,000 per km2 (radius NMS 1.5 / 1.0 / 0.7 / 0.5 m) and SuperPoint key points at the same
densities and radii (detection on the 0.5 m raster, network NMS 1 pixel, the strongest per km2; o4 direction of the
same structure tensor), on the map (zoom-19 tiles rastered at 0.25 m for Harris as the map front-end, at 0.5 m for
SuperPoint) around the flight and on every query image (Harris on the levelled 0.25 m image as the flight cache;
SuperPoint on the 0.5 m canvas of heading 0, which is the image itself). Each point gets the 8-byte binary code
(64 sign bits of the PCA of the SuperPoint descriptor at 0.5 m, ``ds_size.transform(.., 'bin64')``; query: the bank
of 12 nearest the heading of the pose).

Per query and point set: repeated = query points with the nearest map point within 2 m at the true pose and the
direction within 10 deg; the same with the code at or above the thresholds of 1/8 and 1/64 of the AMtown01 chance
pairs (``desc/size/thr.json``); chance = the mean of the same counts at 10 random poses (random heading, the query
centroid at a random place 200-1,000 m from the true place).

    gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r3_density.py \
        --seq AMvalley01
Output: desc/r3/map_<seq>.npz (map points and codes of the window), results/ds-r3-density-<seq>.csv (per query).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_size as SZ  # noqa: E402

DENS = {12000: 1.5, 30000: 1.0, 60000: 0.7, 100000: 0.5}
SETS = [f'h{d // 1000}k' for d in DENS] + [f'sp{d // 1000}k' for d in DENS]
DETNAME = {**{f'h{d // 1000}k': f'harris05_d{d // 1000}k_ow4' for d in DENS},
           **{f'sp{d // 1000}k': f'sp05_d{d // 1000}k_ow4' for d in DENS}}
CORE, MARGIN = 512.0, 32.0
REACH, R_IN = 1000.0, 200.0
TOL = math.radians(10.0)
R3 = f'{D.DESC}/r3'
_RAS = {}


def hkw(dens):
    from ellipse_recog.aerial.detectors import DETECTORS
    kw = dict(DETECTORS['harris05_d12k_ow4'][1])
    kw.update(nms_m=DENS[dens], density=float(dens))
    return kw


def ras(g):
    if g not in _RAS:
        _RAS[g] = D.Rasterizer(g)
    return _RAS[g]


def _harris_block(b):
    """Harris points of the core (ce0, cn0) at every density: {set: (x, dir)}."""
    from ellipse_recog.aerial.detectors import corners
    cv2.setNumThreads(1)
    ce0, cn0 = b
    g = 0.25
    W = int(round((CORE + 2 * MARGIN) / g))
    e0, n1 = ce0 - MARGIN, cn0 + CORE + MARGIN
    img, valid = ras(g).raster(e0, n1, W, W)
    bgr = np.ascontiguousarray(img[..., ::-1])
    out = {}
    for dens in DENS:
        r = corners(bgr, valid, g, **hkw(dens))
        x = np.c_[e0 + (r['xy'][:, 0] + 0.5) * g, n1 - (r['xy'][:, 1] + 0.5) * g]
        ok = (x[:, 0] >= ce0) & (x[:, 0] < ce0 + CORE) & (x[:, 1] >= cn0) & (x[:, 1] < cn0 + CORE)
        out[f'h{dens // 1000}k'] = (x[ok], r['dir1'][ok])
    return out


class SP:
    """SuperPoint key points (radius NMS and density as ``kp_learned.select``) and bin64 codes."""

    def __init__(self):
        import torch
        from lightglue import SuperPoint
        self.torch = torch
        self.dsc = D.Describer('sp')
        self.kp = SuperPoint(max_num_keypoints=None, detection_threshold=0.0, nms_radius=1).eval().cuda()

    def points(self, rgb, valid, g):
        from ellipse_recog.aerial.detectors import orientations
        from kp_learned import select
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        with self.torch.inference_mode():
            r = self.kp({'image': self.torch.from_numpy(gray)[None, None].cuda()})
        xy = r['keypoints'][0].cpu().numpy().astype(np.float64)
        s = r['keypoint_scores'][0].cpu().numpy().astype(np.float64)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        out = {}
        for dens, nms in DENS.items():
            keep, xy2, _ = select(xy, s, valid, g, nms, float(dens))
            p = xy2[keep]
            out[f'sp{dens // 1000}k'] = (p, orientations(bgr, p, g, 0.5, 4.0)['o4'])
        return out

    def codes(self, f, uv_list, size):
        d = self.dsc.sample(f, uv_list, size)
        return [np.packbits(SZ.transform(x.cpu().numpy(), 'bin64') > 0, axis=1) for x in d]


def build_map(seq, sp, workers):
    p = f'{R3}/map_{seq.name}.npz'
    if os.path.exists(p):
        z = np.load(p)
        return {s: (z[f'{s}_x'], z[f'{s}_d'], z[f'{s}_c']) for s in SETS}
    cen = np.array([seq.truth(int(f))[1][:2] for f in seq.frames])
    lo = np.floor((cen.min(0) - REACH - 100.0) / CORE) * CORE
    hi = np.ceil((cen.max(0) + REACH + 100.0) / CORE) * CORE
    blocks = [(e, n) for e in np.arange(lo[0], hi[0], CORE) for n in np.arange(lo[1], hi[1], CORE)]
    print(f'{seq.name}: map window {(hi - lo) / 1000} km, {len(blocks)} blocks', flush=True)
    acc = {s: ([], [], []) for s in SETS}
    g = 0.5
    W = int(math.ceil((CORE + 2 * MARGIN) / g / 56) * 56)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, (b, hres) in enumerate(zip(blocks, ex.map(_harris_block, blocks))):
            ce0, cn0 = b
            e0, n1 = ce0 - MARGIN, cn0 + CORE + MARGIN
            img, valid = ras(g).raster(e0, n1, W, W)
            res = dict(hres)
            for s, (xy, d) in sp.points(img, valid, g).items():
                x = np.c_[e0 + (xy[:, 0] + 0.5) * g, n1 - (xy[:, 1] + 0.5) * g]
                ok = (x[:, 0] >= ce0) & (x[:, 0] < ce0 + CORE) & (x[:, 1] >= cn0) & (x[:, 1] < cn0 + CORE)
                res[s] = (x[ok], d[ok])
            f = sp.dsc.dense(img[None])
            names = list(res)
            cs = [sp.codes(f, [np.c_[(res[s][0][:, 0] - e0) / g - 0.5, (n1 - res[s][0][:, 1]) / g - 0.5]],
                           (W, W))[0] for s in names]
            for s, c in zip(names, cs):
                acc[s][0].append(res[s][0]); acc[s][1].append(res[s][1]); acc[s][2].append(c)
            if k % 20 == 0:
                print(f'  block {k}/{len(blocks)} {time.time() - t0:.0f} s', flush=True)
    out = {s: tuple(np.concatenate(v) for v in acc[s]) for s in SETS}
    os.makedirs(R3, exist_ok=True)
    np.savez(p, **{f'{s}_{k}': v for s in SETS for k, v in zip('xdc', out[s])},
             area_km2=float(np.prod(hi - lo) / 1e6))
    print(f'{seq.name}: map points ' + ', '.join(f'{s} {len(out[s][0])}' for s in SETS) +
          f'; {time.time() - t0:.0f} s', flush=True)
    return out


def query_points(seq, sp, f):
    """{set: (q metres at the true height, direction, codes (12, n, 8))} of one query."""
    from ellipse_recog.aerial.detectors import corners
    bgr = cv2.imread(f'{seq.img}/{int(f):06d}.png', cv2.IMREAD_COLOR)
    z = np.load(f'{seq.img}/{int(f):06d}.npz')
    valid, nad, g0 = z['valid'].astype(bool), np.asarray(z['nadir'], float), float(z['gsd'])
    scale = seq.agl(f) / float(z['height'])
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    pts = {}
    for dens in DENS:
        r = corners(bgr, valid, g0, **hkw(dens))
        pts[f'h{dens // 1000}k'] = (np.c_[r['xy'][:, 0] - nad[0], -(r['xy'][:, 1] - nad[1])] * g0, r['dir1'])
    S = D.canvas_size(valid, nad, 0.5)
    angs = [2 * math.pi * b / 12 for b in range(12)]
    cans = [D.rotated_canvas(rgb, valid, nad, th, 0.5, S) for th in angs]
    for s, (xy, d) in sp.points(cans[0][0], cans[0][1], 0.5).items():
        pts[s] = (np.c_[(xy[:, 0] + 0.5 - S / 2) * 0.5, -(xy[:, 1] + 0.5 - S / 2) * 0.5], d)
    for s in SETS:                     # the query points for the vote (S2), format of the flight caches (q at 80 m)
        dd = f'{DV.DSDEV}/{seq.name}/det/{DETNAME[s]}'
        os.makedirs(dd, exist_ok=True)
        if not os.path.exists(f'{dd}/{int(f):06d}.npz'):
            np.savez(f'{dd}/{int(f):06d}.npz', q=pts[s][0] * 80.0 / float(z['height']), dir1=pts[s][1], height=80.0)
    codes = {s: [] for s in SETS}
    for b0 in range(0, 12, 4):
        fm = sp.dsc.dense(np.stack([c[0] for c in cans[b0:b0 + 4]]))
        for s in SETS:
            cs = sp.codes(fm, [D.canvas_pixels(pts[s][0], th, 0.5, S) for th in angs[b0:b0 + 4]], (S, S))
            codes[s] += cs
        del fm
    return {s: (pts[s][0] * scale, pts[s][1], np.stack(codes[s])) for s in SETS}


POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)


def cos64(a, b):
    return 1.0 - 2.0 * POP[a ^ b].sum(1) / 64.0


def counts(P, qd, rot, qc, tree, md, mc, t8, t64):
    dd, jj = tree.query(P, distance_upper_bound=2.0)
    qi = np.flatnonzero(np.isfinite(dd))
    mj = jj[qi]
    ok = np.isfinite(qd[qi]) & np.isfinite(md[mj])
    ok[ok] = D.angdiff(qd[qi][ok] + rot, md[mj][ok], np.pi / 2) <= TOL
    qi, mj = qi[ok], mj[ok]
    b = int(np.floor(rot / (2 * np.pi / 12) + 0.5)) % 12
    c = cos64(qc[b][qi], mc[mj])
    return len(qi), int((c >= t8).sum()), int((c >= t64).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--samples', type=int, default=10)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    seq = DV.make_seq(a.seq)
    seq.name = a.seq
    thr = json.load(open(f'{SZ.SIZE}/thr.json'))['bin64']
    t8, t64 = thr['thr8'], thr['thr64']
    sp = SP()
    M = build_map(seq, sp, a.workers)
    trees = {s: cKDTree(M[s][0]) for s in SETS}
    rows = []
    QC = {s: {} for s in SETS}
    t0 = time.time()
    for k, f in enumerate(seq.frames):
        R, t, _ = seq.truth(int(f))
        R, t = R[:2, :2], t[:2]
        h = DV.heading(R)
        Q = query_points(seq, sp, f)
        rng = np.random.default_rng(int(f) + 31337)
        poses = []
        for _ in range(a.samples):
            poses.append((rng.uniform(0, 2 * np.pi), rng.uniform(R_IN, REACH), rng.uniform(0, 2 * np.pi)))
        row = dict(frame=int(f), agl=seq.agl(f))
        for s in SETS:
            q, qd, qc = Q[s]
            QC[s][f'f{int(f)}'] = qc
            mx, md, mc = M[s]
            row[f'n_{s}'] = len(q)
            r = counts(q @ R.T + t, qd, h, qc, trees[s], md, mc, t8, t64)
            row.update({f'rep_{s}': r[0], f'rep8_{s}': r[1], f'rep64_{s}': r[2]})
            ch = []
            c = q.mean(0) if len(q) else np.zeros(2)
            for psi, rad, ang in poses:
                Rr = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
                ch.append(counts((q - c) @ Rr.T + t + rad * np.array([np.cos(ang), np.sin(ang)]), qd, psi, qc,
                                 trees[s], md, mc, t8, t64))
            ch = np.mean(ch, 0)
            row.update({f'chance_{s}': ch[0], f'chance8_{s}': ch[1], f'chance64_{s}': ch[2]})
        rows.append(row)
        if k % 50 == 0:
            print(f'  query {k}/{len(seq.frames)} {time.time() - t0:.0f} s', flush=True)
    for s in SETS[1:]:                 # query codes of the 12 banks (packed bin64) for the vote (S2); not for the
        np.savez(f'{DV.DSDEV}/{a.seq}/qbin64_{DETNAME[s]}.npz', **QC[s])  # 12k set: the vote uses the frozen points of the flight caches
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-r3-density-{a.seq}.csv', index=False)
    print(f'{a.seq}: {len(df)} queries, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
