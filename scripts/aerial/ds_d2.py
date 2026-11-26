"""D2 (agent "desc", ORACLE): descriptors sampled at the corners from dense feature maps; true pairs against chance
pairs. This script extracts and stores the pair descriptors; ``ds_d2_eval.py`` computes the selectivity.

Pairs (point sets h5k, h12k; flight-area map of the image-cache chunks):
- true: a drone corner and its nearest map corner within 2 m at the true pose (D1);
- chance: the same at K random poses per image (random heading psi, the query centroid on a random map corner at
  least 200 m from the true nadir point); seeds fixed by the frame, the same for every model.
Each pair carries the direction test (o4, 10 deg, under the true heading or psi) as a flag.

Query descriptor of a pair, by mode: 'exact' (the canvas of the true heading, or psi for chance), 'R4' / 'R8' /
'R12' / 'R24' (the canvas of the bank nearest to that heading; banks at 2 pi b / R), 'none' (the canvas of heading
0: the drone image as it is, no rotation handling). Map descriptor: the satellite chunk, north-up.

    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 \
        env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_d2.py --models sp25 dS50
Output: desc/d2/<model>_<pset>.npz.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

MODES = ('exact', 'R4', 'R8', 'R12', 'R24', 'none')
NB = 24


def mode_index(theta, exact_idx):
    """Canvas index per mode: banks 0..23 (15 deg), the exact canvas ``exact_idx``."""
    out = []
    for m in MODES:
        if m == 'exact':
            out.append(exact_idx)
        elif m == 'none':
            out.append(0)
        else:
            R = int(m[1:])
            b = int(round(theta / (2 * math.pi / R))) % R
            out.append(b * (NB // R))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['sp25'])
    ap.add_argument('--psets', nargs='+', default=['h5k', 'h12k'])
    ap.add_argument('--K', type=int, default=12)
    ap.add_argument('--max-chance', type=int, default=30000)
    ap.add_argument('--batch', type=int, default=6)
    ap.add_argument('--frames', type=int, default=0, help='first n tune frames only (test)')
    ap.add_argument('--map-raster', action='store_true', help='map descriptors from raster windows of the tiles '
                    '(1,024 px cores, 64 px margins; ds_lib.map_descriptors) instead of the image-cache chunks; '
                    'output name <model>r')
    a = ap.parse_args()
    import torch
    frames = D.tune_frames()
    if a.frames:
        frames = frames[:a.frames]
    R, t, head = D.truth(frames)
    # geometry: pairs and the random headings (fixed seeds)
    geo = {}
    for ps in a.psets:
        mx, mdir, mchunk = D.map_points(ps)
        tree = cKDTree(mx)
        T, C, PSI = [], [], []
        for k, fr in enumerate(frames):
            q, qd = D.drone_points(ps, int(fr))
            rng = np.random.default_rng(int(fr) + 104729)              # map positions (per point set)
            psi_all = np.random.default_rng(int(fr) + 7919).uniform(0, 2 * np.pi, a.K)   # headings (all sets)
            P = q @ R[k].T + t[k]
            dd, jj = tree.query(P, distance_upper_bound=2.0)
            for i in np.flatnonzero(np.isfinite(dd)):
                ok = bool(np.isfinite(qd[i]) and D.angdiff(qd[i] + head[k], mdir[jj[i]], np.pi / 2) <= np.radians(10))
                T.append((k, i, jj[i], dd[i], ok, -1))
            c = q.mean(0)
            psi_k = []
            for s in range(a.K):
                while True:
                    j = rng.integers(len(mx))
                    if np.hypot(*(mx[j] - t[k])) > 200.0:
                        break
                psi = float(psi_all[s])
                psi_k.append(psi)
                Rr = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
                Pr = (q - c) @ Rr.T + mx[j]
                dd, jj = tree.query(Pr, distance_upper_bound=2.0)
                for i in np.flatnonzero(np.isfinite(dd)):
                    ok = bool(np.isfinite(qd[i]) and D.angdiff(qd[i] + psi, mdir[jj[i]], np.pi / 2) <= np.radians(10))
                    C.append((k, i, jj[i], dd[i], ok, s))
            PSI.append(psi_k)
        T = np.array(T, dtype=np.float64).reshape(-1, 6)
        C = np.array(C, dtype=np.float64).reshape(-1, 6)
        if len(C) > a.max_chance:                       # a fixed subsample (same for every model)
            C = C[np.sort(np.random.default_rng(0).choice(len(C), a.max_chance, replace=False))]
        geo[ps] = dict(T=T, C=C, psi=np.array(PSI), mx=mx, mchunk=mchunk)
        print(f'{ps}: {len(T)} true pairs ({int(T[:, 4].sum())} with the direction), {len(C)} chance pairs '
              f'({int(C[:, 4].sum())})', flush=True)
    os.makedirs(f'{D.DESC}/d2', exist_ok=True)
    for model in a.models:
        kind, gsd = D.MODEL_GSD[model]
        t0 = time.time()
        dsc = D.Describer(kind)
        # map side: every chunk once, north-up (or raster windows)
        mdesc = {ps: np.zeros((len(geo[ps]['mx']), dsc.dim), np.float16) for ps in a.psets}
        if a.map_raster:
            ras = D.Rasterizer(gsd)
            for ps in a.psets:
                mdesc[ps] = D.map_descriptors(dsc, ras, geo[ps]['mx'])
        for cid in ([] if a.map_raster else np.unique(np.concatenate([geo[ps]['mchunk'] for ps in a.psets]))):
            img, origin = D.chunk_image(int(cid), gsd)
            H, W = img.shape[:2]
            Hp, Wp = (H + 55) // 56 * 56, (W + 55) // 56 * 56
            pad = np.zeros((Hp, Wp, 3), np.uint8)
            pad[:H, :W] = img
            f = dsc.dense(pad[None])
            for ps in a.psets:
                rows = np.flatnonzero(geo[ps]['mchunk'] == cid)
                if len(rows):
                    uv = D.chunk_pixels(geo[ps]['mx'][rows], origin, gsd)
                    mdesc[ps][rows] = dsc.sample(f, [uv], (Hp, Wp))[0].cpu().numpy().astype(np.float16)
        # query side: per frame the 24 banks, the true heading and the K random headings
        res = {ps: dict(tq=[], cq=[], fit_q=[]) for ps in a.psets}
        for k, fr in enumerate(frames):
            img, valid, nad = D.load_drone(int(fr))
            S = D.canvas_size(valid, nad, gsd)
            psi = geo[a.psets[0]]['psi'][k]
            angs = [2 * math.pi * b / NB for b in range(NB)] + [head[k]] + list(psi)
            cv = np.stack([D.rotated_canvas(img, valid, nad, th, gsd, S)[0] for th in angs])
            pts = {ps: D.drone_points(ps, int(fr))[0] for ps in a.psets}
            qdesc = {ps: np.zeros((len(angs), len(pts[ps]), dsc.dim), np.float16) for ps in a.psets}
            for b0 in range(0, len(angs), a.batch):
                f = dsc.dense(cv[b0:b0 + a.batch])
                for ps in a.psets:
                    uvs = [D.canvas_pixels(pts[ps], angs[b], gsd, S) for b in range(b0, min(len(angs), b0 + a.batch))]
                    smp = dsc.sample(f, uvs, (S, S))
                    for n, d in enumerate(smp):
                        qdesc[ps][b0 + n] = d.cpu().numpy().astype(np.float16)
                del f
            for ps in a.psets:
                g = geo[ps]
                if not np.allclose(g['psi'][k], psi):
                    raise RuntimeError('random headings differ between point sets')
                for which, P in (('tq', g['T']), ('cq', g['C'])):
                    rows = np.flatnonzero(P[:, 0] == k)
                    out = np.zeros((len(rows), len(MODES), dsc.dim), np.float16)
                    for n, r in enumerate(rows):
                        s = int(P[r, 5])
                        theta = head[k] if s < 0 else g['psi'][k][s]
                        ex = NB if s < 0 else NB + 1 + s
                        out[n] = qdesc[ps][mode_index(theta, ex), int(P[r, 1])]
                    res[ps][which].append(out)
                res[ps]['fit_q'].append(qdesc[ps][0])
            if k % 50 == 0:
                print(f'{model}: frame {k}/{len(frames)} {time.time() - t0:.0f} s', flush=True)
        for ps in a.psets:
            g = geo[ps]
            np.savez(f'{D.DESC}/d2/{model}{"r" if a.map_raster else ""}_{ps}.npz', modes=np.array(MODES), frames=frames,
                     T=g['T'], C=g['C'], psi=g['psi'],
                     tq=np.concatenate(res[ps]['tq']), tm=mdesc[ps][g['T'][:, 2].astype(int)],
                     cq=np.concatenate(res[ps]['cq']), cm=mdesc[ps][g['C'][:, 2].astype(int)],
                     fit_m=mdesc[ps], fit_q=np.concatenate(res[ps]['fit_q']))
        gp = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        print(f'{model}: done in {time.time() - t0:.0f} s, GPU peak {gp:.2f} GB', flush=True)
        del dsc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
