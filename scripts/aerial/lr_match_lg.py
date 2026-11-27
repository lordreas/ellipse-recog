"""Learned-retrieval baseline, B4 with a sparse learned matcher: SuperPoint + LightGlue (``lightglue`` package of the
project environment, weights cached in data/work/models/torch). Same pairs, crops, fit and output fields as
``lr_match.py`` (RoMa); output file names lg_<name>.npz in the pair store.

    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 \
        env -u PYTHONPATH uv run python scripts/aerial/lr_match_lg.py PAIRS.npz OUT.npz [--nrot 8]

SuperPoint is not invariant to rotation and the heading of the retrieval is often wrong (section 3 of the report),
so the drone image is described at ``--nrot`` rotations about its centre (every 360 / nrot deg; keypoints mapped back
to the unrotated image); LightGlue matches the crop against every rotation and the rotation with the most matches is
kept. At most 2,048 keypoints per image. The matches enter the RANSAC similarity of ``lr_match.fit`` (all matches,
certainty set to 1). No truth is read.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402,F401  (sets TORCH_HOME)
from lr_match import FIELDS, G, MARGIN_M, fit  # noqa: E402

from ellipse_recog.aerial import imgcheck as IC  # noqa: E402


def rotated(img, ang_deg):
    """Image rotated by ang about its centre on an expanded canvas, and the 2x3 map rotated -> original pixels."""
    h, w = img.shape[:2]
    Mf = cv2.getRotationMatrix2D((w / 2, h / 2), ang_deg, 1.0)
    c, s = abs(Mf[0, 0]), abs(Mf[0, 1])
    W, H = int(h * s + w * c) + 1, int(h * c + w * s) + 1
    Mf[0, 2] += W / 2 - w / 2
    Mf[1, 2] += H / 2 - h / 2
    out = cv2.warpAffine(img, Mf, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    return out, cv2.invertAffineTransform(Mf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs')
    ap.add_argument('out')
    ap.add_argument('--nrot', type=int, default=8)
    ap.add_argument('--max-kp', type=int, default=2048)
    ap.add_argument('--gpu-gb', type=float, default=3.0)
    ap.add_argument('--max-min', type=float, default=25.0, help='save and exit with code 3 after this many minutes')
    a = ap.parse_args()
    t_start = time.time()
    import torch
    from lightglue import LightGlue, SuperPoint
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / total))
    torch.set_num_threads(2)
    ext = SuperPoint(max_num_keypoints=a.max_kp).eval().cuda()
    lg = LightGlue(features='superpoint').eval().cuda()
    P = np.load(a.pairs)
    n = len(P['frame'])
    res = {k: np.full(n, np.nan) for k in FIELDS}
    res['rot_best'] = np.full(n, np.nan)
    res['n_match'] = np.full(n, np.nan)
    done = np.zeros(n, bool)
    part = a.out + '.part.npz'
    if os.path.exists(part):
        z = np.load(part)
        for k in res:
            if k in z.files:
                res[k] = z[k]
        done = z['done']
    S = IC.SatSampler(area=L.AREA)                     # AMtown unless lr_common.set_area chose another map
    marg = int(round(MARGIN_M / G))

    def feats(gray):
        x = torch.from_numpy(gray).float().div(255)[None, None].cuda()
        with torch.inference_mode():
            return ext.extract(x, resize=None)          # native 0.25 m (the default would resize to 1,024 px)

    order = np.argsort(P['frame'], kind='stable')
    cur = None
    qf = []
    torch.cuda.reset_peak_memory_stats()
    t_last = time.time()
    for i in order:
        if done[i]:
            continue
        f = int(P['frame'][i])
        if f != cur:
            img = cv2.imread(f'{IC.IMG}/{f:06d}.png', cv2.IMREAD_GRAYSCALE)
            nad = np.asarray(np.load(f'{IC.IMG}/{f:06d}.npz')['nadir'], float)
            qf = []
            for r in range(a.nrot):
                im_r, Minv = rotated(img, 360.0 * r / a.nrot)
                qf.append((feats(im_r), Minv))
            cur = f
        head, t = float(P['head'][i]), np.asarray(P['t'][i], float)
        tc = time.perf_counter()
        sat, _ = S.sample(head, t, nad, img.shape[:2], G, margin_px=marg)
        sat = np.clip(sat, 0, 255).astype(np.uint8)
        ms_crop = (time.perf_counter() - tc) * 1e3
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fb = feats(sat)
        best = (-1, None, None, None)
        with torch.inference_mode():
            for r, (fa, Minv) in enumerate(qf):
                m = lg({'image0': fa, 'image1': fb})['matches'][0]
                if len(m) > best[0]:
                    best = (len(m), r, (fa, Minv), m)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        nm, r, (fa, Minv), m = best
        m = m.cpu().numpy()
        ka = fa['keypoints'][0].cpu().numpy()[m[:, 0]]
        ka = ka @ Minv[:, :2].T + Minv[:, 2]                     # rotated -> original drone pixels
        kb = fb['keypoints'][0].cpu().numpy()[m[:, 1]]
        t1 = time.perf_counter()
        out = fit(ka, kb, np.ones(len(ka)), head, t, nad, marg)
        out['ms_fit'] = (time.perf_counter() - t1) * 1e3
        out['ms_match'] = ms
        out['ms_crop'] = ms_crop
        for k in FIELDS:
            res[k][i] = out[k]
        res['rot_best'][i] = r * 360.0 / a.nrot
        res['n_match'][i] = nm
        done[i] = True
        if time.time() - t_last > 120:
            np.savez(part, done=done, **res)
            t_last = time.time()
            print(f'{int(done.sum())} of {n} pairs, last {ms:.0f} ms, inliers {out["inl"]}', flush=True)
        if time.time() - t_start > 60 * a.max_min and not done.all():
            np.savez(part, done=done, **res)
            print(f'time limit: {int(done.sum())} of {n} pairs saved', flush=True)
            sys.exit(3)
    np.savez(a.out, done=done, gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, margin_m=MARGIN_M,
             nrot=a.nrot, **res)
    if os.path.exists(part):
        os.remove(part)
    print(f'done: {n} pairs, median {np.nanmedian(res["ms_match"]):.0f} ms per pair (SuperPoint of the crop + '
          f'{a.nrot} LightGlue matches), GPU peak {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB', flush=True)


if __name__ == '__main__':
    main()
