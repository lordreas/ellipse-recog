"""Learned-retrieval baseline, B4: dense matching of the drone image against the satellite crop of a retrieved tile
(RoMa v2), a similarity fitted with RANSAC, the pose of the query. Runs in the existing RoMa environment (read-only,
no download; weights romav2.0.1.pt in data/work/models/torch). Licence: RoMa v2 code MIT, DINOv3 backbone under the
DINOv3 licence. No image leaves this machine.

    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 \
        /home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python -I scripts/aerial/lr_match.py \
        PAIRS.npz OUT.npz [--gpu-gb 6]

PAIRS.npz: frame (n,), head (n,) rad, t (n, 2) map frame (the tile centre and the heading hypothesis of the
retrieval). Image A = the levelled drone image at 0.25 m (cache img025), image B = the colour satellite crop on the
drone pixel grid at the hypothesis (``imgcheck.SatSampler``, same reader and calibration shift as the image check),
extended by ``MARGIN_M`` on every side. RoMa v2 setting ``base`` (640 x 640), bidirectional, 5,000 sampled matches
(as ``ic_roma_pairs.py``); matches with certainty >= 0.5 enter a RANSAC fit of a similarity (OpenCV
``estimateAffinePartial2D``, threshold ``TAU_PX`` = 8 px = 2 m, 5,000 iterations). Output per pair: inliers (and the
matches within 4 and 12 px of the fitted model), the pose of the query (nadir point, heading, scale) from the fit,
the number of confident matches, the mean certainty, the time of the crop (CPU, tiles decoded on demand), of match +
sample (GPU) and of the fit (CPU). Resumable: pairs
already in OUT.npz.part are skipped. No truth is read.
"""
import os
import sys
import time

os.environ.setdefault('TORCH_HOME', '/home/leonard/git/ellipse-recog/data/work/models/torch')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src'))

import math  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ellipse_recog.aerial import imgcheck as IC  # noqa: E402

G = 0.25
MARGIN_M = 32.0
TAU_PX = 8.0
CERT = 0.5
FIELDS = ('inl', 'inl4', 'inl12', 'te', 'tn', 'head', 'scale', 'n_conf', 'cert', 'ms_match', 'ms_fit', 'ms_crop')


def pose_from_fit(A, b, head, t, nad, M):
    """Drone pixel u -> crop pixel A u + b -> map p = R(head) G J (A u + b - M - nad) + t. Returns (t*, head*, s)."""
    c, s = math.cos(head), math.sin(head)
    R = np.array([[c, -s], [s, c]])
    J = np.diag([1.0, -1.0])

    def p(u):
        return R @ (G * (J @ (A @ u + b - M - nad))) + t
    p0, p1 = p(nad), p(nad + np.array([1.0, 0.0]))
    d = p1 - p0
    return p0, math.atan2(d[1], d[0]), float(np.hypot(*d) / G)


def fit(ka, kb, c, head, t, nad, M):
    ok = c >= CERT
    out = dict(inl=0, inl4=0, inl12=0, te=np.nan, tn=np.nan, head=np.nan, scale=np.nan, n_conf=int(ok.sum()),
               cert=float(c.mean()) if len(c) else 0.0)
    if ok.sum() < 3:
        return out
    a, b = ka[ok].astype(np.float64), kb[ok].astype(np.float64)
    T, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=TAU_PX, maxIters=5000,
                                         confidence=0.999, refineIters=10)
    if T is None:
        return out
    r = np.hypot(*(a @ T[:, :2].T + T[:, 2] - b).T)
    p, h, s = pose_from_fit(T[:, :2], T[:, 2], head, t, nad, M)
    out.update(inl=int((r <= TAU_PX).sum()), inl4=int((r <= 4).sum()), inl12=int((r <= 12).sum()), te=p[0], tn=p[1],
               head=h, scale=s)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs')
    ap.add_argument('out')
    ap.add_argument('--gpu-gb', type=float, default=6.0)
    ap.add_argument('--n-sample', type=int, default=5000)
    ap.add_argument('--max-min', type=float, default=25.0, help='save and exit with code 3 after this many minutes '
                    '(shared GPU jobs stay short; the caller runs it again)')
    a = ap.parse_args()
    t_start = time.time()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / total))
    P = np.load(a.pairs)
    n = len(P['frame'])
    part = a.out + '.part.npz'
    res = {k: np.full(n, np.nan) for k in FIELDS}
    done = np.zeros(n, bool)
    if os.path.exists(part):
        z = np.load(part)
        for k in FIELDS:
            if k in z.files:
                res[k] = z[k]
        done = z['done']
    from romav2 import RoMaV2
    model = RoMaV2()
    model.apply_setting('base')
    model.bidirectional = True
    S = IC.SatSampler()
    marg = int(round(MARGIN_M / G))
    order = np.argsort(P['frame'], kind='stable')                # one drone image at a time
    cur, img = None, None
    t_last = time.time()
    k_done = 0
    torch.cuda.reset_peak_memory_stats()
    for i in order:
        if done[i]:
            continue
        f = int(P['frame'][i])
        if f != cur:
            img = cv2.imread(f'{IC.IMG}/{f:06d}.png', cv2.IMREAD_COLOR)[..., ::-1].copy()
            nad = np.asarray(np.load(f'{IC.IMG}/{f:06d}.npz')['nadir'], float)
            cur = f
        head, t = float(P['head'][i]), np.asarray(P['t'][i], float)
        tc = time.perf_counter()
        sat, _ = S.sample(head, t, nad, img.shape[:2], G, margin_px=marg, color=True)
        sat = sat[..., ::-1].copy()
        ms_crop = (time.perf_counter() - tc) * 1e3
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            preds = model.match(img, sat)
            matches, cert, _, _ = model.sample(preds, a.n_sample)
            ka, kb = model.to_pixel_coordinates(matches, img.shape[0], img.shape[1], sat.shape[0], sat.shape[1])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        r = fit(ka.float().cpu().numpy(), kb.float().cpu().numpy(), cert.float().cpu().numpy().reshape(-1), head, t,
                nad, marg)
        r['ms_fit'] = (time.perf_counter() - t1) * 1e3
        r['ms_match'] = ms
        r['ms_crop'] = ms_crop
        for k in FIELDS:
            res[k][i] = r[k]
        done[i] = True
        k_done += 1
        if time.time() - t_last > 120:
            np.savez(part, done=done, **res)
            t_last = time.time()
            print(f'{int(done.sum())} of {n} pairs, last {ms:.0f} ms match, inliers {r["inl"]}', flush=True)
        if time.time() - t_start > 60 * a.max_min and not done.all():
            np.savez(part, done=done, **res)
            print(f'time limit: {int(done.sum())} of {n} pairs saved', flush=True)
            sys.exit(3)
    np.savez(a.out, done=done, gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, margin_m=MARGIN_M,
             tau_px=TAU_PX, **res)
    if os.path.exists(part):
        os.remove(part)
    print(f'done: {k_done} new pairs, median match {np.nanmedian(res["ms_match"]):.0f} ms, GPU peak '
          f'{torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB', flush=True)


if __name__ == '__main__':
    main()
