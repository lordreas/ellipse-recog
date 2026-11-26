"""D1 point sets (agent "desc"): Harris corners at 30,000 and 100,000 per km2 (the function of the cached 5k / 12k
sets with a smaller NMS radius, o4 direction, window 4 m) and SuperPoint key points at 5,000 / 12,000 per km2 (radius
NMS 3 m / 1.5 m, strongest first; comparison only), on the tune drone images and the flight-area satellite chunks of
the image cache. Format of cache/det (drone: q in metres at the assumed 80 m; satellite: ENU of the chunk core).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_points.py --harris
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 \
        env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_points.py --sp
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

HARRIS = {'harris05_d30k_ow4': dict(nms_m=1.0, density=30000.0), 'harris05_d100k_ow4': dict(nms_m=0.5, density=100000.0)}
SPSETS = {'sp025_d5k': dict(nms_m=3.0, density=5000.0), 'sp025_d12k': dict(nms_m=1.5, density=12000.0)}


def _save_drone(name, fr, xy, score, m, extra):
    g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
    q = np.c_[xy[:, 0] - nad[0], -(xy[:, 1] - nad[1])] * g * (80.0 / h)
    n = len(q)
    np.savez(f'{D.DESC}/det/drone/{name}/{fr:06d}.npz', q=q, score=score, kind=np.zeros(n, int),
             dir1=extra.get('o4', np.full(n, np.nan)), dir2=np.full(n, np.nan), size=np.zeros(n), height=80.0, **extra)


def _save_sat(name, cid, xy, score, m, extra):
    g = float(m['gsd'])
    we0, wn0, we1, wn1 = m['window']
    en = np.c_[we0 + (xy[:, 0] + 0.5) * g, wn1 - (xy[:, 1] + 0.5) * g]
    e0, n0, e1, n1 = m['core']
    ok = (en[:, 0] >= e0) & (en[:, 0] < e1) & (en[:, 1] >= n0) & (en[:, 1] < n1)
    ex = {k: v[ok] for k, v in extra.items()}
    n = int(ok.sum())
    np.savez(f'{D.DESC}/det/sat_z19/{name}/{cid:06d}.npz', x=en[ok], score=score[ok], kind=np.zeros(n, int),
             dir1=ex.get('o4', np.full(n, np.nan)), dir2=np.full(n, np.nan), size=np.zeros(n), **ex)


def _harris(args):
    name, kind, png = args
    from ellipse_recog.aerial.detectors import corners
    cv2.setNumThreads(1)
    img, m = cv2.imread(png), np.load(png[:-4] + '.npz')
    r = corners(img, m['valid'], float(m['gsd']), 'harris', 0.5, orient='o4', owin_m=4.0, **HARRIS[name])
    extra = {'o4': r['o4']}
    i = int(os.path.basename(png)[:6])
    (_save_drone if kind == 'drone' else _save_sat)(name, i, r['xy'], r['score'], m, extra)
    return len(r['xy'])


def harris(workers):
    frames = set(D.tune_frames().tolist())
    jobs = []
    for name in HARRIS:
        for kind in ('drone', 'sat_z19'):
            os.makedirs(f'{D.DESC}/det/{kind}/{name}', exist_ok=True)
        jobs += [(name, 'drone', p) for p in sorted(glob.glob(f'{D.IMG}/drone/*.png'))
                 if int(os.path.basename(p)[:6]) in frames]
        jobs += [(name, 'sat_z19', p) for p in sorted(glob.glob(f'{D.IMG}/sat_z19/*.png'))]
    with ProcessPoolExecutor(workers) as ex:
        n = list(ex.map(_harris, jobs, chunksize=4))
    print('harris points', sum(n), flush=True)


def superpoint():
    """SuperPoint key points at 0.25 m (detection only), inside the valid area minus 3 m, radius NMS, the strongest
    ``density`` per km2 (the selection of kp_learned.py)."""
    import torch
    from lightglue import SuperPoint
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from kp_learned import select
    m = SuperPoint(max_num_keypoints=None, detection_threshold=0.0, nms_radius=2).eval().cuda()
    frames = set(D.tune_frames().tolist())
    pngs = [('drone', p) for p in sorted(glob.glob(f'{D.IMG}/drone/*.png')) if int(os.path.basename(p)[:6]) in frames]
    pngs += [('sat_z19', p) for p in sorted(glob.glob(f'{D.IMG}/sat_z19/*.png'))]
    for name in SPSETS:
        for kind in ('drone', 'sat_z19'):
            os.makedirs(f'{D.DESC}/det/{kind}/{name}', exist_ok=True)
    for kind, png in pngs:
        img, mm = cv2.imread(png), np.load(png[:-4] + '.npz')
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        H, W = g.shape
        Hp, Wp = (H + 7) // 8 * 8, (W + 7) // 8 * 8
        gp = np.zeros((Hp, Wp), np.float32)
        gp[:H, :W] = g
        with torch.inference_mode():
            r = m({'image': torch.from_numpy(gp)[None, None].cuda()})
        xy = r['keypoints'][0].cpu().numpy().astype(np.float64)
        s = r['keypoint_scores'][0].cpu().numpy().astype(np.float64)
        inside = (xy[:, 0] < W) & (xy[:, 1] < H)
        xy, s = xy[inside], s[inside]
        i = int(os.path.basename(png)[:6])
        for name, kw in SPSETS.items():
            keep, xy2, s2 = select(xy, s, mm['valid'], float(mm['gsd']), kw['nms_m'], kw['density'])
            from ellipse_recog.aerial.detectors import orientations
            o = orientations(img, xy2[keep], float(mm['gsd']), 0.5, 4.0)['o4']
            (_save_drone if kind == 'drone' else _save_sat)(name, i, xy2[keep], s2[keep], mm, {'o4': o})
    print('superpoint done', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--harris', action='store_true')
    ap.add_argument('--sp', action='store_true')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.harris:
        harris(a.workers)
    if a.sp:
        superpoint()
