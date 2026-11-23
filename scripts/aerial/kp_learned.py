"""Package B (night 2026-11-23): learned key-point DETECTORS (no descriptors used) on the drone images and the
satellite chunks of the image cache, at the same ground resolution, in the format of det_run.py, so that the
landmark study (diag.py, dir_study.py) and the engine read them as 'det' variants.

Runs in the separate environment data/work/envs/kpts (torch, kornia 0.9.2; weights downloaded by kornia from the
projects' public releases: DeDoDe and DeDoDe v2 (MIT), DISK (Apache-2.0), ALIKED (BSD-3-Clause), XFeat (Apache-2.0)).
Standalone (no ellipse_recog import). Every image stays on this machine.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 data/work/envs/kpts/.venv/bin/python -I \
        scripts/aerial/kp_learned.py --det dedode2 --res 0.5 [--density 5000] [--zoom 19]
Output: cache/det/drone/<name>/<frame>.npz (q in metres at the assumed 80 m), cache/det/sat_z<z>/<name>/<chunk>.npz
(ENU, chunk core), name = <det>_<res*100>[_d<density>]; timing in cache/det/timing_learned.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial'
IMG = f'{OUT}/cache/img025'
DET = f'{OUT}/cache/det'


def radius_nms(xy, score, r):
    """Greedy radius NMS (strongest first), as aerial/landmarks.radius_nms."""
    order = np.argsort(-score, kind='stable')
    tree = cKDTree(xy)
    taken = np.zeros(len(xy), bool)
    keep = []
    for i in order:
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point(xy[i], r)] = True
    return np.array(keep, int)


class Detector:
    def __init__(self, name: str, dev):
        import kornia.feature as KF
        self.name, self.dev = name, dev
        if name in ('dedode', 'dedode2'):
            self.m = KF.DeDoDe.from_pretrained(detector_weights='L-upright' if name == 'dedode' else 'L-C4-v2',
                                               descriptor_weights='B-upright').to(dev).eval()
        elif name == 'aliked':
            self.m = KF.ALIKED.from_pretrained('aliked-n16', max_num_keypoints=4096, detection_threshold=0.0,
                                               nms_radius=2, device=dev).eval()
        elif name == 'disk':
            self.m = KF.DISK.from_pretrained('depth', device=dev).eval()
        elif name == 'xfeat':
            self.m = KF.XFeat.from_pretrained(top_k=4096, detection_threshold=0.0).to(dev).eval()
        else:
            raise ValueError(name)

    @torch.inference_mode()
    def __call__(self, img_bgr):
        """(xy (N, 2) pixels, score (N,)) of one image."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(self.dev)
        H, W = rgb.shape[:2]
        if self.name in ('dedode', 'dedode2'):
            kp, sc = self.m.detect(t, n=4096)                   # normalised coordinates in [-1, 1]
            xy, s = kp[0].float().cpu().numpy(), sc[0].float().cpu().numpy()
            xy = (xy + 1) / 2 * np.array([W, H]) - 0.5
        elif self.name == 'aliked':
            f = self.m(t)[0]
            xy = f.keypoints.cpu().numpy()
            if xy.size and np.abs(xy).max() <= 1.0 + 1e-6:          # normalised to [-1, 1]
                xy = (xy + 1) / 2 * np.array([W - 1, H - 1])
            s = f.keypoint_scores.cpu().numpy()
        elif self.name == 'disk':
            f = self.m(t, n=4096, window_size=5, score_threshold=0.0, pad_if_not_divisible=True)[0]
            xy, s = f.keypoints.cpu().numpy(), f.detection_scores.cpu().numpy()
        else:
            out = self.m.detectAndCompute(t, top_k=4096)[0]
            xy, s = out['keypoints'].cpu().numpy(), out['scores'].cpu().numpy()
        return xy.reshape(-1, 2).astype(np.float64), s.reshape(-1).astype(np.float64)


def select(xy, s, valid, gsd, nms_m, density, border_m=3.0):
    """Inside the valid area (border_m from its edge), radius NMS nms_m, the strongest density per km2."""
    b = max(1, int(round(border_m / gsd)))
    inner = cv2.erode(valid.astype(np.uint8), np.ones((2 * b + 1, 2 * b + 1), np.uint8)) > 0
    ij = np.clip(np.round(xy).astype(int), 0, [valid.shape[1] - 1, valid.shape[0] - 1])
    ok = inner[ij[:, 1], ij[:, 0]]
    xy, s = xy[ok], s[ok]
    if not len(xy):
        return np.zeros(0, int), xy, s
    keep = radius_nms(xy, s, nms_m / gsd)
    area = valid.sum() * gsd * gsd / 1e6
    keep = keep[:max(1, int(round(density * area)))]
    return keep, xy, s


def run_one(det, img, valid, gsd, res, nms_m, density):
    f = gsd / res
    im = img if abs(f - 1) < 1e-9 else cv2.resize(cv2.GaussianBlur(img, (0, 0), 0.5 / f) if f < 1 else img, None,
                                                    fx=f, fy=f, interpolation=cv2.INTER_AREA)
    xy, s = det(im)
    xy = xy / f                                     # back to pixels at gsd
    keep, xy, s = select(xy, s, valid, gsd, nms_m, density)
    return xy[keep], s[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det', required=True, choices=['dedode', 'dedode2', 'aliked', 'disk', 'xfeat'])
    ap.add_argument('--res', type=float, default=0.5, help='metres per pixel given to the network')
    ap.add_argument('--density', type=float, default=5000.0)
    ap.add_argument('--nms-m', type=float, default=3.0)
    ap.add_argument('--zoom', type=int, default=19)
    a = ap.parse_args()
    name = f'{a.det}_{int(round(a.res * 100)):03d}' + ('' if a.density == 5000 else f'_d{int(a.density)}')
    dev = torch.device('cuda')
    det = Detector(a.det, dev)
    os.makedirs(f'{DET}/drone/{name}', exist_ok=True)
    os.makedirs(f'{DET}/sat_z{a.zoom}/{name}', exist_ok=True)
    t_drone, t_sat, km2 = [], 0.0, 0.0
    for png in sorted(glob.glob(f'{IMG}/drone/*.png')):
        fr = int(os.path.basename(png)[:6])
        img, m = cv2.imread(png), np.load(png[:-4] + '.npz')
        g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        xy, s = run_one(det, img, m['valid'], g, a.res, a.nms_m, a.density)
        torch.cuda.synchronize()
        t_drone.append(time.perf_counter() - t0)
        q = np.c_[xy[:, 0] - nad[0], -(xy[:, 1] - nad[1])] * g * (80.0 / h)
        n = len(q)
        np.savez(f'{DET}/drone/{name}/{fr:06d}.npz', q=q, score=s, kind=np.zeros(n, int), dir1=np.full(n, np.nan),
                 dir2=np.full(n, np.nan), size=np.zeros(n), height=80.0)
    for png in sorted(glob.glob(f'{IMG}/sat_z{a.zoom}/*.png')):
        cid = int(os.path.basename(png)[:6])
        img, m = cv2.imread(png), np.load(png[:-4] + '.npz')
        g = float(m['gsd'])
        t0 = time.perf_counter()
        xy, s = run_one(det, img, m['valid'], g, a.res, a.nms_m, a.density)
        torch.cuda.synchronize()
        t_sat += time.perf_counter() - t0
        we0, wn0, we1, wn1 = m['window']
        en = np.c_[we0 + (xy[:, 0] + 0.5) * g, wn1 - (xy[:, 1] + 0.5) * g]
        e0, n0, e1, n1 = m['core']
        ok = (en[:, 0] >= e0) & (en[:, 0] < e1) & (en[:, 1] >= n0) & (en[:, 1] < n1)
        km2 += (e1 - e0) * (n1 - n0) / 1e6
        n = int(ok.sum())
        np.savez(f'{DET}/sat_z{a.zoom}/{name}/{cid:06d}.npz', x=en[ok], score=s[ok], kind=np.zeros(n, int),
                 dir1=np.full(n, np.nan), dir2=np.full(n, np.nan), size=np.zeros(n))
    tp = f'{DET}/timing_learned.json'
    timing = json.load(open(tp)) if os.path.exists(tp) else {}
    timing[name] = dict(drone_s_per_image=float(np.median(t_drone)), sat_s_per_km2=t_sat / max(km2, 1e-9),
                        gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
    json.dump(timing, open(tp, 'w'), indent=1)
    print(name, timing[name], flush=True)


if __name__ == '__main__':
    main()
