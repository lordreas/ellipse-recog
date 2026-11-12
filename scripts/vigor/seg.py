"""Mask2Former (Swin-L, Mapillary Vistas v1.2, 65 classes) on the TURNED query panoramas.

    env -u PYTHONPATH uv run python scripts/vigor/seg.py --area m1 [--limit N] [--shard i/n]

The panorama is padded circularly by 1/8 of its width on both sides so the seam of the turn is not an
image border, run at 2048 x 1024 (fp16, under 6 GB), and the per-pixel class map (uint8) is cached at
``cache/seg/<pid>.png`` in the turned panorama's pixel grid. Licence: Mask2Former weights "other"
(Mapillary Vistas CC BY-NC-SA 4.0, research use).
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

import data as D
import pano

os.environ.setdefault('HF_HOME', str(D.REPO / 'data' / 'work' / 'models' / 'hf'))
M2F = 'facebook/mask2former-swin-large-mapillary-vistas-panoptic'
SEG_DIR = D.CACHE / 'seg'
LABELS = {2: 'curb', 7: 'bike_lane', 8: 'crosswalk_plain', 9: 'curb_cut', 10: 'parking', 11: 'pedestrian_area',
          13: 'road', 14: 'service_lane', 15: 'sidewalk', 17: 'building', 23: 'marking_crosswalk',
          24: 'marking_general', 27: 'sky', 30: 'vegetation', 36: 'catch_basin', 41: 'manhole', 44: 'street_light',
          45: 'pole', 47: 'utility_pole', 54: 'bus', 55: 'car', 59: 'other_vehicle', 61: 'truck', 63: 'car_mount',
          64: 'ego_vehicle'}
GROUND = (7, 8, 10, 11, 13, 14, 23, 24, 36, 41, 43)        # road-surface classes (markings included)
MARKING = (23, 24)
VEHICLE = (19, 20, 21, 22, 52, 54, 55, 56, 57, 59, 60, 61, 62, 63, 64)


def path(pid: str):
    return SEG_DIR / f'{pid}.png'


def load(pid: str) -> np.ndarray:
    return cv2.imread(str(path(pid)), cv2.IMREAD_UNCHANGED)


class Segmenter:
    def __init__(self, width=2048):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(M2F)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).eval().cuda().half()
        self.mean = torch.tensor(self.proc.image_mean, device='cuda')[:, None, None]
        self.std = torch.tensor(self.proc.image_std, device='cuda')[:, None, None]
        self.width = width

    def __call__(self, img: np.ndarray) -> np.ndarray:
        torch = self.torch
        import torch.nn.functional as F
        H, W = img.shape[:2]
        pad = W // 8
        ext = np.concatenate([img[:, -pad:], img, img[:, :pad]], 1)
        w_in = int(round(self.width * ext.shape[1] / W / 32)) * 32
        h_in = int(round(self.width / 2 / 32)) * 32
        x = torch.from_numpy(ext).cuda().permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, size=(h_in, w_in), mode='bilinear', antialias=True, align_corners=False)
        x = ((x - self.mean) / self.std).half()
        with torch.no_grad():
            out = self.model(pixel_values=x)
            cls = out.class_queries_logits.float().softmax(-1)[..., :-1]          # (1, Q, C)
            msk = out.masks_queries_logits.float().sigmoid()                     # (1, Q, h, w)
            seg = torch.einsum('bqc,bqhw->bchw', cls, msk)
            seg = F.interpolate(seg, size=(H, ext.shape[1]), mode='bilinear', align_corners=False)
            lab = seg.argmax(1)[0].to(torch.uint8).cpu().numpy()
        return lab[:, pad:pad + W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--ring', action='store_true', help='also the outside panoramas (not-in-map queries)')
    ap.add_argument('--pids', default='', help='csv with a column pid: only these panoramas')
    a = ap.parse_args()
    P = pd.read_csv(D.OUT / f'panos_{a.area}.csv')
    if a.pids:
        P = P[P.pid.isin(pd.read_csv(a.pids).pid)]
    elif not a.ring:
        P = P[P.in_map]
    P = P.sort_values('pid')
    i, n = map(int, a.shard.split('/'))
    P = P.iloc[i::n]
    if a.limit:
        P = P.iloc[:a.limit]
    todo = [f for f, p in zip(P.file, P.pid) if not path(p).exists()]
    print(f'{len(todo)} panoramas to segment', flush=True)
    if not todo:
        return
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    S = Segmenter()
    t0 = time.time()
    for k, f in enumerate(todo):
        img, _, _ = pano.load(f)
        lab = S(img)
        pid = f.split(',')[0]
        tmp = SEG_DIR / f'{pid}.tmp.png'
        cv2.imwrite(str(tmp), lab)
        tmp.replace(path(pid))
        if k % 25 == 0:
            import torch
            print(f'{k}/{len(todo)} {time.time() - t0:.0f} s GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB',
                  flush=True)


if __name__ == '__main__':
    main()
