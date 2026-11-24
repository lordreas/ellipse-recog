"""Night 2026-11-24 (agent "objects"): segmentation networks for aerial images on the tune drone images and on the
satellite mosaic of the flight area (zoom 19), both at 0.25 m per pixel in the image cache (cache/img025).

Standalone (no ellipse_recog import); runs in the separate environment data/work/envs/objects (torch 2.15,
transformers, segmentation_models_pytorch). Every image stays on this machine. Weights (public, downloaded once):
- ``loveda``: SegFormer-B5 fine-tuned on LoveDA (Hugging Face ``IgorNer/segformer-b5-loveda``, safetensors; the repo
  states no licence; data LoveDA CC BY-NC-SA 4.0, base model NVIDIA SegFormer, research licence). 7 classes:
  0 background, 1 building, 2 road, 3 water, 4 barren, 5 forest, 6 agriculture.
- ``roads``: U-Net with a ResNet34 encoder for road extraction (``Rafael990/unet-roads``, CC-BY-SA-4.0; SpaceNet 3
  and OpenAerialMap drone images, 0.3 m, road labels = centre lines buffered to 6 m). 1 channel: road probability.

The image is resampled to ``--res`` metres per pixel, cut into overlapping tiles (``--tile``, stride 3/4 tile),
the class probabilities are blended with a smooth window and resampled back to the 0.25 m grid.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 data/work/envs/objects/.venv/bin/python -I \
        scripts/aerial/ob_seg.py --model loveda --res 0.3 --frames data/work/demos/aerial/cache/obj/tune_frames.txt
Output: cache/obj/seg_<model>_<res*100>/drone/<frame>.npz (prob uint8 (C, H, W), 0-255), sat_mosaic_z19.npz
(prob, valid, e0, n1, gsd) and timing.json.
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

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial'
IMG = f'{OUT}/cache/img025'
OBJ = f'{OUT}/cache/obj'
W = '/home/leonard/git/ellipse-recog/data/work/envs/objects/weights'
G = 0.25
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Net:
    def __init__(self, name: str, dev, norm: str = 'auto'):
        self.name, self.dev = name, dev
        if name in ('loveda', 'loveda2'):
            from transformers import SegformerForSemanticSegmentation
            path = f'{W}/segformer-b5-loveda' if name == 'loveda' else f'{W}/segformer-b2-loveda'
            self.m = SegformerForSemanticSegmentation.from_pretrained(path).to(dev).eval()
            self.nc, self.norm = self.m.config.num_labels, 'imagenet'
        elif name == 'roads':
            import segmentation_models_pytorch as smp
            ck = torch.load(f'{W}/unet-roads/unet-roads.pt', map_location='cpu', weights_only=True)
            self.m = smp.Unet(encoder_name=ck.get('encoder_name', 'resnet34'), encoder_weights=None, classes=1)
            self.m.load_state_dict(ck['state_dict'])
            self.m = self.m.to(dev).eval()
            self.nc, self.norm = 1, 'unit'
        else:
            raise ValueError(name)
        if norm != 'auto':
            self.norm = norm

    @torch.inference_mode()
    def __call__(self, tiles: np.ndarray) -> np.ndarray:
        """tiles (B, T, T, 3) RGB uint8 -> probabilities (B, C, T, T) float32."""
        x = tiles.astype(np.float32) / 255.0
        if self.norm == 'imagenet':
            x = (x - MEAN) / STD
        t = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(self.dev)
        with torch.autocast('cuda', dtype=torch.float16):
            if self.name.startswith('loveda'):
                lg = self.m(pixel_values=t).logits
                lg = torch.nn.functional.interpolate(lg.float(), size=t.shape[-2:], mode='bilinear',
                                                     align_corners=False)
                p = torch.softmax(lg, 1)
            else:
                p = torch.sigmoid(self.m(t).float())
        return p.float().cpu().numpy()


def window(T: int) -> np.ndarray:
    w = np.sin(np.linspace(0, np.pi, T + 2)[1:-1]) ** 2 + 1e-3
    return np.outer(w, w).astype(np.float32)


def segment(net: Net, img_bgr: np.ndarray, valid: np.ndarray, res: float, tile: int, batch: int = 4) -> np.ndarray:
    """Probabilities (C, H, W) on the 0.25 m grid of the image. Invalid pixels are inpainted first."""
    H, Wd = valid.shape
    img = img_bgr.copy()
    if not valid.all():
        img = cv2.inpaint(img, (~valid).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA) if valid.mean() > 0.2 else img
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    f = G / res
    if abs(f - 1) > 1e-9:
        src = cv2.GaussianBlur(rgb, (0, 0), 0.5 / f) if f < 1 else rgb
        rgb = cv2.resize(src, (max(1, round(Wd * f)), max(1, round(H * f))),
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    h, w = rgb.shape[:2]
    T = tile
    hp, wp = max(h, T), max(w, T)
    pad = cv2.copyMakeBorder(rgb, 0, hp - h, 0, wp - w, cv2.BORDER_REFLECT_101)
    st = T * 3 // 4
    ys = list(range(0, max(hp - T, 0) + 1, st))
    xs = list(range(0, max(wp - T, 0) + 1, st))
    if ys[-1] != hp - T:
        ys.append(hp - T)
    if xs[-1] != wp - T:
        xs.append(wp - T)
    acc = np.zeros((net.nc, hp, wp), np.float32)
    wsum = np.zeros((hp, wp), np.float32)
    win = window(T)
    pos = [(y, x) for y in ys for x in xs]
    for k in range(0, len(pos), batch):
        pp = pos[k:k + batch]
        tl = np.stack([pad[y:y + T, x:x + T] for y, x in pp])
        pr = net(tl)
        for (y, x), p in zip(pp, pr):
            acc[:, y:y + T, x:x + T] += p * win
            wsum[y:y + T, x:x + T] += win
    prob = acc[:, :h, :w] / wsum[None, :h, :w]
    out = np.stack([cv2.resize(c, (Wd, H), interpolation=cv2.INTER_LINEAR) for c in prob])
    return out


def mosaic(zoom: int = 19):
    """The flight-area satellite mosaic from the chunk cores of the image cache (north up, 0.25 m)."""
    files = sorted(glob.glob(f'{IMG}/sat_z{zoom}/*.npz'))
    metas = [dict(np.load(f)) for f in files]
    e0 = min(m['core'][0] for m in metas)
    n0 = min(m['core'][1] for m in metas)
    e1 = max(m['core'][2] for m in metas)
    n1 = max(m['core'][3] for m in metas)
    Wd, H = int(round((e1 - e0) / G)), int(round((n1 - n0) / G))
    img = np.zeros((H, Wd, 3), np.uint8)
    val = np.zeros((H, Wd), bool)
    for f, m in zip(files, metas):
        im = cv2.imread(f[:-4] + '.png')
        we0, wn0, we1, wn1 = m['window']
        ce0, cn0, ce1, cn1 = m['core']
        c0, c1 = int(round((ce0 - we0) / G)), int(round((ce1 - we0) / G))
        r0, r1 = int(round((wn1 - cn1) / G)), int(round((wn1 - cn0) / G))
        oc, orr = int(round((ce0 - e0) / G)), int(round((n1 - cn1) / G))
        img[orr:orr + r1 - r0, oc:oc + c1 - c0] = im[r0:r1, c0:c1]
        val[orr:orr + r1 - r0, oc:oc + c1 - c0] = m['valid'][r0:r1, c0:c1]
    return img, val, float(e0), float(n1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['loveda', 'loveda2', 'roads'])
    ap.add_argument('--res', type=float, default=0.3, help='metres per pixel given to the network')
    ap.add_argument('--tile', type=int, default=512)
    ap.add_argument('--norm', default='auto', choices=['auto', 'imagenet', 'unit'])
    ap.add_argument('--frames', required=True, help='text file with the drone frame numbers (tune part)')
    ap.add_argument('--no-sat', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    name = f'seg_{a.model}_{int(round(a.res * 100)):03d}' + (f'_{a.tag}' if a.tag else '')
    d = f'{OBJ}/{name}'
    os.makedirs(f'{d}/drone', exist_ok=True)
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    net = Net(a.model, dev, a.norm)
    frames = [int(v) for v in open(a.frames).read().split()]
    t_drone = []
    for fr in frames:
        dst = f'{d}/drone/{fr:06d}.npz'
        if os.path.exists(dst):
            continue
        img = cv2.imread(f'{IMG}/drone/{fr:06d}.png')
        m = np.load(f'{IMG}/drone/{fr:06d}.npz')
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = segment(net, img, m['valid'], a.res, a.tile)
        torch.cuda.synchronize()
        t_drone.append(time.perf_counter() - t0)
        np.savez_compressed(dst, prob=np.round(p * 255).astype(np.uint8), valid=m['valid'])
    timing = dict(drone_s_per_image=float(np.median(t_drone)) if t_drone else None)
    if not a.no_sat and not os.path.exists(f'{d}/sat_mosaic_z19.npz'):
        img, val, e0, n1 = mosaic(19)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = segment(net, img, val, a.res, a.tile)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        km2 = val.sum() * G * G / 1e6
        timing.update(sat_s_per_km2=dt / km2, sat_km2=float(km2))
        np.savez_compressed(f'{d}/sat_mosaic_z19.npz', prob=np.round(p * 255).astype(np.uint8), valid=val, e0=e0,
                            n1=n1, gsd=G)
    timing['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
    tp = f'{d}/timing.json'
    old = json.load(open(tp)) if os.path.exists(tp) else {}
    old.update({k: v for k, v in timing.items() if v is not None})
    json.dump(old, open(tp, 'w'), indent=1)
    print(name, old, flush=True)


if __name__ == '__main__':
    main()
