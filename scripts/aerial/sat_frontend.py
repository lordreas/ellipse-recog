"""Satellite-side front-end: the SAME detectors as on the drone images, on 160 m chunks (120 m core, 20 m overlap)
of the satellite mosaic (student tiles, zoom 20, resampled north-up to 0.25 m per pixel; keypoints at 0.5 m).
Built once without any query. Resumable; GPU through the lock.

    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 \
        env -u PYTHONPATH HF_HUB_OFFLINE=1 uv run python scripts/aerial/sat_frontend.py
Output: data/work/demos/aerial/cache/sat_z20/<chunk>.npz (the keys of the drone cache, plus centre_en and core),
cache/sat_z20_clip/<chunk>.npz (CLIP class probabilities per segment). Tiles stay on this machine.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from ellipse_recog.aerial import landmarks as L
from ellipse_recog.aerial import satellite as S
from ellipse_recog.aerial import segments as SG
from ellipse_recog.aerial.data import OUT

CACHE = f'{OUT}/cache/sat_z20'
CORE, OVER, GSD, KP_GSD, ZOOM = 120.0, 20.0, 0.25, 0.5, 20


def chunks():
    box = json.load(open(f'{OUT}/sat/extent.json'))['box']
    e0, n0, e1, n1 = box['e0'], box['n0'], box['e1'], box['n1']
    ne, nn = int(np.ceil((e1 - e0) / CORE)), int(np.ceil((n1 - n0) / CORE))
    out = []
    for i in range(ne):
        for j in range(nn):
            ce0, cn0 = e0 + i * CORE, n0 + j * CORE
            out.append((i * 100 + j, ce0, cn0, min(ce0 + CORE, e1), min(cn0 + CORE, n1)))
    return out, box


def main():
    import torch
    from ellipse_recog.landmarks.appearance import clip_images, clip_model
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from clip_segments import PROMPTS
    torch.cuda.set_per_process_memory_fraction(0.3)
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(CACHE + '_clip', exist_ok=True)
    cache = S.student_cache(ZOOM)
    model, _, tok = clip_model('ViT-B-16')
    with torch.no_grad():
        tt = model.encode_text(tok(PROMPTS).to(next(model.parameters()).device)).float()
        tt = torch.nn.functional.normalize(tt, dim=-1).cpu().numpy()
    cl, box = chunks()
    t0 = time.time()
    for k, (cid, ce0, cn0, ce1, cn1) in enumerate(cl):
        dst = f'{CACHE}/{cid:06d}.npz'
        if os.path.exists(dst):
            continue
        we0, wn0 = max(ce0 - OVER, box['e0']), max(cn0 - OVER, box['n0'])
        we1, wn1 = min(ce1 + OVER, box['e1']), min(cn1 + OVER, box['n1'])
        img, valid = S.raster(cache, we0, wn0, we1, wn1, GSD)
        centre = np.array([0.5 * (we0 + we1), 0.5 * (wn0 + wn1)])
        nad = np.array([(centre[0] - we0) / GSD - 0.5, (wn1 - centre[1]) / GSD - 0.5])   # pixel of the centre
        seg, corners = SG.segments(img, valid, corner_eps=0.75 / GSD)
        out = dict(frame=cid, gsd=GSD, height=80.0, nadir=nad, shape=img.shape[:2], seg=seg, corners=corners,
                   centre_en=centre, core=np.array([ce0, cn0, ce1, cn1]), window=np.array([we0, wn0, we1, wn1]))
        im2, v2 = S.raster(cache, we0, wn0, we1, wn1, KP_GSD)
        out[f'kp_nadir_{KP_GSD}'] = np.array([(centre[0] - we0) / KP_GSD - 0.5, (wn1 - centre[1]) / KP_GSD - 0.5])
        for meth in ('superpoint', 'aliked', 'disk'):
            xy, sc = L.keypoints(im2, v2, meth, KP_GSD, nms_m=0.0, density=1e9)
            out[f'kp_{meth}_{KP_GSD}'] = np.c_[xy, sc]
        np.savez(dst, **out)
        # CLIP class of every segment (same crops and prompts as scripts/aerial/clip_segments.py)
        rgb = img[:, :, ::-1]
        h, w = img.shape[:2]
        crops = []
        fi = {n: i for i, n in enumerate(SG.FEATURES)}
        for row in seg:
            side = max(4.0 / GSD, 1.6 * np.sqrt(row[fi['area_px']]))
            half = int(np.ceil(side / 2))
            cx, cy = int(round(row[fi['cx']])), int(round(row[fi['cy']]))
            c = rgb[max(0, cy - half):min(h, cy + half), max(0, cx - half):min(w, cx + half)]
            crops.append(np.ascontiguousarray(c) if c.size else np.zeros((8, 8, 3), np.uint8))
        emb = clip_images(crops) if crops else np.zeros((0, 512), np.float32)
        lg = 100.0 * emb @ tt.T
        p = np.exp(lg - lg.max(1, keepdims=True)) if len(lg) else lg
        p = p / p.sum(1, keepdims=True) if len(p) else p
        np.savez(f'{CACHE}_clip/{cid:06d}.npz', prob=p.astype(np.float32))
        if k % 10 == 0:
            print(f'{k + 1}/{len(cl)} chunk {cid} segments {len(seg)} {time.time() - t0:.0f} s', flush=True)
    print(f'done {len(cl)} chunks, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
