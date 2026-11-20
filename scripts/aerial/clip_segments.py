"""Zero-shot class of each drone segment with CLIP (ViT-B-16, LAION-2B; open_clip): a square crop around the
segment centroid (side 1.6 x sqrt(area), at least 4 m) against text prompts. Resumable; GPU through the lock.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/aerial/clip_segments.py
Output: data/work/demos/aerial/cache/drone_clip/<frame>.npz (prob (S, C) per segment row, classes)
"""
from __future__ import annotations

import os

import numpy as np

from ellipse_recog.aerial import queries as Q
from ellipse_recog.aerial.data import OUT, Frames, Mount
from ellipse_recog.aerial.segments import FEATURES

CLASSES = ['roof', 'tree', 'grass', 'road', 'soil', 'car', 'garden', 'water', 'shadow']
PROMPTS = ['an aerial photo of the roof of a house', 'an aerial photo of trees', 'an aerial photo of a grass field',
           'an aerial photo of a dirt road', 'an aerial photo of bare soil and rubble', 'an aerial photo of a car',
           'an aerial photo of a vegetable garden', 'an aerial photo of water', 'an aerial photo of a dark shadow']
FI = {k: i for i, k in enumerate(FEATURES)}
DST = f'{OUT}/cache/drone_clip'


def main():
    import torch
    from ellipse_recog.landmarks.appearance import clip_images, clip_model
    torch.cuda.set_per_process_memory_fraction(0.2)
    os.makedirs(DST, exist_ok=True)
    model, _, tok = clip_model('ViT-B-16')
    with torch.no_grad():
        t = model.encode_text(tok(PROMPTS).to(next(model.parameters()).device)).float()
        t = torch.nn.functional.normalize(t, dim=-1).cpu().numpy()
    F, M = Frames(), Mount.load()
    for i in Q.cached_frames():
        dst = f'{DST}/{i:06d}.npz'
        if os.path.exists(dst):
            continue
        d = Q._load(int(i))
        seg, g = d['seg'], float(d['gsd'])
        img, valid, nad = F.query_image(int(i), M, g, float(d['height']))
        rgb = img[:, :, ::-1]
        crops = []
        h, w = img.shape[:2]
        for row in seg:
            side = max(4.0 / g, 1.6 * np.sqrt(row[FI['area_px']]))
            half = int(np.ceil(side / 2))
            cx, cy = int(round(row[FI['cx']])), int(round(row[FI['cy']]))
            x0, x1 = max(0, cx - half), min(w, cx + half)
            y0, y1 = max(0, cy - half), min(h, cy + half)
            c = rgb[y0:y1, x0:x1]
            crops.append(np.ascontiguousarray(c) if c.size else np.zeros((8, 8, 3), np.uint8))
        emb = clip_images(crops) if crops else np.zeros((0, 512), np.float32)
        logits = 100.0 * emb @ t.T
        p = np.exp(logits - logits.max(1, keepdims=True)) if len(logits) else logits
        p = p / p.sum(1, keepdims=True) if len(p) else p
        np.savez(dst, prob=p.astype(np.float32), classes=np.array(CLASSES))
    print('done')


if __name__ == '__main__':
    main()
