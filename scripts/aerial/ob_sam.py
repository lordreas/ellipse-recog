"""Night 2026-11-24 (agent "objects"): class-free segments (SAM ViT-B automatic masks, facebook/sam-vit-base,
Apache-2.0, read from the local Hugging Face cache) on the tune drone images and the flight-area satellite chunks
(160 m windows, 120 m cores), both at 0.25 m. Are large segments more stable between the views than small ones?

Per image the masks are painted into a partition, largest first, so that a smaller mask lies on top; with a minimum
area A (m2) only the masks of at least A are painted (0 = no segment). Saved per image for A in --areas:
``lab_<A>`` (int32). Junctions of a partition: 2 x 2 pixel blocks with 3 or more segment labels (0 counts as a label
only with --zero), clustered within 2 m, kept inside the valid area (3 m) and, for a chunk, inside its core.

Standalone; runs in data/work/envs/objects (torch, transformers). Images stay on this machine.

    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 data/work/envs/objects/.venv/bin/python -I \
        scripts/aerial/ob_sam.py
Output: cache/obj/sam/drone/<frame>.npz, cache/obj/sam/sat_z19/<chunk>.npz (labels, window, core), and junctions in
the det_run.py format: cache/det/drone/ob_sj_a<A>/<frame>.npz, cache/det/sat_z19/ob_sj_a<A>/<chunk>.npz.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

OUT = '/home/leonard/git/ellipse-recog/data/work/demos/aerial'
IMG = f'{OUT}/cache/img025'
OBJ = f'{OUT}/cache/obj'
DET = f'{OUT}/cache/det'
G = 0.25


def sam_path():
    p = glob.glob('/home/leonard/git/ellipse-recog/data/work/models/hf/hub/models--facebook--sam-vit-base/snapshots/*/')
    return p[0]


def paint(masks, scores, valid, min_area_px):
    order = np.argsort([-int(m.sum()) for m in masks])
    lab = np.zeros(valid.shape, np.int32)
    k = 0
    for i in order:
        m = masks[i] & valid
        if m.sum() < max(min_area_px, 16):
            continue
        k += 1
        lab[m] = k
    return lab


def junctions(lab, valid, zero=False, merge_m=2.0, border_m=3.0):
    a, b, c, d = lab[:-1, :-1], lab[:-1, 1:], lab[1:, :-1], lab[1:, 1:]
    n = 1 + (b != a).astype(int) + ((c != a) & (c != b)) + ((d != a) & (d != b) & (d != c))
    if not zero:
        z = (a == 0) | (b == 0) | (c == 0) | (d == 0)
        n = n - z.astype(int)
    tri = np.zeros(lab.shape, bool)
    tri[:-1, :-1] = n >= 3
    r = max(1, int(round(border_m / G)))
    inner = cv2.erode(valid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    tri &= inner
    if not tri.any():
        return np.zeros((0, 2))
    rr = max(1, int(round(merge_m / G / 2)))
    dd = cv2.dilate(tri.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)))
    nl, cl = cv2.connectedComponents(dd, connectivity=8)
    ys, xs = np.nonzero(tri)
    li = cl[ys, xs]
    cnt = np.bincount(li, minlength=nl)
    ok = cnt > 0
    ok[0] = False
    return np.c_[np.bincount(li, xs, nl)[ok] / cnt[ok], np.bincount(li, ys, nl)[ok] / cnt[ok]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default=f'{OBJ}/tune_frames.txt')
    ap.add_argument('--areas', nargs='+', type=float, default=[0, 100, 500, 2000])
    ap.add_argument('--pps', type=int, default=32, help='points per side of the SAM grid')
    a = ap.parse_args()
    import torch
    from transformers import pipeline
    gen = pipeline('mask-generation', model=sam_path(), device=0, torch_dtype=torch.float32)
    os.makedirs(f'{OBJ}/sam/drone', exist_ok=True)
    os.makedirs(f'{OBJ}/sam/sat_z19', exist_ok=True)
    for A in a.areas:
        os.makedirs(f'{DET}/drone/ob_sj_a{int(A)}', exist_ok=True)
        os.makedirs(f'{DET}/sat_z19/ob_sj_a{int(A)}', exist_ok=True)

    def run(img_bgr, valid):
        from PIL import Image
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        out = gen(Image.fromarray(rgb), points_per_batch=64, pred_iou_thresh=0.86, stability_score_thresh=0.92,
                  crops_n_layers=0)
        masks = [np.asarray(m, bool) for m in out['masks']]
        return masks, np.asarray(out['scores'], float)

    t_dr, t_sat, km2 = [], 0.0, 0.0
    for fr in [int(v) for v in open(a.frames).read().split()]:
        dst = f'{OBJ}/sam/drone/{fr:06d}.npz'
        img = cv2.imread(f'{IMG}/drone/{fr:06d}.png')
        m = np.load(f'{IMG}/drone/{fr:06d}.npz')
        valid = m['valid']
        if os.path.exists(dst):
            labs = dict(np.load(dst))
        else:
            t0 = time.perf_counter()
            masks, sc = run(img, valid)
            t_dr.append(time.perf_counter() - t0)
            labs = {f'lab_{int(A)}': paint(masks, sc, valid, A / G / G) for A in a.areas}
            np.savez_compressed(dst, **labs)
        g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
        for A in a.areas:
            xy = junctions(labs[f'lab_{int(A)}'], valid)
            q = np.c_[xy[:, 0] - nad[0], -(xy[:, 1] - nad[1])] * g * (80.0 / h)
            n = len(q)
            np.savez(f'{DET}/drone/ob_sj_a{int(A)}/{fr:06d}.npz', q=q, score=np.ones(n), kind=np.zeros(n, int),
                     dir1=np.full(n, np.nan), dir2=np.full(n, np.nan), size=np.zeros(n), height=80.0)
    for png in sorted(glob.glob(f'{IMG}/sat_z19/*.png')):
        cid = int(os.path.basename(png)[:6])
        dst = f'{OBJ}/sam/sat_z19/{cid:06d}.npz'
        m = np.load(png[:-4] + '.npz')
        valid = m['valid']
        if os.path.exists(dst):
            labs = {k: v for k, v in np.load(dst).items() if k.startswith('lab_')}
        else:
            img = cv2.imread(png)
            t0 = time.perf_counter()
            masks, sc = run(img, valid)
            t_sat += time.perf_counter() - t0
            labs = {f'lab_{int(A)}': paint(masks, sc, valid, A / G / G) for A in a.areas}
            np.savez_compressed(dst, window=m['window'], core=m['core'], **labs)
        we0, wn0, we1, wn1 = m['window']
        e0, n0, e1, n1 = m['core']
        km2 += (e1 - e0) * (n1 - n0) / 1e6
        for A in a.areas:
            xy = junctions(labs[f'lab_{int(A)}'], valid)
            en = np.c_[we0 + (xy[:, 0] + 0.5) * G, wn1 - (xy[:, 1] + 0.5) * G]
            ok = (en[:, 0] >= e0) & (en[:, 0] < e1) & (en[:, 1] >= n0) & (en[:, 1] < n1)
            n = int(ok.sum())
            np.savez(f'{DET}/sat_z19/ob_sj_a{int(A)}/{cid:06d}.npz', x=en[ok], score=np.ones(n), kind=np.zeros(n, int),
                     dir1=np.full(n, np.nan), dir2=np.full(n, np.nan), size=np.zeros(n))
    tp = f'{OBJ}/sam/timing.json'
    old = json.load(open(tp)) if os.path.exists(tp) else {}
    if t_dr:
        old['drone_s_per_image'] = float(np.median(t_dr))
    if t_sat:
        old['sat_s_per_km2'] = t_sat / km2
    json.dump(old, open(tp, 'w'), indent=1)
    print('sam', old, flush=True)


if __name__ == '__main__':
    main()
