"""Object front-end of the EuRoC demo, step 1 (item V7): SAM 2.1 segments with stereo depth and a CLIP vector.

Per sequence, every ``--step``-th frame of the final OKVIS trajectory (default 10: 2 Hz):
- rectify the stereo pair (cam0, cam1; calibration of the dataset's sensor.yaml);
- SAM 2.1 (hiera-large, automatic mask generation of the transformers pipeline: 32 x 32 points, one layer of
  crops, predicted IoU >= 0.75, stability >= 0.8) on the rectified left image (about 2.8 s per frame);
- disparity by semi-global block matching (OpenCV), back-projected in the rectified left camera;
- per segment: the median of the 3D points of the segment (eroded by 2 px), rotated into the raw cam0 frame;
  extent (norm of the 10-90 percentile range), number and share of pixels with depth, area, box, a flag if the
  segment touches the image border, the SAM scores;
- CLIP (open_clip ViT-B-16, laion2b_s34b_b88k) of the box crop (10% margin, background kept), unit length.

No ground truth and no OKVIS landmark is used here. Output (per sequence):
  data/work/demos/euroc/objects/<seq>.npz   frame arrays t_ns (F,), ptr (F+1,), sam_ms (F,); segment arrays
                                            x_c (M, 3) [m, cam0 frame], extent, n_depth, frac_depth, area, box (M, 4),
                                            uv (M, 2) rectified centroid, border, iou, stability, clip (M, 512) f16
  data/work/demos/euroc/objects/<seq>_labels.npz  label image per frame (uint8, 0 = none, k = segment k-1 of the
                                            frame, smallest segment on top), rectified left image geometry, R1, P1

Usage: env -u PYTHONPATH uv run python scripts/vio/objects_extract.py [--seqs ...] [--step 5]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402

OUT = E.WORK / 'objects'
ORDER = ['V1_01_easy', 'V1_02_medium', 'V1_03_difficult', 'V2_01_easy', 'V2_02_medium', 'V2_03_difficult',
         'MH_01_easy', 'MH_02_easy', 'MH_03_medium', 'MH_04_difficult', 'MH_05_difficult']


def rectifier(seq: str):
    c0, c1 = E.camera(seq, 0), E.camera(seq, 1)
    T10 = E.inv(c1['T_SC']) @ c0['T_SC']                   # p_C1 = T10 p_C0
    size = tuple(c0['size'])
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(c0["K"], c0["dist"], c1["K"], c1["dist"], size,
                                                np.ascontiguousarray(T10[:3, :3]),
                                                np.ascontiguousarray(T10[:3, 3:4]), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    m0 = cv2.initUndistortRectifyMap(c0['K'], c0['dist'], R1, P1, size, cv2.CV_32FC1)
    m1 = cv2.initUndistortRectifyMap(c1['K'], c1['dist'], R2, P2, size, cv2.CV_32FC1)
    return m0, m1, R1, P1, Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*', default=ORDER)
    ap.add_argument('--step', type=int, default=10)
    ap.add_argument('--max-frames', type=int, default=0, help='test: first n frames only')
    ap.add_argument('--start', type=int, default=0, help='test: skip the first n frames')
    ap.add_argument('--out', default=None, help='test: output folder')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    import torch
    import open_clip
    from PIL import Image
    from transformers import pipeline
    global OUT
    OUT = Path(args.out) if args.out else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    gen = pipeline('mask-generation', model='facebook/sam2.1-hiera-large', device=0, dtype=torch.float32)
    clip, _, prep = open_clip.create_model_and_transforms('ViT-B-16', pretrained='laion2b_s34b_b88k')
    clip = clip.cuda().eval().half()
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=96, blockSize=5, P1=8 * 25, P2=32 * 25,
                                 disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    kernel = np.ones((3, 3), np.uint8)
    for seq in args.seqs:
        out = OUT / f'{seq}.npz'
        if out.exists() and not args.overwrite:
            print(seq, 'exists', flush=True)
            continue
        m0, m1, R1, P1, Q = rectifier(seq)
        ex = E.load_export(seq, 'okvis')
        times = ex['traj_t'][::args.step][args.start:]
        if args.max_frames:
            times = times[:args.max_frames]
        d = E.DATA / seq / 'mav0'
        cols = {k: [] for k in ('x_c', 'extent', 'n_depth', 'frac_depth', 'area', 'box', 'uv', 'border', 'iou',
                                'stability', 'clip')}
        ptr, t_ok, sam_ms, labels = [0], [], [], []
        t_start = time.time()
        for fi, t in enumerate(times):
            p0, p1 = d / 'cam0' / 'data' / f'{t}.png', d / 'cam1' / 'data' / f'{t}.png'
            if not (p0.exists() and p1.exists()):
                continue
            g0 = cv2.remap(cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE), *m0, cv2.INTER_LINEAR)
            g1 = cv2.remap(cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE), *m1, cv2.INTER_LINEAR)
            rgb = Image.fromarray(np.repeat(g0[..., None], 3, 2))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = gen(rgb, points_per_batch=256, points_per_crop=32, crops_n_layers=1, pred_iou_thresh=0.75,
                      stability_score_thresh=0.8)
            torch.cuda.synchronize()
            sam_ms.append((time.perf_counter() - t0) * 1e3)
            masks = [np.asarray(m, bool) for m in res['masks']]
            scores = np.asarray([float(s) for s in res['scores']]) if len(masks) else np.zeros(0)
            disp = sgbm.compute(g0, g1).astype(np.float32) / 16.0
            pts = cv2.reprojectImageTo3D(disp, Q)
            valid = (disp > 0.5) & np.isfinite(pts).all(2) & (pts[..., 2] > 0.2) & (pts[..., 2] < 20)
            h, w = g0.shape
            order = np.argsort([-m.sum() for m in masks])          # paint large first, smallest on top
            lab = np.zeros((h, w), np.uint8)
            crops = []
            for k in order[:255]:
                lab[masks[k]] = k + 1 if k < 255 else 0
            for k, m in enumerate(masks):
                ys, xs = np.nonzero(m)
                area = len(ys)
                er = cv2.erode(m.astype(np.uint8), kernel, iterations=2).astype(bool)
                sel = er & valid
                P = pts[sel]
                nd = len(P)
                if nd >= 3:
                    c = np.median(P, 0)
                    lo, hi = np.percentile(P, 10, 0), np.percentile(P, 90, 0)
                    cols['x_c'].append(R1.T @ c)
                    cols['extent'].append(float(np.linalg.norm(hi - lo)))
                else:
                    cols['x_c'].append(np.full(3, np.nan))
                    cols['extent'].append(np.nan)
                cols['n_depth'].append(nd)
                cols['frac_depth'].append(nd / max(int(er.sum()), 1))
                cols['area'].append(area)
                x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                cols['box'].append([x0, y0, x1, y1])
                cols['uv'].append([xs.mean(), ys.mean()])
                cols['border'].append(bool(x0 <= 2 or y0 <= 2 or x1 >= w - 3 or y1 >= h - 3))
                cols['iou'].append(scores[k])
                cols['stability'].append(np.nan)
                mx, my = max(8, int(0.1 * (x1 - x0))), max(8, int(0.1 * (y1 - y0)))
                crops.append(rgb.crop((max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx + 1), min(h, y1 + my + 1))))
            if crops:
                with torch.no_grad():
                    b = torch.stack([prep(c) for c in crops]).cuda().half()
                    f = clip.encode_image(b).float()
                    f = (f / f.norm(dim=1, keepdim=True)).cpu().numpy().astype(np.float16)
                cols['clip'].append(f)
            ptr.append(ptr[-1] + len(masks))
            t_ok.append(t)
            labels.append(lab)
            if fi % 50 == 0:
                el = time.time() - t_start
                print(f'{seq} {fi + 1}/{len(times)} segments {ptr[-1]} sam {np.median(sam_ms):.0f} ms '
                      f'elapsed {el:.0f} s', flush=True)
        clipa = np.concatenate(cols.pop('clip')) if cols['clip'] else np.zeros((0, 512), np.float16)
        arr = {k: np.asarray(v) for k, v in cols.items()}
        tmp = out.with_name(out.stem + '.tmp.npz')
        np.savez(tmp, t_ns=np.asarray(t_ok, np.int64), ptr=np.asarray(ptr, np.int64), sam_ms=np.asarray(sam_ms),
                 clip=clipa, step=args.step, R1=R1, P1=P1, **arr)
        tmp.replace(out)
        np.savez_compressed(OUT / f'{seq}_labels.npz', labels=np.asarray(labels), t_ns=np.asarray(t_ok, np.int64),
                            R1=R1, P1=P1)
        print(seq, 'done', len(t_ok), 'frames', ptr[-1], 'segments', f'{time.time() - t_start:.0f} s', flush=True)


if __name__ == '__main__':
    main()
