"""Night 2026-11-24 (agent "objects"): does a segmentation survive drone to satellite? Tune part, truth side
(diagnosis with ground truth). For each tune drone image the class map of the drone image is compared pixel by pixel
with the class map of the satellite mosaic sampled at the true pose (and, for chance, at a random pose inside the
mosaic: random heading, random position). Per class: share of the pixels in each view and the IoU (true pose /
random pose), summed over the 204 images. A check of the class names: the share of each class inside the Microsoft
building footprints (map side) and inside the road mask of the road network.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ob_agree.py --seg seg_loveda2_030
Output: data/work/demos/aerial/diag/ob_agree_<seg>.json and a table on stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satmap  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

OBJ = f'{OUT}/cache/obj'
IMG = f'{OUT}/cache/img025'
G = 0.25


def shift_en():
    return np.asarray(json.load(open(satmap.SHIFT))['shift_en']) if os.path.exists(satmap.SHIFT) else np.zeros(2)


def drone_to_mosaic(F, M, fr, nad, h, e0, n1, rot=None, centre=None):
    """2x3 affine: drone pixel (u, v) -> mosaic pixel (col, row) at the true pose (or at heading ``rot`` with the
    image nadir at the map position ``centre``: a random pose)."""
    R, t, s = F.true_similarity(int(fr), M, 80.0)
    if rot is not None:
        R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
        t = centre
    k = G * 80.0 / h
    B = s * k * R @ np.diag([1.0, -1.0])
    c = t - B @ nad
    S = np.diag([1.0 / G, -1.0 / G])
    A = S @ B
    b = S @ (c + shift_en() - np.array([e0, n1])) - 0.5
    return np.c_[A, b]


def sample(arr, Aff, shape, nearest=True):
    return cv2.warpAffine(arr, Aff, (shape[1], shape[0]), flags=(cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
                          | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def labels(prob, road):
    if road is not None:
        return (prob[road] >= 128).astype(np.uint8)
    return prob.argmax(0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seg', required=True)
    ap.add_argument('--road', type=int, default=None, help='binary: this probability channel above 0.5')
    ap.add_argument('--samples', type=int, default=2)
    ap.add_argument('--roads-ref', default='seg_roads_030')
    a = ap.parse_args()
    F, M = Frames(), Mount.load()
    frames = part_frames(F, 'tune', Q.cached_frames())
    z = np.load(f'{OBJ}/{a.seg}/sat_mosaic_z19.npz')
    mp, mval, e0, n1 = z['prob'], z['valid'], float(z['e0']), float(z['n1'])
    mlab = labels(mp, a.road)
    C = 2 if a.road is not None else mp.shape[0]
    rng = np.random.default_rng(0)
    conf = {k: np.zeros((C, C), np.int64) for k in ('true', 'chance')}
    H, W = mlab.shape
    ys, xs = np.nonzero(cv2.erode(mval.astype(np.uint8), np.ones((161, 161), np.uint8)))
    for fr in frames:
        d = np.load(f'{OBJ}/{a.seg}/drone/{int(fr):06d}.npz')
        m = np.load(f'{IMG}/drone/{int(fr):06d}.npz')
        dl = labels(d['prob'], a.road)
        dv = d['valid']
        poses = [('true', None, None)]
        for _ in range(a.samples):
            j = rng.integers(len(xs))
            cen = np.array([e0 + (xs[j] + 0.5) * G, n1 - (ys[j] + 0.5) * G]) - shift_en()
            poses.append(('chance', rng.uniform(0, 2 * np.pi), cen))
        for kind, rot, cen in poses:
            Aff = drone_to_mosaic(F, M, fr, m['nadir'], float(m['height']), e0, n1, rot, cen)
            sl = sample(mlab, Aff, dl.shape)
            sv = sample(mval.astype(np.uint8), Aff, dl.shape) > 0
            ok = dv & sv
            np.add.at(conf[kind], (dl[ok].astype(int), sl[ok].astype(int)), 1)
    out = {}
    names = ['no road', 'road'] if a.road is not None else [str(i) for i in range(C)]
    print(f'{a.seg}: class, share drone / map, IoU true pose / random pose')
    for i in range(C):
        r = {}
        for kind in ('true', 'chance'):
            cm = conf[kind]
            inter = cm[i, i]
            uni = cm[i].sum() + cm[:, i].sum() - inter
            r[f'iou_{kind}'] = float(inter / uni) if uni else float('nan')
            r[f'share_drone_{kind}'] = float(cm[i].sum() / cm.sum())
            r[f'share_map_{kind}'] = float(cm[:, i].sum() / cm.sum())
        out[names[i]] = r
        print(f"  {names[i]:>8}: {r['share_drone_true']:.3f} / {r['share_map_true']:.3f}, IoU {r['iou_true']:.3f} / "
              f"{r['iou_chance']:.3f}")
    acc_t = np.trace(conf['true']) / conf['true'].sum()
    acc_c = np.trace(conf['chance']) / conf['chance'].sum()
    print(f'  pixel agreement {acc_t:.3f} / {acc_c:.3f}')
    out['agreement'] = dict(true=float(acc_t), chance=float(acc_c))
    # class names: share of each map class inside building footprints and inside the road network's road mask
    if a.road is None:
        from ellipse_recog.aerial import buildings as BL
        b = BL.load()
        cen = b['centroid'] + shift_en()          # footprints in the truth frame; map pixels in the tile frame
        sel = np.flatnonzero((cen[:, 0] > e0) & (cen[:, 0] < e0 + W * G) & (cen[:, 1] < n1) & (cen[:, 1] > n1 - H * G))
        fp = np.zeros((H, W), np.uint8)
        polys = []
        for i in sel:
            p = b['outline'][b['outline_start'][i]:b['outline_start'][i + 1]] + shift_en()
            polys.append(np.c_[(p[:, 0] - e0) / G - 0.5, (n1 - p[:, 1]) / G - 0.5].round().astype(np.int32))
        cv2.fillPoly(fp, polys, 1)
        rr = np.load(f'{OBJ}/{a.roads_ref}/sat_mosaic_z19.npz')['prob'][0] >= 128
        print('  map class: share of its pixels inside building footprints / inside the road network mask')
        for i in range(C):
            mk = (mlab == i) & mval
            if mk.sum():
                fb, fr_ = float(fp[mk].mean()), float(rr[mk].mean())
                out[names[i]].update(in_footprint=fb, in_roadnet=fr_)
                print(f'  {names[i]:>8}: {fb:.3f} / {fr_:.3f}  (map share {mk.sum() / mval.sum():.3f})')
        print(f'  all: {fp[mval].mean():.3f} / {rr[mval].mean():.3f}')
    os.makedirs(f'{OUT}/diag', exist_ok=True)
    json.dump(out, open(f'{OUT}/diag/ob_agree_{a.seg}' + ('' if a.road is None else f'_road{a.road}') + '.json', 'w'),
              indent=1)


if __name__ == '__main__':
    main()
