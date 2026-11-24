"""Night 2026-11-24 (agent "objects"): found again against chance for object landmarks, and what their attributes
keep. Tune part, truth side (diagnosis with ground truth), the flight-area satellite map (zoom 19).

Per detector (cache/det/drone/<det>, cache/det/sat_z19/<det>): objects per image and per km2 of map; found again =
share of the drone objects with a map object within r at the true pose (mean over the images with at least one
object, as diag.py; and pooled over all objects); chance = the same at random poses (random heading, the query
centroid on a random map object, as core.diagnose.chance_level). Then for the found pairs (the nearest map object
within r) the attribute tests, at the true pose (true kept) and at the random poses (chance kept); bits =
log2(true kept / chance kept):
- ``dir``: the direction (``dir1``, or ``o4`` for corners) turned by the heading within --dir-deg, modulo the period;
- ``narms``: the same number of arms (junctions);
- ``arms``: every drone arm (turned by the heading) has a map arm within --arm-deg and the counts are equal;
- ``arms2``: at least two drone arms have a map arm within --arm-deg;
- ``cls``: the same class set (land-cover junctions);
- ``size``: the area ratio of two patches at most 2 (blobs).
Splits: images with at most --few buildings (buildings_per_frame.csv: Microsoft footprints) and the others.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/ob_study.py \
        --dets ob_rj_roads harris05_d5k_ow4 harris05_d5k_ow4:0.02 --radius 3 5 8
``<det>:<f>`` keeps the strongest share f of every drone image and of every map file (sparser corners at the same
rule). Output: data/work/demos/aerial/diag/ob_study.json (merged by key <det>[:f]) and a table on stdout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satmap  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

MAP_KM2 = 1.274946875          # valid area of the zoom-19 flight-area mosaic (ob_seg.py)


def angdiff(a, b, period):
    d = np.mod(a - b, period)
    return np.minimum(d, period - d)


def top(z, f, n):
    if f >= 1:
        return np.arange(n)
    k = int(round(n * f))
    return np.argsort(-z['score'], kind='stable')[:k]


def load_map(det, f):
    X, A = [], {k: [] for k in ('dir', 'arms', 'narms', 'cls', 'size')}
    for fn in sorted(glob.glob(f'{Q.DET}/sat_z19/{det}/*.npz')):
        z = np.load(fn)
        n = len(z['x'])
        k = top(z, f, n)
        X.append(z['x'][k])
        A['dir'].append((z['o4'] if 'o4' in z else z['dir1'])[k])
        A['arms'].append(z['arms'][k] if 'arms' in z else np.full((len(k), 4), np.nan))
        A['narms'].append(z['narms'][k] if 'narms' in z else np.zeros(len(k), int))
        A['cls'].append(z['cls'][k] if 'cls' in z else np.zeros(len(k), int))
        A['size'].append(z['size'][k] if 'size' in z else np.zeros(len(k)))
    x = np.concatenate(X)
    if os.path.exists(satmap.SHIFT):
        x = x - np.asarray(json.load(open(satmap.SHIFT))['shift_en'])
    return x, {k: np.concatenate(v) for k, v in A.items()}


def arm_tests(qa, ma, rot, tol):
    """(all arms agree with equal counts, at least two arms agree) for one pair."""
    qa = qa[np.isfinite(qa)]
    ma = ma[np.isfinite(ma)]
    if not len(qa) or not len(ma):
        return False, False
    d = angdiff((qa + rot)[:, None], ma[None, :], 2 * np.pi)
    ok = d.min(1) <= tol
    return bool(ok.all() and len(qa) == len(ma)), bool(ok.sum() >= 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dets', nargs='+', required=True)
    ap.add_argument('--radius', nargs='+', type=float, default=[3.0, 5.0])
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--dir-deg', type=float, default=10.0)
    ap.add_argument('--arm-deg', type=float, default=15.0)
    ap.add_argument('--period', default='auto', help="direction period: 'auto' (o4: 90 deg, else 180 deg)")
    ap.add_argument('--few', type=int, default=6)
    ap.add_argument('--chance', default='uniform', choices=['uniform', 'landmark'],
                    help="random poses: 'uniform' = the image nadir at a random place of the map (10 m grid of the "
                         "valid mosaic, 60 m from its edge); 'landmark' = the query centroid on a random map object "
                         "(core.diagnose.chance_level; always finds a lone object)")
    a = ap.parse_args()
    F, M = Frames(), Mount.load()
    frames = part_frames(F, 'tune', Q.cached_frames())
    zm = np.load(f'{OUT}/cache/obj/seg_roads_030/sat_mosaic_z19.npz')
    import cv2
    inner = cv2.erode(zm['valid'].astype(np.uint8), np.ones((481, 481), np.uint8)) > 0
    yy, xx = np.nonzero(inner[::40, ::40])
    box = np.c_[float(zm['e0']) + (xx * 40 + 0.5) * 0.25, float(zm['n1']) - (yy * 40 + 0.5) * 0.25]
    if os.path.exists(satmap.SHIFT):
        box = box - np.asarray(json.load(open(satmap.SHIFT))['shift_en'])
    bpf = pd.read_csv(f'{OUT}/buildings_per_frame.csv', index_col=0)['buildings']
    jp = f'{OUT}/diag/ob_study.json'
    res = json.load(open(jp)) if os.path.exists(jp) else {}
    for spec in a.dets:
        det, f = (spec.split(':')[0], float(spec.split(':')[1])) if ':' in spec else (spec, 1.0)
        mx, ma = load_map(det, f)
        tree = cKDTree(mx)
        is_o4 = os.path.exists(glob.glob(f'{Q.DET}/sat_z19/{det}/*.npz')[0]) and 'o4' in np.load(
            glob.glob(f'{Q.DET}/sat_z19/{det}/*.npz')[0])
        per = np.pi / 2 if (a.period == 'auto' and is_o4) else (np.pi if a.period == 'auto' else np.radians(
            float(a.period)))
        rng = np.random.default_rng(0)
        tests = ('dir', 'narms', 'arms', 'arms2', 'cls', 'size')
        rows = []
        acc = {(r, kind, grp): dict(n=0, found=0, **{t: 0 for t in tests})
               for r in a.radius for kind in ('true', 'chance') for grp in ('all', 'few', 'many')}
        for i in frames:
            z = np.load(f'{Q.DET}/drone/{det}/{int(i):06d}.npz')
            k = top(z, f, len(z['q']))
            q = z['q'][k] * float(F.agl[i]) / 80.0
            grp = 'few' if bpf.get(int(i), 0) <= a.few else 'many'
            row = dict(frame=int(i), n=len(q), buildings=int(bpf.get(int(i), 0)))
            if not len(q):
                rows.append(row)
                continue
            qd = (z['o4'] if 'o4' in z else z['dir1'])[k]
            qarms = z['arms'][k] if 'arms' in z else np.full((len(k), 4), np.nan)
            qn = z['narms'][k] if 'narms' in z else np.zeros(len(k), int)
            qc = z['cls'][k] if 'cls' in z else np.zeros(len(k), int)
            qs = (z['size'][k] if 'size' in z else np.zeros(len(k))) * float(F.agl[i]) / 80.0
            R, t, s = F.true_similarity(int(i), M, 80.0)
            s = s * 80.0 / float(F.agl[i])
            rot = np.arctan2(R[1, 0], R[0, 0])
            poses = [('true', s * q @ R.T + t, rot)]
            c = q.mean(0)
            for _ in range(a.samples):
                ang = rng.uniform(0, 2 * np.pi)
                Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                if a.chance == 'landmark':
                    cen = mx[rng.integers(len(mx))]
                else:                                   # uniform: the image nadir at a random place of the map
                    cen = box[rng.integers(len(box))] + rng.uniform(-0.5, 0.5, 2) * 10.0
                    c = np.zeros(2)
                poses.append(('chance', s * q @ Rr.T + (cen - s * Rr @ c), ang))
            for r in a.radius:
                fs = []
                for kind, P, h in poses:
                    d, j = tree.query(P, distance_upper_bound=r)
                    ok = np.isfinite(d)
                    fs.append(ok.mean()) if kind == 'chance' else row.update({f'found_r{r:g}': float(ok.mean())})
                    for g in ('all', grp):
                        A = acc[(r, kind, g)]
                        A['n'] += len(q)
                        A['found'] += int(ok.sum())
                    for qi in np.flatnonzero(ok):
                        mj = j[qi]
                        tr = dict(dir=bool(np.isfinite(qd[qi]) and np.isfinite(ma['dir'][mj]) and
                                           angdiff(qd[qi] + h, ma['dir'][mj], per) <= np.radians(a.dir_deg)),
                                  narms=bool(qn[qi] == ma['narms'][mj]),
                                  cls=bool(qc[qi] == ma['cls'][mj]),
                                  size=bool(qs[qi] > 0 and ma['size'][mj] > 0 and
                                            max(qs[qi], ma['size'][mj]) <= np.sqrt(2) * min(qs[qi], ma['size'][mj])))
                        tr['arms'], tr['arms2'] = arm_tests(qarms[qi], ma['arms'][mj], h, np.radians(a.arm_deg))
                        for g in ('all', grp):
                            for t2 in tests:
                                acc[(r, kind, g)][t2] += tr[t2]
                row[f'chance_r{r:g}'] = float(np.mean(fs))
            rows.append(row)
        df = pd.DataFrame(rows)
        okn = df['n'] > 0
        if not okn.any():
            print(f'{spec}: map {len(mx)}, no drone image has an object')
            res[spec + ('' if a.chance == 'uniform' else '|landmark')] = dict(det=det, frac=f, map_n=len(mx),
                                                                              map_per_km2=len(mx) / MAP_KM2, images_ge1=0)
            json.dump(res, open(jp, 'w'), indent=1)
            continue
        out = dict(det=det, frac=f, map_n=len(mx), map_per_km2=len(mx) / MAP_KM2,
                   per_image_median=float(df['n'].median()), per_image_mean=float(df['n'].mean()),
                   images_ge1=int(okn.sum()), images_ge3=int((df['n'] >= 3).sum()), images=len(df),
                   period_deg=float(np.degrees(per)), radius={})
        print(f"{spec}: map {len(mx)} ({out['map_per_km2']:.0f}/km2), per image median {out['per_image_median']:.0f} "
              f"mean {out['per_image_mean']:.1f}, images with >=1 / >=3: {out['images_ge1']} / {out['images_ge3']}")
        for r in a.radius:
            o = dict(found_mean=float(df.loc[okn, f'found_r{r:g}'].mean()),
                     chance_mean=float(df.loc[okn, f'chance_r{r:g}'].mean()))
            for g in ('all', 'few', 'many'):
                T, Cc = acc[(r, 'true', g)], acc[(r, 'chance', g)]
                og = dict(n=T['n'], found_pooled=T['found'] / max(T['n'], 1),
                          chance_pooled=Cc['found'] / max(Cc['n'], 1), pairs_true=T['found'], pairs_chance=Cc['found'])
                for t2 in tests:
                    tk, ck = T[t2] / max(T['found'], 1), Cc[t2] / max(Cc['found'], 1)
                    og[t2] = dict(true_kept=tk, chance_kept=ck,
                                  bits=float(np.log2(tk / ck)) if tk > 0 and ck > 0 else None)
                o[g] = og
            out['radius'][f'{r:g}'] = o
            al = o['all']
            print(f"  r {r:g} m: found again {o['found_mean']:.3f} (pooled {al['found_pooled']:.3f}), chance "
                  f"{o['chance_mean']:.3f} (pooled {al['chance_pooled']:.3f}); few buildings: "
                  f"{o['few']['found_pooled']:.3f} / {o['few']['chance_pooled']:.3f} (n {o['few']['n']}), others "
                  f"{o['many']['found_pooled']:.3f} / {o['many']['chance_pooled']:.3f} (n {o['many']['n']})")
            print('    attributes (true kept / chance kept, bits): ' + '; '.join(
                f"{t2} {al[t2]['true_kept']:.2f} / {al[t2]['chance_kept']:.2f}"
                + (f" ({al[t2]['bits']:.1f})" if al[t2]['bits'] is not None else '') for t2 in tests))
        out['chance_mode'] = a.chance
        key = spec + ('' if a.chance == 'uniform' else '|landmark')
        res[key] = out
        os.makedirs(f'{OUT}/diag', exist_ok=True)
        df.to_csv(f'{OUT}/diag/ob_study_{spec.replace(":", "_f")}_{a.chance}.csv', index=False)
        json.dump(res, open(jp, 'w'), indent=1)


if __name__ == '__main__':
    main()
