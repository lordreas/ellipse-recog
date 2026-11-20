"""RoMa v2 as an ORACLE at the true place (diagnosis only; it needs both images, so it cannot build a map).

Step 1 (main env): for each query frame write the drone image levelled, scaled with the true height and turned
north-up with the true heading (oracle), and the satellite raster of the same box, both at ``--gsd``.
Step 2 (RoMa env, scripts/aerial/roma_pairs.py): dense matches.
Step 3 (main env): matches that agree with the truth within ``--tol`` m and have certainty >= ``--cert`` are the
"confident correct" ones. Reported: how many, where they are (on segments / on ground), and for each detector
variant the share of these matches with a detector landmark within ``--radius`` (drone side and satellite side),
next to the same share for random points (chance).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/roma_oracle.py prepare --part tune
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH \
        /home/leonard/git/ellipse-recog/data/work/envs/romav2/.venv/bin/python -I scripts/aerial/roma_pairs.py \
        data/work/demos/aerial/roma/pairs.txt data/work/demos/aerial/roma/out
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/roma_oracle.py analyse --part tune
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tomllib

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import part_frames  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satellite as S  # noqa: E402
from ellipse_recog.aerial.camera import nadir_image  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = f'{OUT}/roma'
HALF = 80.0                         # half size of the north-up box around the nadir point (m)


def north_up_drone(F, M, i, gsd):
    """Drone image levelled, true scale, turned north-up around the nadir point; box of 2 HALF."""
    img = F.image(i)
    Rc = F.R_enu_cam(i, M)
    out, valid, _, nad = nadir_image(img, Rc, float(F.agl[i]), gsd)   # truth height: oracle
    R, t, s = F.true_similarity(i, M, float(F.agl[i]))
    th = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    n = int(round(2 * HALF / gsd))
    # map pixel (u, v) of the output box -> query metres -> drone pixels
    A = np.array([[math.cos(math.radians(th)), -math.sin(math.radians(th))],
                  [math.sin(math.radians(th)), math.cos(math.radians(th))]])
    uu, vv = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    en = np.stack([(uu - n / 2) * gsd, (n / 2 - vv) * gsd], -1).reshape(-1, 2)   # relative ENU
    q = en @ A                                                                     # R^T en (s = 1)
    px = np.c_[q[:, 0], -q[:, 1]] / gsd + nad
    mx = px[:, 0].reshape(n, n).astype(np.float32) - 0.5
    my = px[:, 1].reshape(n, n).astype(np.float32) - 0.5
    rot = cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderValue=0)
    rv = cv2.remap(valid.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
    return rot, rv, t


def prepare(a):
    F, M = Frames(), Mount.load()
    frames = part_frames(F, a.part, Q.cached_frames())[::a.every][:a.n]
    os.makedirs(f'{DIR}/img', exist_ok=True)
    cache = S.student_cache(a.zoom)
    lines = []
    for i in frames:
        d, dv, t = north_up_drone(F, M, int(i), a.gsd)
        e0, n0, e1, n1 = t[0] - HALF, t[1] - HALF, t[0] + HALF, t[1] + HALF
        sat, sv = S.raster(cache, e0, n0, e1, n1, a.gsd)
        if sv.mean() < 0.9:
            continue
        pa, pb = f'{DIR}/img/{i:06d}_drone.png', f'{DIR}/img/{i:06d}_sat.png'
        cv2.imwrite(pa, d)
        cv2.imwrite(pb, sat)
        np.savez(f'{DIR}/img/{i:06d}_box.npz', e0=e0, n1=n1, gsd=a.gsd, valid=dv)
        lines.append(f'{i:06d} {pa} {pb}')
    open(f'{DIR}/pairs.txt', 'w').write('\n'.join(lines) + '\n')
    print(f'{len(lines)} pairs written')


def analyse(a):
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    rows = []
    for line in open(f'{DIR}/pairs.txt'):
        name = line.split()[0]
        p = f'{DIR}/out/{name}.npz'
        if not os.path.exists(p):
            continue
        z = np.load(p)
        ka, kb, c = z['kpts_a'], z['kpts_b'], z['certainty']
        dv = (kb - ka) * a.gsd                               # same north-up box: zero at the truth
        d_en = np.c_[dv[:, 0], -dv[:, 1]]                    # satellite position - drone position (east, north)
        err = np.linalg.norm(d_en, axis=1)
        conf = c >= a.cert
        # per image: robust offset of the confident matches (median), and the share of them near that offset
        off = np.median(d_en[conf], 0) if conf.sum() >= 20 else np.full(2, np.nan)
        near_off = np.linalg.norm(d_en[conf] - off, axis=1) <= a.tol if conf.sum() >= 20 else np.zeros(0, bool)
        good = conf & (err <= a.tol)
        rows.append(dict(frame=int(name), matches=len(ka), confident=int(conf.sum()), good=int(good.sum()),
                         good_share_of_confident=float(good.sum() / max(conf.sum(), 1)),
                         err_median_confident=float(np.median(err[conf])) if conf.any() else np.nan,
                         off_e=float(off[0]), off_n=float(off[1]),
                         consistent_share=float(near_off.mean()) if len(near_off) else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(f'{DIR}/oracle_{a.part}.csv', index=False)
    print(df.describe().T[['mean', '50%']])
    ok = df.confident >= 20
    oe, on = df.off_e[ok], df.off_n[ok]
    me, mn = float(np.median(oe)), float(np.median(on))
    mad = float(np.median(np.hypot(oe - me, on - mn)))
    print(f'offset satellite - truth over {int(ok.sum())} images: median ({me:.2f}, {mn:.2f}) m east-north, '
          f'median distance of the per-image offsets from it {mad:.2f} m, 90th percentile '
          f'{np.percentile(np.hypot(oe - me, on - mn), 90):.2f} m')
    if a.save_shift and a.part == 'tune':
        import json
        json.dump(dict(shift_en=[round(me, 2), round(mn, 2)], images=int(ok.sum()), spread_median_m=round(mad, 2),
                       spread_p90_m=round(float(np.percentile(np.hypot(oe - me, on - mn), 90)), 2),
                       meaning='satellite position minus true drone position of the same ground point (median of the '
                               'per-image RoMa v2 offsets of confident matches, tune part); subtracted from every '
                               'satellite map landmark (calibration of the evaluation, never seen by a method)'),
                  open(f'{OUT}/sat/sat_shift.json', 'w'), indent=1)


def structure(a):
    """Where the confident RoMa matches lie (drone side) and whether each detector fires there."""
    from ellipse_recog.aerial.segments import FEATURES
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    F, M = Frames(), Mount.load()
    fi = {k: i for i, k in enumerate(FEATURES)}
    rng = np.random.default_rng(0)
    cls_counts = dict(roof=0, tree=0, other=0)
    acc = {v: [0, 0, 0, 0, 0] for v in a.variants}       # matches near a landmark, matches, random near, landmarks near a match, landmarks
    n_img = 0
    for line in open(f'{DIR}/pairs.txt'):
        name = line.split()[0]
        p = f'{DIR}/out/{name}.npz'
        if not os.path.exists(p):
            continue
        i = int(name)
        z = np.load(p)
        bx = np.load(f'{DIR}/img/{name}_box.npz')
        g = float(bx['gsd'])
        n = int(round(2 * HALF / g))
        ka, kb, c = z['kpts_a'], z['kpts_b'], z['certainty']
        dv = (kb - ka) * g
        conf = c >= a.cert
        if conf.sum() < 20:
            continue
        off = np.median(dv[conf], 0)
        good = conf & (np.linalg.norm(dv - off, axis=1) <= a.tol)
        ma = ka[good]
        if len(ma) < 10:
            continue
        n_img += 1
        R, t, s = F.true_similarity(i, M, 80.0)

        def to_box(q):
            en = s * q @ R.T                                  # relative to the nadir point (metres)
            return np.c_[en[:, 0] / g + n / 2, n / 2 - en[:, 1] / g]
        # class of each match from the drone segments (CLIP class; inside = within the radius of the segment area)
        d = Q._load(i)
        seg = d['seg']
        prob = Q.clip_prob(i)
        sq = Q.pixels_to_query(seg[:, [fi['cx'], fi['cy']]], d['nadir'], float(d['gsd']))
        sb = to_box(sq)
        rad = np.sqrt(seg[:, fi['area_px']] / np.pi) * float(d['gsd']) * s / g
        roofish = (prob[:, 0] >= 0.5) if prob is not None else np.zeros(len(seg), bool)
        treeish = ((prob[:, 1] >= 0.4) if prob is not None else np.zeros(len(seg), bool)) | (seg[:, fi['exg']] > 15)
        lab = np.full(len(ma), 'other', dtype=object)
        for k in np.argsort(-seg[:, fi['area_px']]):          # smaller segments last (they win)
            if not (roofish[k] or treeish[k]):
                continue
            inside = np.linalg.norm(ma - sb[k], axis=1) <= rad[k]
            lab[inside] = 'roof' if roofish[k] else 'tree'
        for k in cls_counts:
            cls_counts[k] += int((lab == k).sum())
        valid = bx['valid'] if 'valid' in bx.files else np.ones((n, n), bool)
        vy, vx = np.nonzero(valid)
        rnd = np.c_[vx, vy][rng.choice(len(vx), size=min(len(ma), len(vx)), replace=False)] + 0.5
        from scipy.spatial import cKDTree
        for v in a.variants:
            q, _, _ = Q.frame_points(i, V[v])
            if not len(q):
                acc[v][1] += len(ma)
                continue
            lb = to_box(q)
            tl = cKDTree(lb)
            r_px = a.radius / g
            acc[v][0] += int(np.isfinite(tl.query(ma, distance_upper_bound=r_px)[0]).sum())
            acc[v][1] += len(ma)
            acc[v][2] += int(np.isfinite(tl.query(rnd, distance_upper_bound=r_px)[0]).sum()) * len(ma) / max(len(rnd), 1)
            inb = (lb[:, 0] > 0) & (lb[:, 0] < n) & (lb[:, 1] > 0) & (lb[:, 1] < n)
            tm = cKDTree(ma)
            acc[v][3] += int(np.isfinite(tm.query(lb[inb], distance_upper_bound=r_px)[0]).sum())
            acc[v][4] += int(inb.sum())
    tot = sum(cls_counts.values())
    print(f'{n_img} tune images; confident correct RoMa matches by drone segment class: '
          + ', '.join(f'{k} {v / max(tot, 1):.2f}' for k, v in cls_counts.items()) + f' (of {tot})')
    for v, (mn, mt, rn, ln, lt) in acc.items():
        print(f'  {v}: matches with a landmark within {a.radius:g} m {mn / max(mt, 1):.2f} (random points '
              f'{rn / max(mt, 1):.2f}); landmarks with a confident match within {a.radius:g} m {ln / max(lt, 1):.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['prepare', 'analyse', 'structure'])
    ap.add_argument('--variants', nargs='*', default=['seg_roof30', 'cor_roofc', 'seg_tree', 'seg_treec', 'seg_all',
                                                       'kp_superpoint', 'kp_aliked', 'kp_disk'])
    ap.add_argument('--part', default='tune')
    ap.add_argument('--every', type=int, default=4)
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--gsd', type=float, default=0.25)
    ap.add_argument('--zoom', type=int, default=20)
    ap.add_argument('--cert', type=float, default=0.9)
    ap.add_argument('--tol', type=float, default=3.0)
    ap.add_argument('--radius', type=float, default=3.0)
    ap.add_argument('--save-shift', action='store_true')
    a = ap.parse_args()
    {'prepare': prepare, 'analyse': analyse, 'structure': structure}[a.step](a)


if __name__ == '__main__':
    main()
