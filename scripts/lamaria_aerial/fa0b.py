"""Phase 0b found-again study: three feature types of the ground mosaic against the top-down maps (60 s windows,
0.1 m, the four development sequences, pose sources gt and vio). Metric and chance test as in phase 0 (fa_study.py):
the query features are moved by the identity (found) and by 100 random rotations about the window centre with a random
shift of 5-30 m (chance; the same random draws as phase 0); shares are pooled over the query features in summary0b.py.

Variants (rows of OUT0B/fa0b.csv, column ``var``):
  mark   : typed marking landmarks (a0b_feat.markings) of the mosaic (qmask 0: phase 0 mosaic, 1: masked mosaic; qrange
           10: the whole mosaic, 6: only pixels whose best view is within 6 m) against
           the same detector on the orthophoto (map 'ortho'), on the orthophoto with landmarks on LiDAR non-ground
           cells dropped ('ortho_g') and on the LiDAR ground intensity raster ('lidar_int'). fa = same type within r;
           fu = any type within r.
  harris : H02 Harris corners of phase 0 (scale 0.2 m, NMS 1 m, 50,000 per km2 of valid area, no direction) with the
           masks of variant 2: qmask (masked mosaic) x map 'ortho' / 'ortho_g' (the orthophoto with the LiDAR
           non-ground cells invalid; the density counts the ground area).
  lines  : LSD segments (a0b_feat.segments). fa = segment found (direction / offset / 50% overlap) at the three
           tolerances LTOL; map 'ortho' (all segments) or 'ortho_g' (segments with half or more of the length on LiDAR
           ground) ; qmask as above.
  lpts   : points from the segments of 'lines' (ends kind 0, junctions kind 1); fa = same kind within r, fu = any.
Map side: the crop of the window plus 40 m on every side. LiDAR non-ground: nDSM > 0.3 m or building class
(las_mask.py).
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import a0common as ac
import a0b_feat as F
from ellipse_recog.aerial.detectors import corners

OUT0B = ac.MAIN / 'data' / 'work' / 'demos' / 'lamaria_aerial0b'
RADII = (0.3, 0.5, 1.0)
LTOL = ((0.3, 3.0), (0.5, 5.0), (1.0, 5.0))           # (offset m, direction deg) of the segment test
MARGIN = 40.0
H02 = dict(method='harris', scale_m=0.2, nms_m=1.0, density=50000.0)
MK_NEAR = 6                                            # markings: mosaic pixels whose best view is within 6 m


class LidarMask(ac.LidarRaster):
    """Crops of the las_mask.py rasters (ndsm in 5 cm steps, cls) at 0.1 m (nearest), grid of Ortho.crop."""

    def tile(self, e_km, n_km):
        key = (e_km, n_km)
        if key not in self.cache:
            im = cv2.imread(str(OUT0B / 'lidar' / f'{e_km}-{n_km}_{self.kind}.png'), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise FileNotFoundError(key)
            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = im
        return self.cache[key]

    def crop(self, e0, n1, w, h):
        E0 = np.floor(e0 / 0.2 + 1e-6) * 0.2
        N1 = np.ceil(n1 / 0.2 - 1e-6) * 0.2
        w2, h2 = int(np.ceil((e0 + w * 0.1 - E0) / 0.2)) + 1, int(np.ceil((N1 - (n1 - h * 0.1)) / 0.2)) + 1
        out = np.zeros((h2, w2), np.uint8)
        j0, i0 = int(round(E0 / 0.2)), int(round(-N1 / 0.2))
        for ek in range(int(np.floor(E0 / 1000)), int(np.floor((E0 + w2 * 0.2 - 1e-6) / 1000)) + 1):
            for nk in range(int(np.floor((N1 - h2 * 0.2) / 1000)), int(np.floor((N1 - 1e-6) / 1000)) + 1):
                t = self.tile(ek, nk)
                tj0, ti0 = ek * 5000, -(nk + 1) * 5000
                a0, a1 = max(j0, tj0), min(j0 + w2, tj0 + 5000)
                b0, b1 = max(i0, ti0), min(i0 + h2, ti0 + 5000)
                if a0 < a1 and b0 < b1:
                    out[b0 - i0:b1 - i0, a0 - j0:a1 - j0] = t[b0 - ti0:b1 - ti0, a0 - tj0:a1 - tj0]
        up = np.repeat(np.repeat(out, 2, 0), 2, 1)
        dj, di = int(round((e0 - E0) / 0.1)), int(round((N1 - n1) / 0.1))
        return up[di:di + h, dj:dj + w]


def ground_mask(e0, n1, w, h):
    """True = LiDAR ground (not nDSM > 0.3 m, not building); also the cls and ndsm crops."""
    nd = LidarMask('ndsm').crop(e0, n1, w, h)
    cl = LidarMask('cls').crop(e0, n1, w, h)
    return (nd <= 6) & (cl != 6), nd, cl


def to_en(xy, E0, N1, gsd=0.1):
    return np.c_[E0 + gsd * (xy[:, 0] + 0.5), N1 - gsd * (xy[:, 1] + 0.5)]


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def chance_poses(w, samples):
    rng = np.random.default_rng(w['idx'] * 7919 + w['win'])
    poses = [(rot(0.0), np.zeros(2))]
    for _ in range(samples):
        ang = rng.uniform(0, 2 * np.pi)
        bb = rng.uniform(0, 2 * np.pi)
        poses.append((rot(ang), rng.uniform(5, 30) * np.array([np.cos(bb), np.sin(bb)])))
    return poses


def pt_shares(p, qt, mp, mt):
    """Typed (fa) and untyped (fu) found-again shares of points p (types qt) against map points mp (types mt)."""
    out = {}
    tree = cKDTree(mp) if len(mp) else None
    for r in RADII:
        if tree is None:
            out[f'fa{r}'] = out[f'fu{r}'] = 0.0
            continue
        nb = tree.query_ball_point(p, r)
        out[f'fu{r}'] = float(np.mean([len(b) > 0 for b in nb]))
        out[f'fa{r}'] = float(np.mean([bool(np.any(mt[b] == qt[i])) if b else False for i, b in enumerate(nb)]))
    return out


def eval_points(qq, qt, mp, mt, poses, c):
    acc = []
    for R, t in poses:
        acc.append(pt_shares((qq - c) @ R.T + c + t, qt, mp, mt))
    row = dict(acc[0])
    row.update({f'ch_{k}': float(np.mean([x[k] for x in acc[1:]])) for k in acc[0]})
    return row


def eval_segs(qs, ms, poses, c):
    acc = []
    for R, t in poses:
        q = np.c_[(qs[:, :2] - c) @ R.T + c + t, (qs[:, 2:] - c) @ R.T + c + t]
        acc.append({f'fa{o}': F.seg_match(q, ms, a, o) for o, a in LTOL})
    row = dict(acc[0])
    row.update({f'ch_{k}': float(np.mean([x[k] for x in acc[1:]])) for k in acc[0]})
    return row


def seg_en(s, E0, N1, gsd=0.1):
    return np.c_[to_en(s[:, :2] - 0.5, E0, N1, gsd) if len(s) else np.zeros((0, 2)),
                 to_en(s[:, 2:] - 0.5, E0, N1, gsd) if len(s) else np.zeros((0, 2))]


def work(job):
    w, a = job
    O = ac.Ortho()
    LI = ac.LidarRaster('int')
    rows = []
    for src in a.srcs:
        f0 = ac.OUT / 'mosaic' / w['seq'] / 'w60' / f"{w['idx']:03d}_{src}.npz"
        f1 = OUT0B / 'mosaic' / w['seq'] / 'w60' / f"{w['idx']:03d}_{src}.npz"
        if not f0.exists():
            continue
        d0 = np.load(f0)
        if d0['valid'].sum() < 2000:
            continue
        E0, N1 = float(d0['E0']), float(d0['N1'])
        H, W = d0['best'].shape
        mos = {0: (d0['best'], d0['valid'])}
        if f1.exists():
            d1 = np.load(f1)
            assert float(d1['E0']) == E0 and d1['best'].shape == (H, W)
            if d1['valid'].sum() >= 2000:
                mos[1] = (d1['best'], d1['valid'])
        m = int(MARGIN / 0.1)
        oE0, oN1 = E0 - MARGIN, N1 + MARGIN
        try:
            orth = O.crop(oE0, oN1, W + 2 * m, H + 2 * m)
            lint = LI.crop(oE0, oN1, W + 2 * m, H + 2 * m)
            gnd, nd, cl = ground_mask(oE0, oN1, W + 2 * m, H + 2 * m)
        except FileNotFoundError:
            continue
        ones = np.ones(orth.shape, bool)
        c = np.array([E0 + W * 0.05, N1 - H * 0.05])
        poses = chance_poses(w, a.samples)
        # the map at the true place: what the LiDAR says lies under the mosaic footprint
        fp = np.zeros(orth.shape, bool)
        fp[m:m + H, m:m + W] = d0['valid']
        base = dict(seq=w['seq'], idx=w['idx'], src=src, path_m=w.get('path_m', np.nan),
                    area_m2=float(d0['valid'].sum() * 0.01),
                    area_mask_m2=float(mos[1][1].sum() * 0.01) if 1 in mos else np.nan,
                    fp_building=float((cl[fp] == 6).mean()), fp_veg=float(((cl[fp] == 3) & (nd[fp] > 6)).mean()),
                    fp_lowobj=float(((cl[fp] == 1) & (nd[fp] > 6) & (nd[fp] <= 60)).mean()),
                    fp_ground=float(gnd[fp].mean()))
        # ---- map features (once per src)
        ij_ok = lambda xy, msk: msk[np.clip(np.round(xy[:, 1]).astype(int), 0, msk.shape[0] - 1),
                                    np.clip(np.round(xy[:, 0]).astype(int), 0, msk.shape[1] - 1)]
        maps = {}
        if 'mark' in a.vars:
            mo = F.markings(orth, ones)
            ml = F.markings(lint, ones)
            g = ij_ok(mo['xy'], gnd) if len(mo['xy']) else np.zeros(0, bool)
            maps['mark'] = {'ortho': (to_en(mo['xy'], oE0, oN1), mo['type']),
                            'ortho_g': (to_en(mo['xy'][g], oE0, oN1), mo['type'][g]),
                            'lidar_int': (to_en(ml['xy'], oE0, oN1), ml['type'])}
        if 'harris' in a.vars:
            maps['harris'] = {}
            for mv, vm in (('ortho', ones), ('ortho_g', gnd)):
                cc = corners(orth, vm, gsd=0.1, border_m=1.0, **H02)
                maps['harris'][mv] = (to_en(cc['xy'], oE0, oN1), np.zeros(len(cc['xy']), int))
        if 'lines' in a.vars:
            so = F.segments(orth, ones)
            sg = so[F.seg_ground_share(so, gnd) >= 0.5] if len(so) else so
            maps['lines'] = {}
            for mv, s in (('ortho', so), ('ortho_g', sg)):
                lp, lk = F.line_points(s)
                maps['lines'][mv] = (seg_en(s, oE0, oN1), to_en(lp, oE0, oN1), lk)
        # ---- queries
        for qm, (img, val) in mos.items():
            if qm not in a.qmasks:
                continue
            if 'mark' in maps:
                rngm = d0['rng'] if qm == 0 else d1['rng']
                for qr in (10, MK_NEAR):
                    q = F.markings(img, val & (rngm <= qr * 10))
                    qq, qt = to_en(q['xy'], E0, N1), q['type']
                    for mv, (mp, mt) in maps['mark'].items():
                        row = dict(base, var='mark', qmask=qm, qrange=qr, map=mv, n_q=len(qq),
                                   n_q0=int((qt == 0).sum()), n_q1=int((qt == 1).sum()), n_map=len(mp))
                        if len(qq):
                            row.update(eval_points(qq, qt, mp, mt, poses, c))
                        rows.append(row)
            if 'harris' in maps:
                mf = img.astype(np.float32)
                mf[~val] = mf[val].mean()             # as phase 0
                qc = corners(mf, val, gsd=0.1, border_m=1.0, **H02)
                qq = to_en(qc['xy'], E0, N1)
                for mv, (mp, mt) in maps['harris'].items():
                    row = dict(base, var='harris', qmask=qm, map=mv, n_q=len(qq), n_map=len(mp))
                    if len(qq) >= 5:
                        row.update(eval_points(qq, np.zeros(len(qq), int), mp, mt, poses, c))
                    rows.append(row)
            if 'lines' in maps:
                s = F.segments(img, val)
                qs = seg_en(s, E0, N1)
                lp, lk = F.line_points(s)
                qp = to_en(lp, E0, N1)
                for mv, (ms, mp, mk) in maps['lines'].items():
                    row = dict(base, var='lines', qmask=qm, map=mv, n_q=len(qs), n_map=len(ms),
                               len_q=float(np.hypot(qs[:, 2] - qs[:, 0], qs[:, 3] - qs[:, 1]).sum()) if len(qs) else 0.0)
                    if len(qs):
                        row.update(eval_segs(qs, ms, poses, c))
                    rows.append(row)
                    row = dict(base, var='lpts', qmask=qm, map=mv, n_q=len(qp), n_q0=int((lk == 0).sum()),
                               n_q1=int((lk == 1).sum()), n_map=len(mp))
                    if len(qp):
                        row.update(eval_points(qp, lk, mp, mk, poses, c))
                    rows.append(row)
    print(w['seq'], w['idx'], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*', default=ac.SEQS)
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--srcs', nargs='*', default=['gt', 'vio'])
    ap.add_argument('--vars', nargs='*', default=['mark', 'harris', 'lines'])
    ap.add_argument('--qmasks', nargs='*', type=int, default=[0, 1])
    ap.add_argument('--only', nargs='*', type=int, default=None)
    ap.add_argument('--out', default='fa0b.csv')
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    wins = [json.loads(line) for s in a.seqs for line in open(ac.OUT / 'mosaic' / f'windows_{s}.jsonl')]
    jobs = [(w, a) for w in wins if w['win'] == 60 and 'skip' not in w and (a.only is None or w['idx'] in a.only)]
    from multiprocessing import Pool
    with Pool(a.procs) as pool:
        rows = [r for rr in pool.imap(work, jobs) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(OUT0B / a.out, index=False)
    pd.set_option('display.width', 250)
    cols = [k for k in ('n_q', 'n_map', 'fa0.5', 'ch_fa0.5', 'fu0.5', 'ch_fu0.5') if k in df]
    print(df.groupby(['var', 'src', 'qmask', 'map'])[cols].mean().round(3))


if __name__ == '__main__':
    main()
