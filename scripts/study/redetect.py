"""Camera landmark study, step C1: which camera landmarks are found again from another drive.

Diagnosis on the validation split with ground truth. Landmarks come from ``camera_landmarks.py``
(``camlm/lm/<type>.npz``). Both sides are put into the map frame with the ground-truth poses.

Map sides:
- ``M1``: landmarks of the same type and selection from the map images (map sequence, frames within
  100 m of a validation query), with LiDAR depth (``lidar``) or with monocular depth at the per-image
  median LiDAR scale (``mono``); observations merged greedily within 0.5 m (nearest observation
  first), kept if seen in at least two map frames.
- ``M2``: the LiDAR object map of ``ours`` (68,699 objects, 360-degree LiDAR, independent of the
  driving direction of the map drive).

Query depth sources: ``lidar`` (projected LiDAR points), ``mono`` (monocular depth times the
per-image median LiDAR / model ratio), ``monoraw`` (model scale).

Per query image: number of landmarks within 60 m; share with a map landmark within 0.5, 0.8, 1.5 m
(3D) and within 5% of the landmark's depth; chance level = the same share after a rigid random
shift of the image's landmarks by 3-8 m in the ground plane (mean of 10 shifts per image); re-found
count above chance = found - chance count at 0.8 m.

Usage: ``env -u PYTHONPATH uv run python scripts/study/redetect.py all`` reproduces every table
(``main``, ``classes``, ``attr``, ``monoerr``, ``tuples``, ``figures``, ``words`` one by one).
Tables: ``camlm/results/*.csv``; figures: ``camlm/figures/``.
"""
from __future__ import annotations

import argparse
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camlm  # noqa: E402
from camera_landmarks import (ESTIMATORS, MOVABLE, ROAD, SIGN, SKY, SOURCES, STATIC_OBJ, STRUCT,  # noqa: E402
                              THIN, VEG)

OUT = camlm.ROOT / 'results'
FIG = camlm.ROOT / 'figures'
RADII = (0.5, 0.8, 1.5)
THR = ('0.5', '0.8', '1.5', 'rel')
REL = 0.05
MERGE_R, MIN_OBS = 0.5, 2
N_SHIFT = 10
MAX_RANGE = 60.0
SPAN = 30.0
MAP_ANCHORS, QUERY_ANCHORS = 1000, 150   # 4-subset counts estimated from this many random anchors above that size
ROUTE_M = 7856.0
IMG_AREA = camlm.WORK_HW[0] * camlm.WORK_HW[1]
_LABELS = None


def labels():
    global _LABELS
    if _LABELS is None:
        from transformers import AutoConfig
        from ellipse_recog.landmarks import appearance  # noqa: F401  (HF_HOME under WORK_ROOT)
        from camera_landmarks import M2F
        _LABELS = {int(k): v for k, v in AutoConfig.from_pretrained(M2F).id2label.items()}
    return _LABELS


# ---- landmark variants: (type file, selection) ------------------------------------------------
NOT_LM = SKY | {64}


def _cls(z, s):
    return np.isin(z['cls'], list(s))


def _all(z):
    return np.ones(len(z['frame']), bool)


VARIANTS = {
    # Segment Anything masks (user idea 1: drop movable classes, keep the rest)
    'sam_all': ('sam', lambda z: ~_cls(z, NOT_LM)),
    'sam_static': ('sam', lambda z: ~_cls(z, NOT_LM | MOVABLE)),
    'sam_static_small': ('sam', lambda z: ~_cls(z, NOT_LM | MOVABLE) & (z['area'] < 0.02 * IMG_AREA) & ~z['border']),
    'sam_thin_sign': ('sam', lambda z: _cls(z, THIN | SIGN)),
    # Mask2Former (Mapillary Vistas) segments
    'sem_all': ('sem', lambda z: ~_cls(z, NOT_LM)),
    'sem_static': ('sem', lambda z: ~_cls(z, NOT_LM | MOVABLE)),
    'sem_static_small': ('sem', lambda z: ~_cls(z, NOT_LM | MOVABLE) & (z['area'] < 0.02 * IMG_AREA) & ~z['border']),
    'sem_obj': ('sem', lambda z: _cls(z, THIN | SIGN | STATIC_OBJ)),
    'sem_thin': ('sem', lambda z: _cls(z, THIN)),
    'sem_sign': ('sem', lambda z: _cls(z, SIGN)),
    # SuperPoint corners restricted by class / segment
    'corners_all': ('corners', lambda z: ~_cls(z, NOT_LM)),
    'corners_static': ('corners', lambda z: ~_cls(z, NOT_LM | MOVABLE | VEG)),
    'corners_struct': ('corners', lambda z: _cls(z, THIN | SIGN | STATIC_OBJ | STRUCT)),
    'corners_thin_sign': ('corners', lambda z: _cls(z, THIN | SIGN)),
    'corners_smallseg': ('corners', lambda z: ~_cls(z, NOT_LM | MOVABLE | VEG) & (z['stab'] > 0) & (z['stab'] < 0.005 * IMG_AREA)),
    # ground marks
    'ground_all': ('ground', _all),
    'ground_ends': ('ground', lambda z: z['stab'] < 2),
    'ground_compact': ('ground', lambda z: z['stab'] >= 2),
    # vertical edges (facades, poles, posts, trunks); not in the brief, added as the facade candidate
    'vlines_all': ('vlines', lambda z: ~_cls(z, NOT_LM)),
    'vlines_static': ('vlines', lambda z: ~_cls(z, NOT_LM | MOVABLE)),
    # reference: the present mono_objects (mono sources) and LiDAR objects of the camera view (lidar source)
    'monoobj': ('monoobj', _all),
}
POINT_TYPES = {'corners', 'ground', 'monoobj'}
CONFIGS = [  # (map side, map source, query source)
    ('M1', 'lidar', 'lidar'), ('M1', 'lidar', 'mono'), ('M1', 'lidar', 'monoraw'), ('M1', 'mono', 'mono'),
    ('M2', None, 'lidar'), ('M2', None, 'mono'), ('M2', None, 'monoraw'),
]


def estimators_for(t):
    return ('median',) if t in POINT_TYPES else ESTIMATORS


class Data:
    def __init__(self):
        self.df = camlm.frames()
        self.T = camlm.poses(self.df)
        self.cache = {}
        self.role = self.df['role'].values
        self.set = self.df['set'].values
        self.group = np.where(self.df['set'].isin(['C', 'D']), self.df['set'] + ':' + self.df['condition'], self.df['set'])
        self.qframes = np.flatnonzero(self.role == 'query')

    def lm(self, t):
        if t not in self.cache:
            self.cache[t] = dict(np.load(camlm.ROOT / 'lm' / f'{t}.npz'))
        return self.cache[t]

    def positions(self, z, sel, src, est):
        """Map-frame positions, camera depth, frame and row index of the selected rows with a valid
        position within MAX_RANGE."""
        si, ei = SOURCES.index(src), ESTIMATORS.index(est)
        p = z['pos'][sel, si, ei].astype(np.float64)
        zm = z['zmed'][sel, si].astype(np.float64)
        if est in ('gfoot', 'gmid'):               # depth of the foot point
            zm = np.where(np.isfinite(p).all(1), np.linalg.norm(p[:, :2], axis=1), np.nan)
        f = z['frame'][sel]
        ok = np.isfinite(p).all(1) & np.isfinite(zm) & (zm > 0)
        r = np.full(len(p), np.inf)
        r[ok] = np.linalg.norm(p[ok, :2], axis=1)                 # LiDAR frame range
        ok &= r < MAX_RANGE
        idx = np.flatnonzero(sel)[ok]
        p, zm, f = p[ok], zm[ok], f[ok]
        out = np.empty_like(p)
        for k in np.unique(f):
            m = f == k
            out[m] = camlm.to_map(p[m], self.T[k])
        return out, zm, f, idx


_M2 = None


def m2_map():
    """The LiDAR object map of ``ours``: positions, size and raw extents recovered from ``geom``
    (the eigenvalue ratios sum to one before the vector is normalised, so their sum gives the norm)."""
    global _M2
    if _M2 is None:
        from ellipse_recog.api import make_method
        from ellipse_recog.boreas.paths import REPO, work_root
        from ellipse_recog.eval.runner import RunConfig, map_workdir
        from ellipse_recog.landmarks.map import LandmarkMap
        cfg = RunConfig.load(REPO / 'configs/boreas/main.toml')
        params = dict(cfg.methods['ours'])
        m = make_method(params.pop('method'), params)
        lm = LandmarkMap.load(map_workdir(m, cfg.map_split, work_root()) / 'landmarks.npz')
        g = lm.features['geom'].astype(np.float64)
        norm = 1.0 / np.clip(g[:, 3:6].sum(1), 1e-6, None)
        _M2 = dict(xyz=lm.xyz.astype(np.float64), size=lm.size, major=np.expm1(g[:, 0] * norm),
                   minor=np.expm1(g[:, 1] * norm), ez=np.expm1(g[:, 2] * norm), n_obs=lm.n_obs, tree=cKDTree(lm.xyz))
    return _M2


_MAPS = {}


def merged_map(D: Data, t, sel, src, est):
    import hashlib
    key = (t, hashlib.sha1(np.packbits(sel).tobytes()).hexdigest(), src, est)
    if key not in _MAPS:
        _MAPS[key] = _merged_map(D, t, sel, src, est)
    return _MAPS[key]


def _merged_map(D: Data, t, sel, src, est):
    from ellipse_recog.landmarks.map import merge
    msel = sel & (D.role[D.lm(t)['frame']] == 'map')
    p, zm, f, _ = D.positions(D.lm(t), msel, src, est)
    if len(p) < 2:
        return None, 0
    xyz, *_ = merge(p, -zm, np.zeros(len(p)), {}, f, MERGE_R, MIN_OBS)
    return xyz, len(p)


def map_tree(D, t, sel, side, msrc, est):
    if side == 'M2':
        m2 = m2_map()
        return m2['tree'], len(m2['xyz']), 0
    xyz, nobs = merged_map(D, t, sel, msrc, est)
    if xyz is None or len(xyz) < 10:
        return None, 0, nobs
    return cKDTree(xyz), len(xyz), nobs


def shifts(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, (n, N_SHIFT))
    r = rng.uniform(3, 8, (n, N_SHIFT))
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], -1)


def measure(D: Data, t, sel, qsrc, est, tree) -> pd.DataFrame:
    """One row per query landmark: nearest map landmark, found flags, chance probabilities."""
    z = D.lm(t)
    p, zm, f, idx = D.positions(z, sel & (D.role[z['frame']] == 'query'), qsrc, est)
    sh = shifts(len(D.df))
    d, nn = tree.query(p) if len(p) else (np.zeros(0), np.zeros(0, int))
    lim = np.c_[np.tile(RADII, (len(p), 1)), REL * zm]
    hit = d[:, None] <= lim
    ch = np.zeros((len(p), len(THR)))
    for k in range(N_SHIFT):
        dc, _ = tree.query(p + sh[f, k]) if len(p) else (np.zeros(0), None)
        ch += dc[:, None] <= lim
    ch /= N_SHIFT
    out = pd.DataFrame({'frame': f, 'row': idx, 'dist': d, 'nn': nn, 'depth': zm,
                        'x': p[:, 0], 'y': p[:, 1], 'z': p[:, 2]})
    for j, name in enumerate(THR):
        out[f'hit_{name}'] = hit[:, j]
        out[f'ch_{name}'] = ch[:, j]
    out['group'] = D.group[f]
    out['set'] = D.set[f]
    return out


def per_image(D: Data, lmk: pd.DataFrame) -> pd.DataFrame:
    agg = {'n': ('dist', 'size'), 'depth_med': ('depth', 'median')}
    for name in THR:
        agg[f'f_{name}'] = (f'hit_{name}', 'sum')
        agg[f'c_{name}'] = (f'ch_{name}', 'sum')
    img = lmk.groupby('frame').agg(**agg).reindex(D.qframes)
    img['n'] = img['n'].fillna(0).astype(int)
    img[[c for c in img if c.startswith(('f_', 'c_'))]] = img[[c for c in img if c.startswith(('f_', 'c_'))]].fillna(0)
    img['group'], img['set'] = D.group[D.qframes], D.set[D.qframes]
    return img.reset_index()


GROUPS = {'same (A, C)': ['A', 'C'], 'opposite (B, B2, D)': ['B', 'B2', 'D'], 'opposite w/o B2': ['B', 'D']}


def summarise(img: pd.DataFrame) -> list[dict]:
    out = []
    groups = {k: img['set'].isin(v) for k, v in GROUPS.items()}
    for g in sorted(img['group'].unique()):
        groups[g] = img['group'] == g
    for gname, mask in groups.items():
        g = img[mask]
        if not len(g):
            continue
        n = g['n'].values
        has = n > 0
        r = dict(group=gname, images=len(g), n_med=float(np.median(n)), n_p10=float(np.percentile(n, 10)),
                 n_p90=float(np.percentile(n, 90)), depth_med=float(np.nanmedian(g['depth_med'])) if has.any() else np.nan)
        for name in THR:
            fh, ch = g[f'f_{name}'].values, g[f'c_{name}'].values
            r[f'share_{name}'] = float(fh.sum() / max(n.sum(), 1))
            r[f'chance_{name}'] = float(ch.sum() / max(n.sum(), 1))
            r[f'share_med_{name}'] = float(np.median(fh[has] / n[has])) if has.any() else np.nan
        ex = g['f_0.8'].values - g['c_0.8'].values
        r['refound_med'] = float(np.median(ex))
        for k in (4, 8, 12, 20):
            r[f'img_ge{k}'] = float(np.mean(ex >= k))
        out.append(r)
    return out


# ---- main table ---------------------------------------------------------------------------------
def run_main(D: Data, variants=None):
    rows, imgs = [], []
    for v in variants or VARIANTS:
        t, fsel = VARIANTS[v]
        sel = fsel(D.lm(t))
        for est in estimators_for(t):
            for side, msrc, qsrc in CONFIGS:
                if t == 'monoobj' and side == 'M1' and msrc == 'mono' and qsrc != 'mono':
                    continue
                t0 = time.time()
                tree, nmap, nobs = map_tree(D, t, sel, side, msrc, est)
                if tree is None:
                    continue
                lmk = measure(D, t, sel, qsrc, est, tree)
                img = per_image(D, lmk)
                key = dict(variant=v, est=est, map=side, map_src=msrc or 'lidar_obj', query_src=qsrc)
                imgs.append(img.assign(**key))
                for r in summarise(img):
                    g = lmk[lmk['set'].isin(GROUPS[r['group']])] if r['group'] in GROUPS else lmk[lmk['group'] == r['group']]
                    dq = np.percentile(g['depth'], [10, 50, 90]) if len(g) else [np.nan] * 3
                    rows.append(dict(**key, map_landmarks=nmap, map_obs=nobs, **r, range_p10=dq[0], range_p50=dq[1],
                                     range_p90=dq[2]))
                print(f'{v:18s} {est:6s} {side} {msrc or "-":5s} {qsrc:7s} map {nmap:6d} {time.time() - t0:.1f} s', flush=True)
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = '' if variants is None else '_' + '_'.join(variants)
    res.to_csv(OUT / f'main_all{tag}.csv', index=False, float_format='%.4f')
    pd.concat(imgs).to_csv(OUT / f'per_image{tag}.csv.gz', index=False, float_format='%.3f')
    if variants is None:
        pass_table(res)
    return res


def pass_table(res: pd.DataFrame):
    """The agreed criterion in the opposite direction (B, B2, D): median landmarks per image >= 40,
    median share found within 0.8 m >= 40%, chance level at most half of the pooled share."""
    o = res[res['group'] == 'opposite (B, B2, D)'].copy()
    key = ['variant', 'est', 'map', 'map_src', 'query_src']
    s = res[res['group'] == 'same (A, C)'][key + ['n_med', 'share_0.8', 'chance_0.8', 'refound_med']]
    s = s.rename(columns={c: f'same_{c}' for c in ['n_med', 'share_0.8', 'chance_0.8', 'refound_med']})
    o['pass'] = (o['n_med'] >= 40) & (o['share_med_0.8'] >= 0.40) & (o['chance_0.8'] <= 0.5 * o['share_0.8'])
    o = o.merge(s, on=key, how='left')
    cols = key + ['map_landmarks', 'n_med', 'n_p10', 'n_p90', 'range_p10', 'range_p50', 'range_p90', 'share_0.5', 'share_0.8', 'share_1.5',
                  'share_rel', 'share_med_0.8', 'chance_0.5', 'chance_0.8', 'chance_1.5', 'chance_rel', 'refound_med',
                  'img_ge4', 'img_ge8', 'img_ge12', 'img_ge20', 'pass', 'same_n_med', 'same_share_0.8',
                  'same_chance_0.8', 'same_refound_med']
    o[cols].to_csv(OUT / 'pass_opposite.csv', index=False, float_format='%.3f')
    return o[cols]


# ---- breakdowns by class, size, height, depth ------------------------------------------------------
def frame_ground_z(D: Data):
    """Height of the road below the LiDAR per frame (median z of LiDAR points on road classes within 20 m)."""
    p = OUT / 'frame_ground_z.npy'
    if p.exists():
        return np.load(p)
    gz = np.full(len(D.df), np.nan)
    for i, uid in enumerate(D.df['uid']):
        z = np.load(camlm.cache('lidar', uid))
        s = np.load(camlm.cache('sem', uid))['sem']
        H, W = camlm.FULL_HW
        u = np.minimum((z['uv'][:, 0] * camlm.WORK_HW[1] / W).astype(int), camlm.WORK_HW[1] - 1)
        v = np.minimum((z['uv'][:, 1] * camlm.WORK_HW[0] / H).astype(int), camlm.WORK_HW[0] - 1)
        m = np.isin(s[v, u], list(ROAD)) & (np.linalg.norm(z['xyz'][:, :2], axis=1) < 20)
        if m.sum() > 20:
            gz[i] = np.median(z['xyz'][m, 2])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(p, gz)
    return gz


BREAK = [  # (variant, estimator, map side, map source, query source)
    ('sam_all', 'median', 'M1', 'lidar', 'lidar'), ('sam_all', 'gfoot', 'M1', 'lidar', 'lidar'),
    ('sam_all', 'median', 'M1', 'mono', 'mono'), ('sam_all', 'gfoot', 'M1', 'mono', 'mono'),
    ('sam_all', 'median', 'M2', None, 'lidar'), ('sam_all', 'gmid', 'M2', None, 'lidar'), ('sam_all', 'gmid', 'M2', None, 'mono'),
    ('sem_all', 'median', 'M1', 'lidar', 'lidar'), ('sem_all', 'gfoot', 'M1', 'lidar', 'lidar'),
    ('sem_all', 'median', 'M1', 'mono', 'mono'), ('sem_all', 'gfoot', 'M1', 'mono', 'mono'), ('sem_all', 'gfoot', 'M1', 'lidar', 'mono'),
] + [('sem_all', e, 'M2', None, q) for q in ('lidar', 'mono') for e in ('median', 'foot', 'center', 'mid', 'gmid')] + [
    ('corners_all', 'median', 'M1', 'lidar', 'lidar'), ('corners_all', 'median', 'M1', 'mono', 'mono'),
    ('corners_all', 'median', 'M2', None, 'lidar'),
    ('vlines_all', 'mid', 'M1', 'lidar', 'lidar'), ('vlines_all', 'gfoot', 'M1', 'mono', 'mono'), ('vlines_all', 'median', 'M2', None, 'lidar'),
    ('ground_all', 'median', 'M1', 'lidar', 'lidar'), ('ground_all', 'median', 'M1', 'mono', 'mono'),
]


def _rates(g):
    n = len(g)
    return pd.Series({'landmarks': n, 'images': g['frame'].nunique(), 'share_0.8': g['hit_0.8'].mean(),
                      'chance_0.8': g['ch_0.8'].mean(), 'excess_0.8': g['hit_0.8'].mean() - g['ch_0.8'].mean(),
                      'share_1.5': g['hit_1.5'].mean(), 'chance_1.5': g['ch_1.5'].mean(),
                      'share_rel': g['hit_rel'].mean(), 'chance_rel': g['ch_rel'].mean()})


def breakdowns(D: Data):
    lab = labels()
    gz = frame_ground_z(D)
    cls_rows, bin_rows = [], []
    for v, est, side, msrc, qsrc in BREAK:
        t, fsel = VARIANTS[v]
        z = D.lm(t)
        sel = fsel(z)
        tree, nmap, _ = map_tree(D, t, sel, side, msrc, est)
        L = measure(D, t, sel, qsrc, est, tree)
        L['direction'] = np.where(L['set'].isin(['B', 'B2', 'D']), 'opposite', 'same')
        L['cls'] = [lab.get(int(c), str(c)) for c in z['cls'][L['row']]]
        L['area_bin'] = pd.cut(z['area'][L['row']], [-1, 0, 100, 500, 2000, 10000, 1e9],
                               labels=['point', '<100', '100-500', '500-2k', '2k-10k', '>10k'])
        L['depth_bin'] = pd.cut(L['depth'], [0, 10, 20, 30, 45, 60, 1e9], labels=['<10', '10-20', '20-30', '30-45', '45-60', '>60'])
        # height of the median 3D point (LiDAR frame) above the frame's road level
        hz = z['pos'][L['row'], SOURCES.index(qsrc), 0, 2] - gz[L['frame']]
        L['height_bin'] = pd.cut(hz, [-1e9, 0.3, 1.0, 2.0, 4.0, 8.0, 1e9], labels=['<0.3', '0.3-1', '1-2', '2-4', '4-8', '>8'])
        if t == 'sam':
            L['score_bin'] = pd.cut(z['score'][L['row']], [0, 0.9, 0.95, 0.98, 2], labels=['<0.90', '0.90-0.95', '0.95-0.98', '>0.98'])
        if t == 'ground':
            L['kind'] = np.array(['near end', 'far end', 'compact', 'manhole/basin'])[z['stab'][L['row']].astype(int)]
        key = dict(variant=v, est=est, map=side, map_src=msrc or 'lidar_obj', query_src=qsrc)
        for (d, c), g in L.groupby(['direction', 'cls']):
            cls_rows.append(dict(**key, direction=d, cls=c, **_rates(g)))
        for col in ['area_bin', 'depth_bin', 'height_bin', 'score_bin', 'kind']:
            if col not in L:
                continue
            for (d, b), g in L.groupby(['direction', col], observed=True):
                bin_rows.append(dict(**key, direction=d, by=col.replace('_bin', ''), bin=str(b), **_rates(g)))
        print(f'breakdown {v} {est} {side} {qsrc}', flush=True)
    c = pd.DataFrame(cls_rows)
    c = c[c['landmarks'] >= 20]
    c.to_csv(OUT / 'classes.csv', index=False, float_format='%.3f')
    pd.DataFrame(bin_rows).to_csv(OUT / 'bins.csv', index=False, float_format='%.3f')


# ---- monocular position error against the LiDAR position of the same landmark ----------------------------
ERR = [('sem_thin', 'median'), ('sem_thin', 'gfoot'), ('sem_obj', 'median'), ('sem_obj', 'gfoot'),
       ('sem_static_small', 'median'), ('sam_static_small', 'median'), ('sam_static_small', 'gfoot'),
       ('corners_static', 'median'), ('vlines_all', 'median'), ('vlines_all', 'gfoot'), ('ground_all', 'median')]


def mono_error(D: Data):
    """Per landmark with both a LiDAR and a monocular position (same estimator): distance between the
    two (3D and ground plane) and the relative depth difference, by driving direction and depth."""
    rows = []
    for v, est in ERR:
        t, fsel = VARIANTS[v]
        z = D.lm(t)
        sel = fsel(z)
        ei = ESTIMATORS.index(est)
        pl, pm, pr = (z['pos'][sel, SOURCES.index(s_), ei].astype(np.float64) for s_ in SOURCES)
        zl = z['zmed'][sel, 0].astype(np.float64)
        f = z['frame'][sel]
        ok = np.isfinite(pl).all(1) & np.isfinite(pm).all(1) & (np.linalg.norm(pl[:, :2], axis=1) < MAX_RANGE)
        rng = np.linalg.norm(pl[:, :2], axis=1)
        d3 = np.linalg.norm(pm - pl, axis=1)
        dxy = np.linalg.norm(pm[:, :2] - pl[:, :2], axis=1)
        draw = np.linalg.norm(pr - pl, axis=1)
        rel = np.abs(np.linalg.norm(pm[:, :2], axis=1) / np.maximum(rng, 1e-6) - 1)
        role = np.where(D.role[f] == 'map', 'map', np.where(np.isin(D.set[f], ['B', 'B2', 'D']), 'opposite', 'same'))
        dbin = pd.cut(rng, [0, 10, 20, 30, 45, 60], labels=['<10', '10-20', '20-30', '30-45', '45-60'])
        for (r_, b), idx in pd.Series(np.arange(len(f))[ok]).groupby([role[ok], np.asarray(dbin)[ok]]):
            i = idx.values
            rows.append(dict(variant=v, est=est, frames=r_, depth_bin=b, landmarks=len(i), err3d_med=np.median(d3[i]),
                             err3d_p75=np.percentile(d3[i], 75), errxy_med=np.median(dxy[i]),
                             within_0p8=np.mean(d3[i] <= 0.8), rel_range_err_med=np.median(rel[i]),
                             err3d_raw_med=np.median(draw[i])))
        for r_ in np.unique(role[ok]):
            i = np.flatnonzero(ok & (role == r_))
            rows.append(dict(variant=v, est=est, frames=r_, depth_bin='all', landmarks=len(i), err3d_med=np.median(d3[i]),
                             err3d_p75=np.percentile(d3[i], 75), errxy_med=np.median(dxy[i]),
                             within_0p8=np.mean(d3[i] <= 0.8), rel_range_err_med=np.median(rel[i]),
                             err3d_raw_med=np.median(draw[i])))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'mono_error.csv', index=False, float_format='%.3f')
    return r


# ---- M2: attribute agreement (thin and tall vs wide) ---------------------------------------------
ATTR = [('sem_obj', 'gmid'), ('sem_obj', 'median'), ('sem_thin', 'gmid'), ('sem_static_small', 'gmid'),
        ('sam_static_small', 'gmid'), ('sam_static_small', 'median')]


def attr_agreement(D: Data):
    """For camera landmarks within 0.8 m of a LiDAR map object: does 'thin and tall' agree?
    Camera: metric height / width of the mask (pixel extents at the landmark depth) > 2.
    LiDAR: vertical extent / major horizontal extent of the object > 2. Compared for true matches
    (ground-truth pose) and chance matches (landmarks shifted by 3-8 m)."""
    m2 = m2_map()
    rows = []
    for v, est in ATTR:
        t, fsel = VARIANTS[v]
        z = D.lm(t)
        sel = fsel(z)
        for qsrc in ('lidar', 'mono'):
            si = SOURCES.index(qsrc)
            p, zm, f, idx = D.positions(z, sel & (D.role[z['frame']] == 'query'), qsrc, est)
            depth = z['zmed'][idx, si].astype(np.float64)
            if est in ('gfoot', 'gmid'):
                depth = zm
            Kd = camlm.work_K(np.loadtxt(camlm.bp.boreas_root() / camlm.bp.MAP_SEQUENCE / 'calib' / 'P_camera.txt')[:3, :3])
            w = z['ext_px'][idx, 0] * depth / Kd[0, 0]
            h = z['ext_px'][idx, 1] * depth / Kd[1, 1]
            cam_thin = h > 2 * w
            sh = shifts(len(D.df))
            for kind, pts in (('true', p), ('chance', p + sh[f, 0])):
                d, nn = m2['tree'].query(pts)
                m = d <= 0.8
                lid_thin = m2['ez'][nn] > 2 * m2['major'][nn]
                agree = cam_thin == lid_thin
                opp = np.isin(D.set[f], ['B', 'B2', 'D'])
                for dname, dm in (('same', ~opp), ('opposite', opp)):
                    mm = m & dm
                    if not mm.any():
                        continue
                    lr = np.log(np.clip(h[mm], 0.05, None) / np.clip(w[mm], 0.05, None))
                    ll = np.log(np.clip(m2['ez'][nn[mm]], 0.05, None) / np.clip(m2['major'][nn[mm]], 0.05, None))
                    rows.append(dict(variant=v, est=est, query_src=qsrc, direction=dname, matches=kind,
                                     landmarks=int(dm.sum()), matched=int(mm.sum()), matched_share=float(mm.sum() / max(dm.sum(), 1)),
                                     agree=float(agree[mm].mean()), cam_thin=float(cam_thin[mm].mean()),
                                     lidar_thin=float(lid_thin[mm].mean()),
                                     both_thin=float((cam_thin & lid_thin)[mm].mean()),
                                     kept_if_agree=float((agree & mm).sum() / max(dm.sum(), 1)),
                                     corr_log_ratio=float(np.corrcoef(lr, ll)[0, 1]) if mm.sum() > 3 else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'm2_attributes.csv', index=False, float_format='%.3f')
    return r


# ---- dense tuple feasibility ------------------------------------------------------------------------
def k4_count(P: np.ndarray, span=SPAN, anchors=None, seed=0):
    """Number of 4-subsets with every pairwise distance <= span (4-cliques of the distance graph).
    Every 4-clique contains 4 anchors: total = sum_i triangles(neighbourhood(i)) / 4. With ``anchors``
    (a number), the sum is estimated from that many random anchors."""
    import torch
    n = len(P)
    if n < 4:
        return 0.0
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tree = cKDTree(P)
    nbrs = tree.query_ball_point(P, span)
    ids = np.arange(n)
    if anchors is not None and anchors < n:
        ids = np.random.default_rng(seed).choice(n, anchors, replace=False)
    total = 0.0
    Pt = torch.as_tensor(P, dtype=torch.float32, device=dev)
    for i in ids:
        nb = np.asarray(nbrs[i])
        nb = nb[nb != i]
        if len(nb) < 3:
            continue
        x = Pt[nb]
        A = (torch.cdist(x, x) <= span).float()
        A.fill_diagonal_(0)
        total += float((A @ A * A).sum()) / 6.0
    return total / 4.0 * (n / len(ids))


def tuples(D: Data, variants=None):
    """Per query image: 4-subsets (span <= 30 m) of the re-found landmarks (the true tuple matches if
    both sides enumerate every 4-subset), all query 4-subsets, and the 4-subsets of the whole map
    (M1 map extrapolated from the validation region to the 7.9 km route; M2 counted on the map)."""
    rows, img_rows = [], []
    df = D.df
    mapdf = df[df['role'] == 'map'].sort_values('s')
    ds = np.diff(mapdf['s'].values)
    covered = float(ds[ds < 20].sum())                    # route length covered by the selected map frames
    for v, est, side, msrc, qsrc in variants:
        t, fsel = VARIANTS[v]
        sel = fsel(D.lm(t))
        tree, nmap, _ = map_tree(D, t, sel, side, msrc, est)
        L = measure(D, t, sel, qsrc, est, tree)
        if side == 'M1':
            xyz = tree.data
            mt = k4_count(xyz, anchors=MAP_ANCHORS) * ROUTE_M / covered
        else:
            mt = k4_count(m2_map()['xyz'], anchors=MAP_ANCHORS)
        for k in D.qframes:
            g = L[L['frame'] == k]
            P = g[['x', 'y', 'z']].values
            R = P[g['hit_0.8'].values]
            img_rows.append(dict(variant=v, est=est, map=side, map_src=msrc or 'lidar_obj', query_src=qsrc, frame=k,
                                 set=D.set[k], group=D.group[k],
                                 n=len(P), refound=len(R), refound_tuples=k4_count(R, anchors=QUERY_ANCHORS),
                                 query_tuples=k4_count(P, anchors=QUERY_ANCHORS),
                                 chance_refound=float(g['ch_0.8'].sum())))
        im = pd.DataFrame([r for r in img_rows if r['variant'] == v and r['est'] == est and r['map'] == side
                           and r['map_src'] == (msrc or 'lidar_obj') and r['query_src'] == qsrc])
        for gname, sets in GROUPS.items():
            g = im[im['set'].isin(sets)]
            rows.append(dict(variant=v, est=est, map=side, map_src=msrc or 'lidar_obj', query_src=qsrc, group=gname,
                             images=len(g), map_landmarks=nmap, map_tuples_route=mt, covered_m=covered,
                             refound_med=float(g['refound'].median()), refound_tuples_med=float(g['refound_tuples'].median()),
                             refound_tuples_p90=float(g['refound_tuples'].quantile(0.9)),
                             img_zero_refound_tuples=float((g['refound_tuples'] == 0).mean()),
                             query_tuples_med=float(g['query_tuples'].median()),
                             query_tuples_p90=float(g['query_tuples'].quantile(0.9)),
                             img_zero_query_tuples=float((g['query_tuples'] == 0).mean())))
        print(f'tuples {v} {est} {side} {qsrc}: map tuples (route) {mt:.3g}', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'tuples.csv', index=False, float_format='%.4g')
    pd.DataFrame(img_rows).to_csv(OUT / 'tuples_per_image.csv', index=False, float_format='%.4g')


# ---- overlays ---------------------------------------------------------------------------------------
FIG_TYPES = [  # (variant, estimator, colour of the marker outline)
    ('sem_obj', 'median', (255, 255, 255)), ('sam_static_small', 'median', (0, 200, 255)),
    ('corners_struct', 'median', (255, 0, 255)), ('ground_all', 'median', (255, 255, 0))]


def pick_pairs(D: Data, n_pairs=4):
    """Places seen in both directions: (same-direction query, opposite-direction query) within 12 m."""
    q = D.df[D.df['role'] == 'query']
    out = []
    for same, opp in (('A', 'B'), ('A', 'B'), ('A', 'B2'), ('C', 'D')):
        a = q[q['set'] == same]
        b = q[q['set'] == opp]
        if opp == 'D':                                   # same session on both sides: same conditions
            near = [(c, np.linalg.norm(a[a['condition'] == c][['x', 'y']].values[:, None]
                                       - b[b['condition'] == c][['x', 'y']].values[None], axis=2).min())
                    for c in ('summer', 'rain', 'snow', 'night')]
            c = min(near, key=lambda x: x[1])[0]
            a, b = a[a['condition'] == c], b[b['condition'] == c]
        d = np.linalg.norm(a[['x', 'y']].values[:, None] - b[['x', 'y']].values[None], axis=2)
        used = {i for pair in out for i in pair}
        order = np.argsort(d, axis=None)
        for k in order:
            i, j = np.unravel_index(k, d.shape)
            ia, ib = a.index[i], b.index[j]
            if ia in used or ib in used or d[i, j] > 25:
                continue
            if any(np.linalg.norm(D.df.loc[ia, ['x', 'y']].values - D.df.loc[x, ["x", "y"]].values) < 30 for x, _ in out):
                continue
            out.append((ia, ib))
            break
    return out[:n_pairs]


def figures(D: Data):
    import cv2
    FIG.mkdir(parents=True, exist_ok=True)
    L = camlm.Loader()
    meas = {}
    for qsrc in ('lidar', 'mono'):
        for v, est, col in FIG_TYPES:
            t, fsel = VARIANTS[v]
            sel = fsel(D.lm(t))
            tree, _, _ = map_tree(D, t, sel, 'M1', 'lidar', est)
            m = measure(D, t, sel, qsrc, est, tree)
            m2 = measure(D, t, sel, qsrc, est, m2_map()['tree'])
            m['hit_m2'] = m2['hit_0.8'].values
            meas[(qsrc, v)] = (t, m)
    for pi, pair in enumerate(pick_pairs(D)):
        for k in pair:
            row = D.df.loc[k]
            img = L.image(row)
            s = 0.5
            im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            panels = []
            for qsrc in ('lidar', 'mono'):
                canvas = im.copy()
                txt = []
                for v, est, col in FIG_TYPES:
                    t, m = meas[(qsrc, v)]
                    g = m[m['frame'] == k]
                    z = D.lm(t)
                    uv = z['uv'][g['row'].values] * s
                    for (u, vv), h, h2 in zip(uv, g['hit_0.8'].values, g['hit_m2'].values):
                        if not np.isfinite(u):
                            continue
                        fill = (0, 210, 0) if h else ((0, 210, 255) if h2 else (0, 0, 230))
                        c = (int(u), int(vv))
                        if t == 'corners':
                            cv2.circle(canvas, c, 3, fill, -1)
                        else:
                            cv2.circle(canvas, c, 8, fill, -1)
                            cv2.circle(canvas, c, 8, col[::-1], 2)
                    txt.append(f'{v}: {int(g["hit_0.8"].sum())}/{len(g)}')
                cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34 + 26 * len(txt)), (0, 0, 0), -1)
                head = f'{row["set"]} {row["condition"]} {row["sequence"][7:]}  depth: {qsrc}  found within 0.8 m (M1 map, LiDAR depth)'
                cv2.putText(canvas, head, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                for i, tx in enumerate(txt):
                    cv2.putText(canvas, tx, (10, 56 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, FIG_TYPES[i][2][::-1], 2)
                panels.append(canvas)
            out = np.concatenate(panels, axis=1)
            cv2.imwrite(str(FIG / f'pair{pi}_{row["set"]}_{row["uid"]}.jpg'), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (FIG / 'README.txt').write_text(
        'Overlays: left = LiDAR depth, right = monocular depth (LiDAR-median scale). Filled marker: green = a map\n'
        'landmark of the same type within 0.8 m (M1, map built with LiDAR depth); yellow = only a LiDAR map object\n'
        '(M2) within 0.8 m; red = neither. Ring colour = type: white sem_obj (poles, signs, static objects),\n'
        'orange sam_static_small, magenta dots corners_struct (no ring), cyan ground marks. Files pairN_* with the\n'
        'same N show the same place from the two driving directions.\n')
    print(f'figures in {FIG}')


# ---- step C2 preview: appearance words ------------------------------------------------------------------
WORD_TYPES = [('sam_static', 'median'), ('sem_static', 'median'), ('corners_static', 'median')]


def landmark_dino(D: Data, t):
    """DINOv2-small feature per landmark row: mean over the mask (segments) or bilinear at the point."""
    p = camlm.ROOT / 'lm' / f'{t}_dino.npy'
    if p.exists():
        return np.load(p)
    import camera_landmarks as cl
    z = D.lm(t)
    F = np.full((len(z['frame']), 384), np.nan, np.float16)
    for k in np.unique(z['frame']):
        rows = np.flatnonzero(z['frame'] == k)
        uid = D.df['uid'].values[k]
        dz = np.load(camlm.cache('dino', uid))
        feat, sx, sy = dz['feat'].astype(np.float32), float(dz['sx']), float(dz['sy'])
        gh, gw, _ = feat.shape
        H, W = camlm.FULL_HW
        if t in ('sam', 'sem'):
            masks = cl.sam_masks(uid)[0] if t == 'sam' else cl.sem_masks(uid)[0]
            for r in rows:
                v, u = masks[z['mask_id'][r]]
                gu = np.clip(((u + 0.5) * W / camlm.WORK_HW[1] * sx / 14).astype(int), 0, gw - 1)
                gv = np.clip(((v + 0.5) * H / camlm.WORK_HW[0] * sy / 14).astype(int), 0, gh - 1)
                cell = np.unique(gv * gw + gu)
                F[r] = feat.reshape(-1, feat.shape[2])[cell].mean(0)
        else:
            uv = z['uv'][rows]
            gu = np.clip((uv[:, 0] * sx / 14).astype(int), 0, gw - 1)
            gv = np.clip((uv[:, 1] * sy / 14).astype(int), 0, gh - 1)
            F[rows] = feat[gv, gu]
    F = F.astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    np.save(p, F.astype(np.float16))
    return F.astype(np.float16)


def kmeans(X, k=256, iters=30, seed=0):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.as_tensor(X, dtype=torch.float32, device=dev)
    g = torch.Generator(device='cpu').manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g)[:k].to(dev)].clone()
    for _ in range(iters):
        a = _nearest(x, c)
        s = torch.zeros_like(c).index_add_(0, a, x)
        n = torch.bincount(a, minlength=k).float()
        c = torch.where(n[:, None] > 0, s / n.clamp(min=1)[:, None], c)
    return c.cpu().numpy()


def _nearest(x, c, chunk=16384):
    import torch
    return torch.cat([torch.cdist(x[i:i + chunk], c).argmin(1) for i in range(0, len(x), chunk)])


def assign(X, C):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.as_tensor(X, dtype=torch.float32, device=dev)
    return _nearest(x, torch.as_tensor(C, device=dev)).cpu().numpy()


def words(D: Data):
    """256 k-means words of the map-side DINOv2 features; per word the excess re-detection rate
    (found - chance at 0.8 m) is ranked on the query images of one half of the route (alternating
    100 m blocks) and used to select the best N landmarks per image in the other half; both ways
    round (two folds), so every query image is measured once. Baselines:
    N random landmarks, the N nearest landmarks (query depth)."""
    rows, wrows = [], []
    rng = np.random.default_rng(0)
    # halves by place, not by frame: 100 m blocks of the map route (arc position of the nearest map frame),
    # so that neighbouring query frames, which see the same objects, fall into the same half
    mp = D.df[D.role == 'map']
    _, nearest = cKDTree(mp[['x', 'y']].values).query(D.df[['x', 'y']].values)
    block = (np.floor(mp['s'].values[nearest] / 100.0).astype(int) % 2).astype(bool)
    for v, est in WORD_TYPES:
        t, fsel = VARIANTS[v]
        z = D.lm(t)
        sel = fsel(z)
        F = landmark_dino(D, t).astype(np.float32)
        ok = np.isfinite(F).all(1)
        msel = sel & ok & (D.role[z['frame']] == 'map')
        X = F[msel]
        if len(X) > 200000:
            X = X[rng.choice(len(X), 200000, replace=False)]
        C = kmeans(X, 256)
        word = np.full(len(F), -1)
        word[ok] = assign(F[ok], C)
        for side, msrc, qsrc in (('M1', 'lidar', 'lidar'), ('M1', 'lidar', 'mono'), ('M1', 'mono', 'mono'), ('M2', None, 'lidar'), ('M2', None, 'mono')):
            tree, _, _ = map_tree(D, t, sel & ok, side, msrc, est)
            Lm = measure(D, t, sel & ok, qsrc, est, tree)
            Lm['word'] = word[Lm['row']]
            Lm['excess'] = Lm['hit_0.8'].astype(float) - Lm['ch_0.8']
            half = block[Lm['frame'].values]
            tests = []
            for fold in (False, True):                       # two-fold: rank on one half, select in the other
                train = Lm[half != fold]
                rank = train.groupby('word').agg(n=('excess', 'size'), rate=('excess', 'mean'), hit=('hit_0.8', 'mean'))
                prior = train['excess'].mean()
                rate = (rank['rate'] * rank['n'] + prior * 5) / (rank['n'] + 5)          # shrunk to the mean
                for w, r in rank.iterrows():
                    wrows.append(dict(variant=v, map=side, map_src=msrc or 'lidar_obj', query_src=qsrc, fold=int(fold),
                                      word=w, n=int(r['n']), excess=float(r['rate']), hit=float(r['hit'])))
                tf = Lm[half == fold].copy()
                tf['score'] = tf['word'].map(rate).fillna(prior).values
                tests.append(tf)
            test = pd.concat(tests)
            test['direction'] = np.where(test['set'].isin(['B', 'B2', 'D']), 'opposite', 'same')
            for N in (10, 20, 40, 80, 150, 10 ** 6):
                for how in ('words', 'random', 'nearest'):
                    if how == 'words':
                        pick = test.sort_values('score', ascending=False).groupby('frame').head(N)
                    elif how == 'nearest':                   # camera-only baseline: the N nearest by the query's depth
                        pick = test.sort_values('depth').groupby('frame').head(N)
                    else:
                        pick = test.sample(frac=1.0, random_state=0).groupby('frame').head(N)
                    for d, g in pick.groupby('direction'):
                        per = g.groupby('frame').agg(n=('hit_0.8', 'size'), f=('hit_0.8', 'sum'), c=('ch_0.8', 'sum'))
                        rows.append({'variant': v, 'map': side, 'map_src': msrc or 'lidar_obj', 'query_src': qsrc,
                                     'direction': d, 'N': 'all' if N == 10 ** 6 else N, 'selection': how,
                                     'images': len(per), 'n_med': float(per['n'].median()),
                                     'share_0.8': float(per['f'].sum() / per['n'].sum()),
                                     'chance_0.8': float(per['c'].sum() / per['n'].sum()),
                                     'share_med_0.8': float((per['f'] / per['n']).median()),
                                     'refound_med': float((per['f'] - per['c']).median())})
            print(f'words {v} {side} {qsrc}', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'words_selection.csv', index=False, float_format='%.3f')
    pd.DataFrame(wrows).to_csv(OUT / 'words_rates.csv', index=False, float_format='%.3f')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', nargs='?', default='all')
    ap.add_argument('--variants', nargs='*')
    a = ap.parse_args(argv)
    D = Data()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd in ('all', 'main'):
        run_main(D, a.variants)
    if a.cmd in ('all', 'classes', 'bins'):
        breakdowns(D)
    if a.cmd in ('all', 'attr'):
        attr_agreement(D)
    if a.cmd in ('all', 'monoerr'):
        mono_error(D)
    if a.cmd in ('all', 'tuples'):
        tuples(D, TUPLE_ROWS)
    if a.cmd in ('all', 'figures'):
        figures(D)
    if a.cmd in ('all', 'words'):
        words(D)


TUPLE_ROWS = [  # the two corner types closest to the criterion with monocular depth, and sem_obj against the LiDAR map
    ('corners_struct', 'median', 'M1', 'lidar', 'lidar'), ('corners_struct', 'median', 'M1', 'mono', 'mono'),
    ('corners_struct', 'median', 'M1', 'lidar', 'mono'),
    ('corners_static', 'median', 'M1', 'lidar', 'lidar'), ('corners_static', 'median', 'M1', 'mono', 'mono'),
    ('sem_obj', 'median', 'M1', 'lidar', 'lidar'), ('sem_obj', 'median', 'M2', None, 'lidar'), ('sem_obj', 'median', 'M2', None, 'mono')]

if __name__ == '__main__':
    main()
