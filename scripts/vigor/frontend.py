"""Front-end of the satellite demo: landmark variants, caching, query and map sets.

Query landmarks come only from the turned panorama (and its segmentation); the turn angle and the labelled
position are returned next to them for the evaluation, never used to make them.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import data as D
import landmarks as LM
import mosaic
import pano
import seg

KINDS = {'mark': 0, 'tree': 1, 'xwalk': 2, 'blob': 3, 'sp': 4}
KIND_NAMES = {0: 'line_end', 1: 'tree', 2: 'stripe_end', 3: 'blob', 4: 'superpoint', 5: 'symbol', 6: 'kerb_corner',
              7: 'cover', 8: 'facade_osm'}
VARIANTS = {
    'mk0': dict(kinds=('mark',), mark=dict(LM.DEFAULT, t=40.0, surround_max=255.0, min_area=0.05)),
    'mk1': dict(kinds=('mark',), mark=dict(LM.DEFAULT)),
    'mk2': dict(kinds=('mark',), mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8, nms=0.7)),
    'mk4': dict(kinds=('mark',), mark=dict(LM.DEFAULT, t=50.0, t_pano=40.0, m2f_marks=True, close=0.4, compact=False,
                                           wmin=0.25, wmax=0.8, nms=0.7)),
    'tr1': dict(kinds=('tree',), tree=dict(LM.TREE)),
    'mk2tr1': dict(kinds=('mark', 'tree'), mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8,
                                                     nms=0.7), tree=dict(LM.TREE)),
    'xw1': dict(kinds=('xwalk',), xwalk=dict(LM.XWALK)),
    'xw2': dict(kinds=('xwalk',), xwalk=dict(LM.XWALK, all_ends=True)),
    'bl1': dict(kinds=('blob',), blob=dict(LM.BLOB)),
    'bl2': dict(kinds=('blob',), blob=dict(LM.BLOB, t_pano=30.0, m2f=True)),
    'sp1': dict(kinds=('sp',), sp=dict(LM.SP)),
    'sp2': dict(kinds=('sp',), sp=dict(LM.SP, nms=2.0, thr=0.03)),
    'xb1': dict(kinds=('xwalk',), xwalk=dict(LM.XWALK, box=True, k_min=3)),
    'mk2p': dict(kinds=('mark',), plane=True, mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8,
                                                         nms=0.7)),
    'mk6': dict(kinds=('mark',), mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8, nms=0.7,
                                           surround_pano=255.0)),
    'mk7': dict(kinds=('mark',), mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8, nms=0.7,
                                           surround_max=255.0)),
    'mk8': dict(kinds=('mark',), mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8, nms=0.7,
                                           surround_pano=255.0, veg_exclude=12.0)),
    'mk9': dict(kinds=('mark',), mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8, nms=0.7,
                                           surround_pano=255.0, max_range=20.0, tv_radius=24.0)),
    'mk10': dict(kinds=('mark',), mark=dict(LM.DEFAULT, close=0.4, compact=False, wmin=0.08, wmax=0.8, nms=0.7,
                                            surround_pano=255.0, max_range=12.0)),
    'k1': dict(kinds=('mk',), mk=dict(LM.MK)),
    'k2': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9)),
    'cv1': dict(kinds=('cover',), cover=dict(LM.COVER)),
    'cv2': dict(kinds=('cover',), cover=dict(LM.COVER, thr=10.0)),
    'cv3': dict(kinds=('cover',), cover=dict(LM.COVER, thr=15.0, dark_only=True)),
    'cv4': dict(kinds=('cover',), cover=dict(LM.COVER, thr=25.0, dark_only=True)),
    'cv5': dict(kinds=('cover',), cover=dict(LM.COVER, thr=25.0)),
    'k4': dict(kinds=('mk', 'facade'), mk=dict(LM.MK, sym_area=1e9), facade={}),
    'k5': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9, mask='not_occluder')),
    'k6': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9, mask='not_occluder', max_range=20.0, tv_radius=24.0)),
    'k7': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9, mask='not_occluder', surround_max=255.0)),
    'k8': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9, mask='not_occluder', surround_max=200.0)),
    'k9': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9, mask='not_occluder', close=0.0)),
    'k10': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9, mask='not_occluder', stripe_open=0.3)),
    'k11': dict(kinds=('mk',), mk=dict(LM.MK, sym_area=1e9, mask='not_occluder', stripe_open_map=0.3)),
    'k3': dict(kinds=('mk', 'kerb'), mk=dict(LM.MK, sym_area=1e9), kerb=dict(LM.KERB)),
    'mk3': dict(kinds=('mark',), mark=dict(LM.DEFAULT, t=70.0, close=0.4, compact=False, wmin=0.08, wmax=0.8,
                                           nms=0.7)),
}


MAP_OF = {'mk6': 'mk2', 'mk9': 'mk2', 'mk10': 'mk2', 'k5': 'k2', 'k6': 'k2'}                                     # variants that differ only on the query side
QUERY_OF = {'mk8': 'mk6', 'k7': 'k5', 'k8': 'k5', 'k11': 'k5'}                                   # variants that differ only on the map side


def params(variant):
    return VARIANTS[variant]


def queries(area, part, in_map=True):
    """Panoramas of a part. Area m1: tune = VIGOR same-area train, report = VIGOR same-area test.
    Area g1: tune = student's offset_train, report = offset_val."""
    P = pd.read_csv(D.OUT / f'panos_{area}.csv')
    P = P[P.in_map == in_map]
    if area == 'g1':
        sel = P.split == ('train' if part == 'tune' else 'val')
    else:
        sel = ~P.vigor_test if part == 'tune' else P.vigor_test
    P = P[sel]
    return P[[seg.path(p).exists() for p in P.pid]].sort_values('pid')


def _qpath(variant, pid):
    return D.CACHE / 'lm' / QUERY_OF.get(variant, variant) / f'{pid}.npz'


def query_set(row, variant, force=False):
    """Landmarks of one query: x (N, 2) query frame, cov, kind, uv (pixels in the turned panorama),
    plus delta (true turn, evaluation only), k, shape."""
    path = _qpath(variant, row.pid)
    if path.exists() and not force:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    p = params(variant)
    img, k, delta = pano.load(row.file)
    lab = seg.load(row.pid)
    xs, kinds = [], []
    plane = None
    if p.get('plane'):
        dep = pano.load_depth(row.file, k, img.shape[:2])
        fit = pano.fit_road_plane(dep, np.isin(lab, seg.GROUND))
        if fit is not None and fit['tilt'] <= p.get('max_tilt', 20.0):
            plane = fit['n']
    if 'mk' in p['kinds']:
        xy, kk = LM.pano_kinded(img, lab, p['mk'], plane=plane)
        xs.append(xy)
        kinds.append(kk)
    if 'facade' in p['kinds']:
        import facades
        xy = facades.pano_facades(img, lab, dict(facades.FAC, **p['facade']))
        xs.append(xy)
        kinds.append(np.full(len(xy), facades.KIND_FACADE))
    if 'cover' in p['kinds']:
        xy = LM.pano_covers(img, lab, p['cover'], plane=plane)
        xs.append(xy)
        kinds.append(np.full(len(xy), LM.KIND_COVER))
    if 'kerb' in p['kinds']:
        xy, _ = LM.pano_kerbs(img, lab, p['kerb'], plane=plane)
        xs.append(xy)
        kinds.append(np.full(len(xy), LM.KIND_KERB))
    if 'mark' in p['kinds']:
        xy, _ = LM.pano_marks(img, lab, p['mark'], plane=plane)
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['mark']))
    if 'sp' in p['kinds']:
        A = D.load_area(row.get('area', 'm1')) if hasattr(row, 'get') else D.load_area('m1')
        xy, _ = LM.pano_sp(img, lab, p['sp'], 640 * D.gsd(A['frame']['lat0']) / 640)
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['sp']))
    if 'blob' in p['kinds']:
        xy, _ = LM.pano_blobs(img, lab, p['blob'])
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['blob']))
    if 'xwalk' in p['kinds']:
        (xy, _), _, _ = LM.pano_crosswalks(img, lab, p['xwalk'])
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['xwalk']))
    if 'tree' in p['kinds']:
        xy, _ = LM.pano_trees(lab, p['tree'])
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['tree']))
    x = np.concatenate(xs) if xs else np.zeros((0, 2))
    kind = np.concatenate(kinds) if kinds else np.zeros(0, int)
    if plane is not None:
        u, v = pano.ground_to_pixel_plane(x, plane, img.shape[1], img.shape[0])
    else:
        u, v = pano.ground_to_pixel(x, img.shape[1], img.shape[0])
    out = dict(x=x, kind=kind, cov=pano.ground_cov(x).reshape(-1, 2, 2), uv=np.c_[u, v],
               delta=np.float64(delta), k=np.int64(k), shape=np.array(img.shape[:2]))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def map_path(area, variant):
    return D.OUT / f'map_{area}_{variant}.npz'


def map_set(area, variant, force=False):
    if variant.endswith('p') and variant[:-1] in VARIANTS:   # same map, only the query side differs
        variant = variant[:-1]
    variant = MAP_OF.get(variant, variant)
    path = map_path(area, variant)
    if path.exists() and not force:
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    p = params(variant)
    A, img = mosaic.load(area)
    res = mosaic.m_per_px(A)
    xs, kinds = [], []
    if 'mk' in p['kinds']:
        import osm
        pm = dict(p['mk'], stripe_open=p['mk'].get('stripe_open_map', p['mk'].get('stripe_open')))
        xy, kk = LM.map_kinded(img, res, pm, lambda c, r: mosaic.to_xy(A, c, r), osm.road_mask(area))
        xs.append(xy)
        kinds.append(kk)
    if 'facade' in p['kinds']:
        import facades
        xy = facades.map_facades(area)
        xs.append(xy)
        kinds.append(np.full(len(xy), facades.KIND_FACADE))
    if 'cover' in p['kinds']:
        import osm
        px, sc = LM.map_covers(img, res, p['cover'], osm.road_mask(area))
        xy = mosaic.to_xy(A, px[:, 0], px[:, 1])
        xy = xy[LM.nms(xy, p['cover']['nms'], sc)]
        xs.append(xy)
        kinds.append(np.full(len(xy), LM.KIND_COVER))
    if 'kerb' in p['kinds']:
        import kerbs_map
        xy = kerbs_map.kerb_corners(area)
        xs.append(xy)
        kinds.append(np.full(len(xy), LM.KIND_KERB))
    if 'mark' in p['kinds']:
        import osm
        px, _ = LM.map_marks(img, res, p['mark'], osm.road_mask(area) if p.get('road_mask', True) else None)
        xy = mosaic.to_xy(A, px[:, 0], px[:, 1])
        xy = xy[LM.nms(xy, p['mark'].get('nms', 0.0))]
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['mark']))
    if 'sp' in p['kinds']:
        import osm
        px, sc = LM.map_sp(img, res, p['sp'], osm.road_mask(area, p['sp']['near_road']))
        xy = mosaic.to_xy(A, px[:, 0], px[:, 1])
        xy = xy[LM.nms(xy, p['sp']['nms'], sc)]
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['sp']))
    if 'blob' in p['kinds']:
        import osm
        px, _ = LM.map_blobs(img, res, p['blob'], osm.road_mask(area))
        xy = mosaic.to_xy(A, px[:, 0], px[:, 1])
        xy = xy[LM.nms(xy, p['blob']['nms'])]
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['blob']))
    if 'xwalk' in p['kinds']:
        import osm
        (xy, _), _, _ = LM.map_crosswalks(img, res, p['xwalk'], lambda c, r: mosaic.to_xy(A, c, r),
                                          osm.road_mask(area))
        xs.append(xy)
        kinds.append(np.full(len(xy), KINDS['xwalk']))
    if 'tree' in p['kinds']:
        import osm
        px, _ = LM.map_trees(img, res, p['tree'], osm.road_mask(area, p['tree']['near_road']))
        xs.append(mosaic.to_xy(A, px[:, 0], px[:, 1]))
        kinds.append(np.full(len(px), KINDS['tree']))
    x = np.concatenate(xs)
    kind = np.concatenate(kinds)
    sig = 0.25                                           # m, satellite landmark position (2 px)
    cov = np.broadcast_to(np.eye(2) * sig ** 2, (len(x), 2, 2)).copy()
    out = dict(x=x, cov=cov, kind=kind, bg_image=np.array(A['mosaic_small']), bg_extent=np.array(A['extent']),
               bg_image_full=np.array(A['mosaic']), modality=np.array('satellite mosaic'),
               dataset=np.array('VIGOR San Francisco'))
    np.savez(path, **out)
    print(f'map {area} {variant}: {len(x)} landmarks', json.dumps({n: int((kind == v).sum()) for v, n in KIND_NAMES.items()}))
    return out
