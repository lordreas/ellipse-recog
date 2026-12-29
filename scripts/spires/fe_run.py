"""Front-end study on Oxford Spires (docs/spires_frontend.md): one runner for every candidate front-end and map
builder, on the unchanged engine and decision of the final design (scripts/spires/final_spires.py, whose functions
are called with their folders and loaders redirected; final_spires_eval.py scores).

A candidate (CANDS below, or a JSON file <root>/<name>/cand.json) names
  q      query landmarks: one entry per tag, either a stored detector name of the bench ('objects', 'topview@r03')
         or a folder with <uid>.npz (xyz in the scan frame, score, size)
  tls    raw detections on the virtual submaps of the TLS viewpoints: per tag a stored detector name or a file
         pattern with {site} (npz: xyz in the site frame, score, size, view)
  merge, min_obs   map builder (stored maps: 0.6 m, 2 views)
  level  'imu' (stored IMU rotation) or an npz file uid -> up vector in the scan frame
  views  'copy' (final design: map landmarks seen by each viewpoint) or a folder with <site>_sub_single.npz
         statistics files made elsewhere (scripts/spires/fe_views.py)
  optional (agent mapb; defaults = the behaviour above):
  tlsvar stored raw-detection variant of cand_cover.tls_map for stored detector names (default 'v5sub'; 'v2.5sub':
         the 2.5 m grid)
  eyes   viewpoint file pattern with {site} (npy (V, 3)); default: the grid of tlsvar (5 m grid for 'v5sub')
  merge, min_obs may be lists (one value per tag; scripts/spires/fe_mapb.py)
  mrule  position of a merged landmark: 'mean' (default, ellipse_recog.landmarks.map.merge), 'best' (detection of
         the highest score), 'medoid', 'median' (scripts/spires/fe_mapb.py)

  tls_bod, eyes_bod   Bodleian Library only: raw detections (file pattern per tag, as tls) and viewpoints of the
         Bodleian TLS map (scripts/spires/fe_final_inputs.py grid, fe_mapb.py render-detect)

  build | mapstep | queries --split tune|val | eval --split tune|val | repeat     (in this order; GPU: mapstep, queries)
  --acc (mapstep, queries, eval): the row with earlier views of final_spires.py --acc (map views from the virtual
         walk on the candidate's viewpoints, grid_step; query = the earlier views of the walk, levelled by the
         query's own vertical)
  --bod: build | mapstep (also the Bodleian map) | queries --split bod|tune_on_bod | eval --split bod
         (Bodleian Library, the opened test site: scored once, nothing chosen on it; fe_chain.sh bod <cand>)

Outputs under /media/leonard/T9/ellipse-recog/spires_frontend/run/<name>/. Without --bod Bodleian Library is never
read. The ground truth is read by eval and repeat only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_spires as FS  # noqa: E402
import final_spires_eval as EV  # noqa: E402

B, E = FS.B, FS.E
ROOT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/run')
DEV = (B.CC, B.KC, B.OQ)
BL = FS.BL
BODG3 = Path('/media/leonard/T9/ellipse-recog/spires_frontend/prep/g3r_bod')   # 3 m grid of Bodleian, front-end C
REF = dict(q=['objects', 'topview@r03'], tls=['objects', 'topview@r03'], merge=0.6, min_obs=2, level='imu',
           views='copy')
CANDS = {
    'ref': dict(REF),                                   # front-end C and the stored map builder (check of the runner)
    'm03o2': dict(REF, merge=0.3),                      # map builder only: merge radius 0.3 m
    'm03o1': dict(REF, merge=0.3, min_obs=1),
    'm06o1': dict(REF, min_obs=1),
    # agent mapb: denser TLS viewpoints (stored raw detections of the 3 m and 2.5 m grids)
    'mb_g3o23': dict(REF, merge=0.3, min_obs=[2, 3], tlsvar='v3sub'),   # recommended: corners seen in >= 3 views
    'mb_g3o23sv': dict(REF, merge=0.3, min_obs=[2, 3], tlsvar='v3sub',          # the same, scene-vertical queries
                       q=[str(ROOT / '_in/grav_scene2/objects'), str(ROOT / '_in/grav_scene2/topview')],
                       # verticals of tune + val + bod (tuning entries bit-identical to _in/ups_scene2.npz)
                       level=str(ROOT / '_in/ups_scene2_all.npz'),
                       tls_bod=[str(BODG3 / 'tag0_{site}.npz'), str(BODG3 / 'tag1_{site}.npz')],
                       eyes_bod=str(BODG3 / 'eyes_{site}.npy')),
    'mb_g3o2': dict(REF, merge=0.3, tlsvar='v3sub'),
    'mb_g3m02o2': dict(REF, merge=0.2, tlsvar='v3sub'),
    'mb_g25o2': dict(REF, merge=0.3, tlsvar='v2.5sub'),
    'mb_g25m02o2': dict(REF, merge=0.2, tlsvar='v2.5sub'),
}


def cand(name: str) -> dict:
    f = ROOT / name / 'cand.json'
    c = {**REF, **CANDS.get(name, {}), **(json.loads(f.read_text()) if f.exists() else CANDS[name])}
    # the tuning-only verticals -> their superset with val and bod (tuning entries bit-identical; fe_final_inputs.py)
    if c['level'] == str(ROOT / '_in/ups_scene2.npz') and (ROOT / '_in/ups_scene2_all.npz').exists():
        c['level'] = str(ROOT / '_in/ups_scene2_all.npz')
    return c


def setup(name: str) -> dict:
    """Redirect the folders and loaders of final_spires to the candidate."""
    c = cand(name)
    sf = ROOT / name
    FS.SF, FS.MAPS, FS.RES, FS.STATS = sf, sf / 'w' / 'maps', sf / 'runs', sf / 'stats'
    FS.SPEC = name
    EV.OUT = sf / 'tables'
    ups = dict(np.load(c['level'])) if c['level'] != 'imu' else None

    def lm_raw(cloud, uid, cap_corners=None):
        xs, ss, zs, tg = [], [], [], []
        for tag, src in enumerate(c['q']):
            z = np.load(Path(src) / f'{uid}.npz') if '/' in src else B.load_lm(src, cloud, uid)
            x, s_, sz = np.asarray(z['xyz'], np.float64).reshape(-1, 3), np.abs(z['score']), np.asarray(z['size'])
            if tag == 1 and cap_corners is not None and len(x) > cap_corners:
                k = np.sort(np.argsort(-s_, kind='stable')[:cap_corners])
                x, s_, sz = x[k], s_[k], sz[k]
            xs.append(x), ss.append(s_), zs.append(sz), tg.append(np.full(len(x), tag, np.int8))
        return np.concatenate(xs), np.concatenate(ss).astype(np.float32), np.concatenate(zs).astype(np.float32), \
            np.concatenate(tg)

    def up_rotation(uid):
        return B.level_rotation(np.asarray(ups[uid], float)) if ups is not None else \
            B.level_rotation(np.load(B.OUT / 'chain' / f'{uid}.npz')['up'])

    FS.lm_raw, FS.up_rotation = lm_raw, up_rotation
    return c


def tls_raw(c: dict, site: str):
    import cand_cover as CC
    out = []
    for tag, src in enumerate(c['tls_bod'] if site == BL else c['tls']):
        z = np.load(src.format(site=site)) if '/' in src else CC.tls_map(src, site, c.get('tlsvar', 'v5sub'))
        out.append(((np.asarray(z['xyz'], np.float64), np.abs(z['score']).astype(np.float32),
                     np.asarray(z['size'], np.float32), np.asarray(z['view'], np.int64)), tag))
    return out


def cand_eyes(c: dict, site: str) -> np.ndarray:
    import cand_cover as CC
    import fe_vsub_cache as FV
    if site == BL:
        return np.load(c['eyes_bod'].format(site=site))
    if c.get('eyes'):
        return np.load(c['eyes'].format(site=site))
    tv = c.get('tlsvar', 'v5sub')
    return FV.eyes(site) if tv == 'v5sub' else np.load(CC.grid_file(site, tv))


def cmd_build(name, c, a):
    keep = (E.MERGE_RADIUS, E.MIN_OBS)
    per_tag = isinstance(c['merge'], list) or isinstance(c['min_obs'], list)
    if not per_tag:
        E.MERGE_RADIUS, E.MIN_OBS = float(c['merge']), int(c['min_obs'])
    try:
        for site in sites(a):
            wd = FS.map_dir(site, 'sub')
            if (wd / 'landmarks.npz').exists():
                continue
            t0 = time.perf_counter()
            eyes = cand_eyes(c, site)
            poses = np.tile(np.eye(4), (len(eyes), 1, 1))
            poses[:, :3, 3] = eyes
            if c.get('mrule', 'mean') == 'mean' and not per_tag:
                mg = E._merged(tls_raw(c, site), len(eyes))
            else:
                import fe_mapb
                mg = fe_mapb.merged(tls_raw(c, site), c['merge'], c['min_obs'], c.get('mrule', 'mean'))
            lm = E._landmark_map(mg, poses, name)
            wd.mkdir(parents=True, exist_ok=True)
            lm.save(wd / 'landmarks.npz')
            (wd / '.built').write_text(json.dumps(dict(cand=name, site=site, landmarks=len(lm), views=len(eyes),
                                                       merge=c['merge'], min_obs=c['min_obs'],
                                                       mrule=c.get('mrule', 'mean'), tlsvar=c.get('tlsvar', 'v5sub'),
                                                       s=time.perf_counter() - t0)))
            z = np.load(wd / 'landmarks.npz')
            print(f"{name} {site}: {len(z['xyz'])} landmarks (tag 0: {(z['tag'] == 0).sum()}, tag 1: "
                  f"{(z['tag'] == 1).sum()}), {len(eyes)} views", flush=True)
    finally:
        E.MERGE_RADIUS, E.MIN_OBS = keep


def cmd_mapstep(name, c, a):
    if c['views'] != 'copy':
        print('views come from', c['views'])
        return
    keep = (FS.DEV, FS.BL, FS.GRID, FS.tls_raw)
    if a.acc:     # accumulated map views: the walk on the candidate's own viewpoints, its own raw detections
        FS.GRID = grid_step(c)
        FS.tls_raw = lambda site, cloud: [(x, s_, sz, v, tag) for (x, s_, sz, v), tag in tls_raw(c, site)]
        print(f'acc map views: walk on the {FS.GRID:g} m grid, node step {FS.GRID:g} m, earlier view every '
              f'{int(round(FS.STEP / FS.GRID))} nodes, at most {int(round(FS.LMAX / FS.GRID))} nodes', flush=True)
    try:
        for site in sites(a):                  # one site at a time; Bodleian only with --bod
            FS.DEV, FS.BL = (), site
            FS.cmd_mapstep(argparse.Namespace(cloud='sub', acc=a.acc))
    finally:
        FS.DEV, FS.BL, FS.GRID, FS.tls_raw = keep


def grid_step(c: dict) -> float:
    """Spacing of the candidate's viewpoint grid: the node step of final_spires.walk_windows (5 m in the final
    design). With 3 m the unchanged rule gives earlier views every round(10 / 3) = 3 nodes = 9 m, up to
    round(60 / 3) = 20 nodes = 60 m of walk."""
    if 'grid' in c:
        return float(c['grid'])
    tv = c.get('tlsvar', 'v5sub')
    if c.get('eyes') or not tv.endswith('sub'):
        raise ValueError('grid spacing unknown: set "grid" in the candidate')
    return float(tv[1:-3])


def sites(a):
    return (*DEV, BL) if a.bod else DEV


def check_split(a):
    if (a.split in ('bod', 'tune_on_bod')) != bool(a.bod):
        raise SystemExit(f'split {a.split}: --bod is required for bod / tune_on_bod and allowed only there')


def cmd_queries(name, c, a):
    check_split(a)
    if a.split not in ('tune', 'val', 'bod', 'tune_on_bod'):
        raise ValueError(a.split)
    FS.cmd_queries(argparse.Namespace(split=a.split, cloud='sub', acc=a.acc, limit=a.limit))


def cmd_eval_bod(name, a):
    """final_spires_eval.bodleian(), single view, ours only: own map; controls = the Bodleian queries on the three
    development maps and the development tuning queries on the Bodleian map."""
    mode = 'acc' if a.acc else 'single'
    d = EV.load('bod', 'sub', mode)
    dc = EV.load('tune_on_bod', 'sub', mode)
    own = d[d['own']]
    ctl = pd.concat([d[~d['own']], dc])
    k = EV.counts(own, 'ans', ctl)
    sc = EV.r100(own['score'], own['tp_pose'], ctl['score'], len(own))
    L = [f'# {name}: Bodleian Library 02 (opened site; scored once), {mode} (statistics: {FS.STATS})', '',
         EV.HDR,
         f"| {name} | Bodleian Library | {EV.fmt(k)} | Bodleian on the 3 development maps "
         f"{int(d[~d['own']]['ans'].sum())} of {int((~d['own']).sum())}; development tuning on Bodleian "
         f"{int(dc['ans'].sum())} of {len(dc)} | {sc:.1f} |"]
    for env, g in own.groupby('env'):
        L.append(f"| {name}, {env} | | {EV.fmt(EV.counts(g, 'ans', None))} | | | |")
    x = EV.mapstat(BL, 'sub', mode).summary()
    L += ['', f"- map statistics: views {x['views']}, level of s {x['level_s']}, of g {x['level_g']}, of F "
          f"{x['level_F']}, views passing all three {x['views_all_three']}"]
    w = 1e3 * d['t_wall']
    L.append(f"- engine and count check per query: median {w.median():.2f} ms, p95 {w.quantile(0.95):.2f} ms; "
             f"landmarks per query median {own.n.median():.0f} (objects {own.n_obj.median():.0f}, corners "
             f"{own.n_cor.median():.0f})")
    if not a.short:                   # found_again builds its map trees for FS.DEV: add the Bodleian map
        keep = FS.DEV
        try:
            FS.DEV = (*DEV, BL)
            L += [''] + EV.diagnosis(d, f'{name} bod')
        finally:
            FS.DEV = keep
    txt = '\n'.join(L)
    EV.OUT.mkdir(parents=True, exist_ok=True)
    (EV.OUT / f'bod{"_acc" if a.acc else ""}.md').write_text(txt)
    print(txt)


def cmd_eval(name, c, a):
    check_split(a)
    if a.split == 'tune_on_bod':
        raise SystemExit('eval --split bod scores bod and tune_on_bod together')
    if a.split == 'bod':
        return cmd_eval_bod(name, a)
    if c['views'] != 'copy':
        FS.STATS = Path(c['views'])
    if a.stats:
        FS.STATS = Path(a.stats)
    mode = 'acc' if a.acc else 'single'
    d = EV.load(a.split, 'sub', mode)
    L = [f'# {name}: {a.split}, {"earlier views (acc)" if a.acc else "single view"} (statistics: {FS.STATS})', '',
         EV.HDR] + EV.ours_table(d, name)
    own = d[d['own']]
    for env in ('indoor', 'outdoor'):
        o = own[own['env'] == env]
        k = EV.counts(o, 'ans', None)
        L.append(f"- {env}: {k['queries']} queries, TP {k['tp']}, FP {k['fp']}, wrong place {k['wrong']}")
    L += ['', '| map | views | level of s | level of g | level of F | views passing all three |', '|---|---|---|---|---|---|']
    for site in DEV:
        x = EV.mapstat(site, 'sub', mode).summary()
        L.append(f"| {x['map']} | {x['views']} | {x['level_s']} | {x['level_g']} | {x['level_F']} | "
                 f"{x['views_all_three']} |")
    L += [''] + EV.calibration({(a.split, 'sub', mode): d}) + ['', '- ' + EV.refusing_tests(d), '']
    w = 1e3 * d['t_wall']
    L.append(f"- engine and count check per query: median {w.median():.2f} ms, p95 {w.quantile(0.95):.2f} ms; "
             f"landmarks per query median {d.n.median():.0f} (objects {d.n_obj.median():.0f}, corners "
             f"{d.n_cor.median():.0f})")
    if not a.short:
        L += [''] + EV.diagnosis(d, f'{name} {a.split}')
    txt = '\n'.join(L)
    EV.OUT.mkdir(parents=True, exist_ok=True)
    (EV.OUT / f'{a.split}{"_acc" if a.acc else ""}{"_" + Path(a.stats).name if a.stats else ""}.md').write_text(txt)
    print(txt)


def cmd_repeat(name, c, a):
    import fe_repeat as FR
    maps = {}
    for site in DEV:
        z = np.load(FS.map_dir(site, 'sub') / 'landmarks.npz')
        maps[site] = (z['xyz'], z['tag'])

    def lm_fn(uid):
        x, _, _, tg = FS.lm_raw('sub', uid)
        return x, tg
    d = FR.bench(lm_fn, maps)
    pd.set_option('display.width', 250)
    print(FR.table(d).to_string(index=False))
    print(FR.table(d, by=('tag', 'site', 'env')).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['build', 'mapstep', 'queries', 'eval', 'repeat'])
    ap.add_argument('--cand', required=True)
    ap.add_argument('--split', default='tune', choices=['tune', 'val', 'bod', 'tune_on_bod'])
    ap.add_argument('--acc', action='store_true', help='row with earlier views (final_spires --acc)')
    ap.add_argument('--bod', action='store_true', help='Bodleian Library (opened test site): map and splits')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--stats', default='')
    ap.add_argument('--short', action='store_true')
    a = ap.parse_args()
    c = setup(a.cand)
    {'build': cmd_build, 'mapstep': cmd_mapstep, 'queries': cmd_queries, 'eval': cmd_eval,
     'repeat': cmd_repeat}[a.cmd](a.cand, c, a)


if __name__ == '__main__':
    main()
