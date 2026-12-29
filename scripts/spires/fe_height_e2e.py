"""Spires front-end study, agent "height": end to end on the tuning queries for a variant of fe_height.py (the path of
final_spires.py / final_spires_eval.py with their module globals redirected to the own folder; those files are not
edited). Tuning only; development sites only (Bodleian never read: the map step loop and the truth are replaced).

  maps     --var V [--merge 0.6] [--minobs 2]   TLS maps of the variant (raw detections of the viewpoints, E._merged)
  mapstep  --var V                              map-only step (every view against its own map), GPU
  queries  --var V [--limit N]                  own map and both control maps, GPU
  eval     --var V [--limit N]                  decision, scoring, diagnosis (ORACLE)

V = '<objects key>+<corners key>' of fe_height (e.g. o_grid_centroid+c_grid), or 'stored' (the stored front-end C
caches and maps: check of the runner). Suffix '@m<merge>o<minobs>' selects another map builder setting.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_spires as FS  # noqa: E402
import final_spires_eval as EV  # noqa: E402
import fe_height as H  # noqa: E402

B, E = FS.B, FS.E
_lm_raw_stored = FS.lm_raw
_cache: dict = {}
CAP = 300           # at most this many landmarks per query (strongest corners dropped first)


def setup(var: str):
    base = H.OUT / 'e2e' / var.replace('+', '__')
    FS.SF = base
    FS.MAPS = base / 'w' / 'maps'
    FS.RES = base / 'runs'
    FS.STATS = base / 'stats'
    FS.BL = B.CC              # the map step loops over (*DEV, BL): Bodleian replaced by a site already done
    EV.OUT = base / 'tables'
    EV._T = B.truth()         # truth of the development items only (EV.truth would also read the Bodleian file)
    keys = var.split('@')[0]
    if keys != 'stored':
        ko, kc = keys.split('+')
        FS.lm_raw = lambda cloud, uid, cap_corners=None: lm_raw(ko, kc, uid)
    return base


def lm_raw(ko, kc, uid):
    """Query landmarks of the variant in the scan frame: xyz, |score|, size, tag (cap CAP: weakest corners out)."""
    if uid not in _cache:
        _cache[uid] = dict(np.load(H.qpath(uid)))
    z = _cache[uid]
    R = z['R']
    xo, xc = z[ko] @ R, z[kc] @ R
    so, sz = z[f"o_{ko.split('_')[1]}_s"], z[f"o_{ko.split('_')[1]}_sz"]
    sc = np.abs(z[f"c_{kc.split('_')[1]}_s"])
    room = max(CAP - len(xo), 0)
    if len(xc) > room:
        k = np.sort(np.argsort(-sc, kind='stable')[:room])
        xc, sc = xc[k], sc[k]
    x = np.concatenate([xo, xc])
    return x, np.r_[so, sc].astype(np.float32), np.r_[sz, np.zeros(len(xc))].astype(np.float32), \
        np.r_[np.zeros(len(xo), np.int8), np.ones(len(xc), np.int8)]


def cmd_maps(a):
    import cand_cover as CC
    base = setup(a.var)
    keys, _, opt = a.var.partition('@')
    merge, minobs = E.MERGE_RADIUS, E.MIN_OBS
    if opt:
        merge, minobs = float(opt[1:].split('o')[0]), int(opt.split('o')[1])
    for site in FS.DEV:
        wd = FS.map_dir(site, 'sub')
        if (wd / 'landmarks.npz').exists():
            continue
        eyes = H.VC.eyes(site)
        poses = np.tile(np.eye(4), (len(eyes), 1, 1))
        poses[:, :3, 3] = eyes
        if keys == 'stored':
            obs = [((z['xyz'], np.abs(z['score']), z['size'], z['view']), tag) for tag, z in
                   enumerate((CC.tls_map('objects', site, 'v5sub'), CC.tls_map('topview@r03', site, 'v5sub')))]
        else:
            raw = H.raw_views(site, keys.split('+'))
            obs = [(raw[k], tag) for tag, k in enumerate(keys.split('+'))]
        E.MERGE_RADIUS, E.MIN_OBS = merge, minobs
        try:
            lm = E._landmark_map(E._merged(obs, len(eyes)), poses, FS.SPEC)
        finally:
            E.MERGE_RADIUS, E.MIN_OBS = 0.6, 2
        wd.mkdir(parents=True, exist_ok=True)
        lm.save(wd / 'landmarks.npz')
        n = np.bincount(lm.tag.astype(int), minlength=2) if lm.tag is not None else [len(lm)]
        (wd / '.built').write_text(json.dumps(dict(var=a.var, site=site, landmarks=len(lm), per_tag=[int(v) for v in n],
                                                   merge=merge, min_obs=minobs)))
        print(site, len(lm), list(n), flush=True)
    print(base)


def cmd_mapstep(a):
    setup(a.var)
    FS.cmd_mapstep(argparse.Namespace(cloud='sub', acc=False))


def cmd_queries(a):
    setup(a.var)
    FS.cmd_queries(argparse.Namespace(split='tune', cloud='sub', acc=False, limit=a.limit))


def cmd_eval(a):
    base = setup(a.var)
    f = FS.RES / ('smoke_tune_sub_single.pkl' if a.limit else 'tune_sub_single.pkl')
    d = EV.errors(EV.decide(pd.read_pickle(f)))
    L = [f'# {a.var}', '']
    for site in FS.DEV:
        x = EV.mapstat(site, 'sub', 'single').summary()
        L.append(f"- map {site}: views {x['views']}, level s {x['level_s']}, g {x['level_g']}, F {x['level_F']}")
    L += ['', EV.HDR] + EV.ours_table(d, a.var)
    own = d[d['own']]
    for env, g in own.groupby('env'):
        L.append(f"- {env}: TP {int((g.ans & g.tp_pose).sum())} of {len(g)}")
    L.append(f"- n landmarks per query median {own.n.median():.0f} (objects {own.n_obj.median():.0f}, corners "
             f"{own.n_cor.median():.0f}); engine wall median {1e3 * d.t_wall.median():.1f} ms")
    EV.OUT.mkdir(parents=True, exist_ok=True)
    L += [''] + EV.diagnosis(d, f'tune{"_smoke" if a.limit else ""} {a.var}')
    txt = '\n'.join(L)
    (EV.OUT / f'eval{"_smoke" if a.limit else ""}.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['maps', 'mapstep', 'queries', 'eval'])
    ap.add_argument('--var', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'maps': cmd_maps, 'mapstep': cmd_mapstep, 'queries': cmd_queries, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
