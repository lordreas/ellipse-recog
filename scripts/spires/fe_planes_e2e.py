"""Front-end study, agent planes: end to end on the tuning queries with the plane-pair front-end (fe_planes.py), by
the path of final_spires.py (map-only step, queries against the own map and both control maps) and the decision and
scoring of final_spires_eval.py. The module globals of both are redirected to OUT; neither file is edited.

  ref [--limit 40]                       front-end C (stored landmarks, copies of the stored maps), reproduces the
                                         stored rows on a subset (stored map statistics)
  run --name N --variant V [--kinds edges+clusters|edges+objects] [--clpos centroid|canon] [--level scene|imu]
                                         map-only step and queries (the TLS map OUT/w/maps/<site>-N-v5sub from
                                         fe_planes.py map)
  eval --name N                          decision, scoring, diagnosis (ORACLE)

The labels 'scan' in the file names of the runs and statistics stand for the planes front-end (the map-only step of
final_spires.py would also read the Bodleian map for 'sub'; Bodleian is not used here).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '1')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
import final_spires as FS  # noqa: E402
import final_spires_eval as EV  # noqa: E402
import fe_planes as FP  # noqa: E402

B = FS.B
OUT = FP.OUT
LABEL = 'scan'


def redirect(name):
    FS.SF = OUT / 'e2e' / name
    FS.MAPS = OUT / 'w' / 'maps'
    FS.RES = FS.SF / 'runs'
    FS.STATS = FS.SF / 'stats'
    FS.SPEC = name
    FS.map_dir = lambda site, cloud: FS.MAPS / f'{site}-{name}-v5sub'
    EV.OUT = FS.SF / 'tables'
    EV.OUT.mkdir(parents=True, exist_ok=True)


def cmd_ref(a):
    """Front-end C: copies of the stored maps, stored map statistics (read), stored query landmarks."""
    import cand_cover as CC
    name = 'refC'
    redirect(name)
    for site in FS.DEV:
        src = CC.map_dir('objects+topview@r03', site, 'v5sub')
        dst = FS.map_dir(site, 'sub')
        dst.mkdir(parents=True, exist_ok=True)
        if not (dst / 'landmarks.npz').exists():
            shutil.copy2(src / 'landmarks.npz', dst / 'landmarks.npz')
    FS.STATS = Path('/media/leonard/T9/ellipse-recog/spires_final/stats')      # read only
    lm0 = FS.lm_raw.__wrapped__ if hasattr(FS.lm_raw, '__wrapped__') else FS.lm_raw
    FS.lm_raw = lambda cloud, uid, cap=None: lm0('sub', uid, cap)
    FS.cmd_queries(argparse.Namespace(split='tune', cloud='sub', acc=False, limit=a.limit))
    d = EV.errors(EV.decide(pd.read_pickle(FS.RES / 'smoke_tune_sub_single.pkl')))
    ref = EV.errors(EV.decide(pd.read_pickle('/media/leonard/T9/ellipse-recog/spires_final/runs/tune_sub_single.pkl')))
    ref = ref[ref.uid.isin(d.uid)]
    for nm, x in (('rerun', d), ('stored', ref)):
        own, ctl = x[x.own], x[~x.own]
        print(nm, EV.counts(own, 'ans', ctl))
    m = d.merge(ref[['uid', 'form', 's', 'g', 'ans']], on=['uid', 'form'], suffixes=('', '_ref'))
    print('rows', len(m), 'same s', int(np.isclose(m.s, m.s_ref, equal_nan=True).sum()), 'same answer',
          int((m.ans == m.ans_ref).sum()))


def setup_run(a):
    redirect(a.name)
    FP.CLCAP = a.clcap
    FP.POLES = 'poles' in a.kinds
    Qr = {o['uid']: o for o in FP.load(a.variant, 'q')}

    lm0 = FS.lm_raw

    def lm_raw(cloud, uid, cap=None):
        if a.kinds == 'C':                # stored front-end C (only the levelling changes)
            return lm0('sub', uid, cap)
        return FP.query_lm(Qr[uid], a.kinds, a.clpos)

    def up_rotation(uid):
        if a.level == 'imu':
            return B.level_rotation(np.load(B.OUT / 'chain' / f'{uid}.npz')['up'])
        u = np.asarray(Qr[uid]['up'], float)
        return B.level_rotation(u / np.linalg.norm(u))
    FS.lm_raw, FS.up_rotation = lm_raw, up_rotation


def cmd_run(a):
    setup_run(a)
    if not all((FS.map_dir(s, 'sub') / 'landmarks.npz').exists() for s in FS.DEV):
        raise FileNotFoundError('build the maps first: fe_planes.py map --name ' + a.name)
    if not a.skip_mapstep:
        FS.cmd_mapstep(argparse.Namespace(cloud=LABEL, acc=False))
    FS.cmd_queries(argparse.Namespace(split='tune', cloud=LABEL, acc=False, limit=a.limit))


def cmd_eval(a):
    redirect(a.name)
    f = FS.RES / (f'smoke_tune_{LABEL}_single.pkl' if a.limit else f'tune_{LABEL}_single.pkl')
    d = EV.errors(EV.decide(pd.read_pickle(f)))
    own, ctl = d[d.own], d[~d.own]
    print('total', EV.counts(own, 'ans', ctl))
    for site in FS.DEV:
        o, c = own[own.site == site], ctl[ctl.site == site]
        print(site, EV.counts(o, 'ans', c), 'indoor TP', int((o.ans & o.tp_pose & (o.env == 'indoor')).sum()))
    print('indoor TP', int((own.ans & own.tp_pose & (own.env == 'indoor')).sum()), 'outdoor TP',
          int((own.ans & own.tp_pose & (own.env == 'outdoor')).sum()))
    print('wrong-place answers', own[own.ans & (own.te > EV.WRONG_M)][['uid', 'site', 'te', 'S', 'G', 'Fc']].to_string())
    for site in FS.DEV:
        print(site, EV.mapstat(site, LABEL, 'single').summary())
    # causes (ORACLE): the found-again part of EV.diagnosis reads front-end C files, so the classes are made here
    own = own.copy()
    p = own['T'].notna()
    T = EV.truth()
    in50 = []
    for r in own.itertuples():
        pp = T[r.uid][:3, 3]
        in50.append(bool(r.group_t is not None and (np.linalg.norm(np.asarray(r.group_t) - pp, axis=1)
                                                    <= EV.FOUND_M).any()))
    own['in50'] = in50
    own['cls'] = [('TP' if (r.ans and r.tp_pose) else EV.cause(r)) for r in own.itertuples()]
    print(own.groupby(['cls', 'env']).size().unstack(fill_value=0).to_string())
    print(own.groupby(['cls', 'site']).size().unstack(fill_value=0).to_string())
    del p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['ref', 'run', 'eval'])
    ap.add_argument('--name', default='')
    ap.add_argument('--variant', default='')
    ap.add_argument('--kinds', default='edges+clusters')
    ap.add_argument('--clpos', default='centroid')
    ap.add_argument('--level', default='scene', choices=['scene', 'imu'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--skip-mapstep', action='store_true')
    ap.add_argument('--clcap', type=int, default=0)
    a = ap.parse_args()
    {'ref': cmd_ref, 'run': cmd_run, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
