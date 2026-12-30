"""Front-end study on Oxford Spires, round 2, agent indoormap: two maps per site scored together (no engine run;
stored per-query results of two fe_run.py candidates, each with its own decision S, G, Fc >= 3 unchanged).

  fe_twomaps.py <general cand> <indoor cand> [--out file.md]

Rule: a query has an answer if either own-site map answers; if both answer, the answer of the larger
min(S, G, Fc) (column score) is taken. Control answers: an answer on any map of the two other sites (both
candidates). Tuning only; the truth is read by the scoring (ORACLE labels as in final_spires_eval).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fe_run as R  # noqa: E402
import fe_indoormap as F  # noqa: E402


def load(name, folder=''):
    """Per-query results of a candidate; folder: outputs of fe_engine_diag.py run/eval (another seed) instead."""
    R.setup(name)
    if folder:
        sf = Path(folder)
        R.FS.SF, R.FS.MAPS, R.FS.RES, R.FS.STATS = sf, sf / 'w' / 'maps', sf / 'runs', sf / 'stats'
    R.EV._MS.clear()
    return R.EV.load('tune', 'sub', 'single')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('general')
    ap.add_argument('indoor')
    ap.add_argument('--out', default='')
    ap.add_argument('--gdir', default='')
    ap.add_argument('--idir', default='')
    a = ap.parse_args()
    q = F.qtable().set_index('uid')
    dg, di = load(a.general, a.gdir), load(a.indoor, a.idir)
    L = [f'# two maps per site: general {a.general} {a.gdir}, indoor {a.indoor} {a.idir} (tuning, single view)', '']
    og = dg[dg.own].set_index('uid')
    oi = di[di.own].set_index('uid').loc[og.index]
    use_i = oi.ans & (~og.ans | (oi.score > og.score))
    ans = og.ans | oi.ans
    tp_pose = np.where(use_i, oi.tp_pose, og.tp_pose)
    te = np.where(use_i, oi.te, og.te)
    o = pd.DataFrame(dict(site=og.site.map(F.SHORT), env=og.env, band=q.loc[og.index, 'band'], ans=ans,
                          tp=ans & tp_pose, fp=ans & ~tp_pose, wp=ans & ~tp_pose & (te > 15), from_indoor=ans & use_i,
                          tp_g=og.ans & og.tp_pose, tp_i=oi.ans & oi.tp_pose), index=og.index)
    ng = pd.concat([dg[~dg.own], di[~di.own]])
    L.append(f'- combined: TP {int(o.tp.sum())}, FP {int(o.fp.sum())}, wrong place {int(o.wp.sum())}, control answers '
             f'{int(ng.ans.sum())} of {len(ng)} control runs; answers taken from the indoor map {int(o.from_indoor.sum())}')
    L.append(f'- TP per site CC / KC / OQ: ' + ' / '.join(str(int(o.tp[o.site == s].sum())) for s in ('CC', 'KC', 'OQ')) +
             f'; indoor {int(o.tp[o.env == "indoor"].sum())} of {int((o.env == "indoor").sum())}, outdoor '
             f'{int(o.tp[o.env == "outdoor"].sum())} of {int((o.env == "outdoor").sum())}')
    L.append(f'- general alone TP {int(o.tp_g.sum())}; indoor map alone TP {int(o.tp_i.sum())}')
    for nm, d in ((a.general, dg), (a.indoor, di)):
        n2 = d[(~d.own) | (d.own & (d.te > 15))]
        n2 = n2[np.isfinite(n2.s)]
        L.append(f'- highest negative score per map, {nm}: ' +
                 ' / '.join(f'{n2[n2.map_site == s].score.max():.2f}' for s in F.SITES))
    oo = di[di.own & (di.env == 'outdoor')]
    L.append(f'- outdoor queries on the own indoor map: answers {int(oo.ans.sum())}, TP {int((oo.ans & oo.tp_pose).sum())}, '
             f'FP {int((oo.ans & ~oo.tp_pose).sum())}, wrong place {int((oo.ans & ~oo.tp_pose & (oo.te > 15)).sum())}')
    t = o.groupby(['site', 'env', 'band']).agg(queries=('tp', 'size'), TP=('tp', 'sum'), TP_general=('tp_g', 'sum'),
                                               TP_indoor_map=('tp_i', 'sum'), FP=('fp', 'sum'))
    L += ['', '```', t.to_string(), '```']
    txt = '\n'.join(L)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + '\n')


if __name__ == '__main__':
    main()
