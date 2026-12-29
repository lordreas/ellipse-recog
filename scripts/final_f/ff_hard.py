"""Third test F on the hard out-of-map queries of docs/calibration.md section 2 (statistics A, rate 1e-3): the 7 false
answers of the two-test rule run again (same map, the list widened to 50 hypotheses as in calibration/hard.py), now
with the engine's object count; o of the hard pick (hypotheses within 30 m of the truth dropped, first 5 of the rest),
O from the object count of the map's views (f3 map files; Road Trip: the audit's views with the split counts), F.
Evaluation side (the truth position is used for the hole, as in calibration/analyze.py).

  ff_hard.py run       writes data/work/demos/final_f/tables/hard.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'calibration'))
sys.path.insert(0, str(HERE))
import ff  # noqa: E402
import analyze as AN  # noqa: E402
import common as C  # noqa: E402
import hard as HD  # noqa: E402
import map_null as MN  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402
LEVEL_F_HANDSET = 3.7   # hand-set level of F of 2026-12-24 (decision until 2026-12-29); only to reproduce old rows

SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong', 'rt_farm', 'rt_short', 'rt_l0806', 'rt_l1204', 'rt_l0718')


def obj_tail(stat, data, mkey):
    if stat.startswith('rt_'):
        z = dict(np.load(ff.AUD / 'obj' / f'{mkey}_views.npz'))
        v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
        ok = np.isfinite(v['best'])
        return MS.tail_model(v['obj'][ok]), int(ok.sum())
    MN.set_mode('f3')
    if MN.src(data, mkey) is None:
        return None, 0
    b = MN.bg(data, mkey)
    MN.set_mode('')
    return MS.tail_model(b['obj'][np.isfinite(b['obj'])]), len(b['best'])


def main():
    plan = json.loads((HD.HARD / 'plan.json').read_text())
    out = []
    for name in SETS:
        o = np.load(C.BIG / 'hard' / f'scores_{name}.npz')
        H = AN.hard_rows(name)
        sel = np.flatnonzero(np.isfinite(o['b']) & (o['SA'] >= 3) & (o['GA'] >= 3))
        for i in sel:
            r = H['rows'][i]
            job = next(j for j in plan[name] if j['mkey'] == r['mkey'])
            lcm = HD.method_for(job['data'])
            wd = HD.ensure_map(lcm, job)
            lcm.load(wd)
            m = lcm.m
            m.lmrule['top'] = 50
            import lc as L
            p = np.zeros((0, 3), np.float32) if m.extract.path(r['uid']).exists() else HD.scan_of(job, r)
            d = m.localize(L._frame(r['uid'], p), None).debug
            sc = np.asarray(d['lm_score'], float)
            ob = np.asarray(d['lm_obj'], float)
            same = bool(np.allclose(sc[:len(r['h']['score'])], r['h']['score'], equal_nan=True))
            pk = int(o['p'][i])
            to, V = obj_tail(job['stat'], job['data'], r['mkey'])
            O = float(-np.log10(MS.tail_p(np.array([ob[pk]]), to)[0])) if to is not None else float('nan')
            F = float(MS.fisher(o['SA'][i], O)) if to is not None else float('nan')
            te = float(np.hypot(*(np.asarray(r['h']['t'])[pk][:2] - H['pos'][i][:2])))
            rec = dict(set=name, seq=r['seq'], frame=r.get('frame'), mkey=r['mkey'], te=te, S=float(o['SA'][i]),
                       G=float(o['GA'][i]), o=float(ob[pk]), O=O, F=F, views=V, scores_equal_stored=same,
                       answered_with_F=bool(F >= LEVEL_F_HANDSET))
            print(json.dumps(rec), flush=True)
            out.append(rec)
    (ff.OUT / 'tables').mkdir(parents=True, exist_ok=True)
    (ff.OUT / 'tables' / 'hard.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
