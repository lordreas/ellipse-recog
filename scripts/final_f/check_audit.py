"""Check of the third test F in src (ellipse_recog.core.map_statistics) against the audit (docs/fp_audit.md 5.2):
the audit's development rows (fp_table.sets) once with the audit's own functions and once with the view statistics,
tail model, object evidence and Fisher rule of src; largest difference of O and F, and the development false answers
that each removes. Reads the audit's work files only (no engine run)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fp_audit'))
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import fp_table as FT  # noqa: E402
import obj_rule as O  # noqa: E402
from ellipse_recog.core import map_statistics as MS  # noqa: E402
LEVEL_F_HANDSET = 3.7   # hand-set level of F of 2026-12-24 (decision until 2026-12-29); only to reproduce old rows

OUT = Path('/home/leonard/git/ellipse-recog/data/work/demos/final_f')


def vsf_src(paths, drop=30.0, top=5, window=False):
    """obj_rule.view_sample_files with map_statistics.view_statistics (obj = the object column of the audit split)."""
    out = []
    for p in paths:
        z = dict(np.load(p))
        r = MS.view_statistics(dict(z, obj=z['split'][..., 1]), drop, top, window=window)
        c = MS.view_statistics(dict(z, obj=z['split'][..., 2]), drop, top, window=window)['obj']
        ok = np.isfinite(r['best'])
        out.append(np.c_[r['best'][ok], r['lead'][ok], r['obj'][ok], c[ok]])
    return np.concatenate(out) if out else np.zeros((0, 4))


def run(patch):
    if patch:
        O.view_sample_files = vsf_src
        O.O = lambda o, t: -MS.np.log10(MS.tail_p(np.asarray(o, float), t))
        O.fisher = MS.fisher
    res = {}
    for st, row, d in FT.sets():
        F = O.fisher(d['S'].to_numpy(float), d['O'].to_numpy(float))
        res[(st, row)] = (d.reset_index(drop=True), np.asarray(F, float))
    return res


def main():
    a = run(False)
    b = run(True)
    rep, tot = {}, dict(neg=0, removed_audit=0, removed_src=0)
    for k in a:
        da, Fa = a[k]
        db, Fb = b[k]
        assert len(da) == len(db)
        ok = np.isfinite(Fa) & np.isfinite(Fb)
        ok_s = np.isfinite(da['s'].to_numpy(float))
        base = ok_s & (da['S'].to_numpy(float) >= 3) & (da['G'].to_numpy(float) >= 3)
        neg = da['lab'].isin(['wrong', 'control']).to_numpy() & base
        rep[f'{k[0]} {k[1]}'] = dict(rows=len(da), max_abs_O=float(np.nanmax(np.abs(da['O'] - db['O']))),
                                     max_abs_F=float(np.max(np.abs(Fa[ok] - Fb[ok]))),
                                     negatives_passing_S_G=int(neg.sum()),
                                     removed_audit=int((neg & (Fa < 3.7)).sum()),
                                     removed_src=int((neg & (Fb < LEVEL_F_HANDSET)).sum()),
                                     found_lost_audit=int((base & (da['lab'] == 'found').to_numpy() & (Fa < 3.7)).sum()),
                                     found_lost_src=int((base & (da['lab'] == 'found').to_numpy() & (Fb < LEVEL_F_HANDSET)).sum()))
        tot['neg'] += int(neg.sum())
        tot['removed_audit'] += int((neg & (Fa < 3.7)).sum())
        tot['removed_src'] += int((neg & (Fb < LEVEL_F_HANDSET)).sum())
    rep['total'] = tot
    rep['max_abs_F_all'] = max(v['max_abs_F'] for k, v in rep.items() if k not in ('total',) and isinstance(v, dict)
                               and 'max_abs_F' in v)
    print(json.dumps(rep, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'check_audit.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
