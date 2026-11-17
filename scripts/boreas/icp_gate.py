"""What the common ICP does to right answers, and the same with a fitness gate (reference, user's request of
2026-11-17). Offline from the stored columns of each run (pose error before and after the ICP, ICP fitness);
no run is changed. The gate (ellipse_recog.eval.metrics.FITNESS_GATE) was chosen on Glen Shields validation only.
  env -u PYTHONPATH uv run python scripts/boreas/icp_gate.py
Output: data/work/demos/freeway/icp_gate.csv (per data set and set), icp_gate_sweep.csv (per gate value)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.eval import metrics as M  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

GROUPS = {
    'Glen Shields validation, triples': ('ours_engine_tri', ['engine-tri-val']),
    'Glen Shields validation, quads': ('ours_engine', ['engine-val']),
    'Glen Shields test, triples': ('ours_engine_tri', ['engine-tri-test-ab', 'engine-tri-test-c', 'engine-tri-test-de']),
    'Freeway, triples': ('ours_engine_tri', ['freeway-tri', 'freeway-tri-fc']),
    'Freeway, quads': ('ours_engine', ['freeway-quad', 'freeway-quad-fc']),
}


def counts(d, icp):
    return {lv: int(M.correct(d, lv, icp).sum()) for lv, _, _ in M.LEVELS}


if __name__ == '__main__':
    rows, sweep = [], []
    for label, (meth, runs) in GROUPS.items():
        d = pd.concat([load_results(REPO / 'data/work/runs' / r) for r in runs], ignore_index=True)
        d = d[d.method == meth].drop_duplicates('uid').reset_index(drop=True)
        fit = pd.to_numeric(d.get('fitness'), errors='coerce')
        for st, g in list(d.groupby('set', sort=False)) + [('all', d)]:
            before, after, gate = counts(g, False), counts(g, True), counts(g, 'gate')
            r2, r2i = M.correct(g, '2m5d'), M.correct(g, '2m5d', True)
            f = pd.to_numeric(g.get('fitness'), errors='coerce')
            rows.append(dict(data=label, set=st, queries=len(g), answered=int((g.status == 'ok').sum()),
                             **{f'{k}_before': v for k, v in before.items()}, **{f'{k}_icp': v for k, v in after.items()},
                             **{f'{k}_gate': v for k, v in gate.items()},
                             moved_out_2m5d=int((r2 & ~r2i).sum()), moved_in_2m5d=int((~r2 & r2i).sum()),
                             left_place=int((M.correct(g, 'place') & ~M.correct(g, 'place', True)).sum()),
                             fitness_med_kept=float(f[r2 & r2i].median()) if (r2 & r2i).any() else np.nan,
                             fitness_min_kept=float(f[r2 & r2i].min()) if (r2 & r2i).any() else np.nan,
                             fitness_max_moved=float(f[r2 & ~r2i].max()) if (r2 & ~r2i).any() else np.nan,
                             gate_keeps_method_pose=int(((f < M.FITNESS_GATE) & (g.status == 'ok')).sum())))
        te0, re0 = M.errors(d, False)
        te1, re1 = M.errors(d, True)
        for tau in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            use = (fit.fillna(0).to_numpy() >= tau) & np.isfinite(te1)
            te, re = np.where(use, te1, te0), np.where(use, re1, re0)
            sweep.append(dict(data=label, gate=tau, icp_used=int((use & np.isfinite(te0)).sum()),
                              **{lv: int(((te <= t) & (re <= r)).sum()) for lv, t, r in M.LEVELS}))
    out = REPO / 'data/work/demos/freeway'
    t, s = pd.DataFrame(rows), pd.DataFrame(sweep)
    t.to_csv(out / 'icp_gate.csv', index=False)
    s.to_csv(out / 'icp_gate_sweep.csv', index=False)
    with pd.option_context('display.width', 280, 'display.max_columns', 40, 'display.max_rows', 200):
        cols = ['data', 'set', 'queries', '2m5d_before', '2m5d_icp', '2m5d_gate', 'moved_out_2m5d', 'left_place', 'place_before',
                'place_icp', 'place_gate', '0.25m2d_before', '0.25m2d_icp', '0.25m2d_gate', 'fitness_min_kept', 'fitness_max_moved']
        print(t[cols].round(2).to_string(index=False))
        print()
        print(s.to_string(index=False))
