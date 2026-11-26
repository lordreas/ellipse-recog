"""Recall and false answers per map size, part 2: the decision without images and the counts (agent "scaling",
docs/sat_scaling.md section 8; TUNE PART ONLY; CPU). Needs ``sc_r1_check.py``.

Per map size and bins per piece: the re-scored lists (``g2_eval.write_list``, score2 = lsd), the rule of one view
with two thresholds of the tail rule 1e-3 -- (A) the value frozen on 2025-11-25 from the 2,460 km2 run
(``results/ni-thresholds.json``, 88.574), (B) the value fitted again on the control of that map size alone -- and the
rules of two views (``ni_decide.py decide``: earlier views only = the causal main variant, a later view allowed), on
the in-map lists and on their not-in-map controls. Then the per-query table and the summary:

- recall@1 after the count: the first hypothesis of the merged list is the true place (10 m, 5 deg; ORACLE);
- in the best 300: the true place is among the best 300 of the merged list (ORACLE);
- recall@1 after the check: the first hypothesis after the second check is the true place (ORACLE);
- per rule (one view; union with earlier views = "past", the main variant; union with a later view = "both"): found,
  near, wrong place (beyond 50 m), no answer, answers on the control (all false), precision = found / answers.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/sc_r1_decide.py
Output: results/sc-r1-queries.csv, results/sc-r1-recall.csv, fig/scaling/r1_recall.png.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_eval as G  # noqa: E402
from pc_eval import ang_diff, heading  # noqa: E402
from sc_analyze import map_area  # noqa: E402
from sc_run import REF  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

RES = f'{OUT}/results'
SIZES = (1, 4, 9, 16, 25, 49, 100)
BINS = ('b512', 'b256', 'b128')
RULES = (('past', 'causal union: one view or two earlier views'), ('both', 'union with a later view'),
         ('one', 'one view'))


def thresholds(name: str):
    d, c = G.load(name), G.load(name.replace('-s0-', '-s0-nim-'))
    rows = np.arange(len(d['frame']))
    t_in = G.tail_threshold(G.score_of(d, 'lsd'), d, rows, 300, 1e-3)
    t_c = G.tail_threshold(G.score_of(c, 'lsd'), c, rows, 300, 1e-3)
    return d, c, t_in, t_c


def main():
    frozen = json.load(open(f'{RES}/ni-thresholds.json'))['tk2460-t12-s0-rts']['thr']
    qz = np.load(f'{OUT}/pieces_runs/{REF}/s0/queries.npz')            # truth: evaluation only
    rows, summ = [], []
    for v in BINS:
        for P in SIZES:
            name = f'sc-r1-{v}-P{P}-s0-rts'
            if not os.path.exists(f'{RES}/g2-stats-{name}.npz'):
                continue
            d, c, t_in, t_c = thresholds(name)
            G.write_list(d, c, 'lsd', name, 300)
            src = f'sc-r1-hyp-{v}-P{P}.npz'
            L = np.load(f'{RES}/{src}')
            first_count = (np.hypot(*(L['t'][:, 0, :2] - qz['t']).T) <= 10.0) & \
                (ang_diff(L['head'][:, 0], np.array([heading(R) for R in qz['R']])) <= 5.0)   # ORACLE
            for kind, thr in (('A', frozen), ('B', t_c)):
                tag = f'sc-r1-{v}-P{P}-{kind}'
                cmd = ['env', '-u', 'PYTHONPATH', 'uv', 'run', 'python', 'scripts/aerial/ni_decide.py', 'decide',
                       '--list', f'pc-hyp1000-g2-{name}.npz', '--strip', '0', '--source', src, '--thr', repr(float(thr)),
                       '--tag', tag]
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                D = {r: pd.read_csv(f'{RES}/ni-{tag}-{r}.csv') for r in ('past', 'both')}
                C = {r: pd.read_csv(f'{RES}/ni-{tag}-{r}-nim.csv') for r in ('past', 'both')}
                df = D['past']
                assert np.array_equal(df.frame.to_numpy(), qz['frame'])
                acc = dict(past=D['past'].accepted.to_numpy(bool), both=D['both'].accepted.to_numpy(bool),
                           one=df.one_view.to_numpy(bool))
                cacc = dict(past=C['past'].accepted.to_numpy(bool), both=C['both'].accepted.to_numpy(bool),
                            one=C['past'].one_view.to_numpy(bool))
                tf = df.true_first.to_numpy(bool)
                wrong = (df.te > 50.0).to_numpy()
                for q in range(len(df)):
                    r = dict(bins=v, P=P, area_km2=map_area(P), thr_kind=kind, thr=float(thr), q=q,
                             frame=int(df.frame[q]), first_after_count=bool(first_count[q]),
                             true_in_300=bool(df.true_in_300[q]), first_after_check=bool(tf[q]),
                             score2=float(df.score2[q]), te=float(df.te[q]), re=float(df.re[q]),
                             partner_past=int(D['past'].partner[q]), partner_both=int(D['both'].partner[q]))
                    for rule in acc:
                        a = bool(acc[rule][q])
                        r[f'{rule}_answer'] = a
                        r[f'{rule}_found'] = a and bool(tf[q])
                        r[f'{rule}_wrong'] = a and bool(wrong[q])
                        r[f'{rule}_near'] = a and not tf[q] and not wrong[q]
                        r[f'{rule}_control_answer'] = bool(cacc[rule][q])
                    rows.append(r)
                n = len(df)
                s = dict(bins=v, P=P, area_km2=map_area(P), thr_kind=kind, thr=float(thr), thr_control=float(t_c),
                         thr_in_map=float(t_in), queries=n, recall1_count=int(first_count.sum()),
                         in300=int(df.true_in_300.sum()), recall1_check=int(tf.sum()))
                for rule in acc:
                    a = acc[rule]
                    f, w = int((a & tf).sum()), int((a & wrong).sum())
                    s[f'{rule}_found'], s[f'{rule}_wrong'] = f, w
                    s[f'{rule}_near'] = int(a.sum()) - f - w
                    s[f'{rule}_no_answer'] = int(n - a.sum())
                    s[f'{rule}_control'] = int(cacc[rule].sum())
                    s[f'{rule}_precision'] = f / max(int(a.sum()), 1)
                summ.append(s)
                print(f"{v} P={P:3d} ({map_area(P):7.1f} km2) {kind} thr {thr:7.3f}: recall@1 count {s['recall1_count']}, "
                      f"in 300 {s['in300']}, recall@1 check {s['recall1_check']} | past {s['past_found']}/{s['past_near']}/"
                      f"{s['past_wrong']}/{s['past_no_answer']} ctrl {s['past_control']} | both {s['both_found']}/"
                      f"{s['both_near']}/{s['both_wrong']} ctrl {s['both_control']} | one {s['one_found']}/"
                      f"{s['one_near']}/{s['one_wrong']} ctrl {s['one_control']}", flush=True)
    pd.DataFrame(rows).to_csv(f'{RES}/sc-r1-queries.csv', index=False)
    S = pd.DataFrame(summ)
    S.to_csv(f'{RES}/sc-r1-recall.csv', index=False)
    plot(S)


def upper(k: int, n: int) -> str:
    """k of n in percent; 0 of n with the 95% upper bound 3 / n (rule of three)."""
    return f'{100 * k / n:.1f}%' if k else f'0% (< {100 * 3 / n:.1f}%)'


def plot(S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = S[(S.bins == 'b512') & (S.thr_kind == 'A')].sort_values('P')
    gb = S[(S.bins == 'b512') & (S.thr_kind == 'B')].sort_values('P')
    n = g.queries.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogx(g.area_km2, 100 * g.recall1_count / n, 'o-', label='recall@1 after the vote and count')
    ax.semilogx(g.area_km2, 100 * g.recall1_check / n, 's-', label='recall@1 after the second check')
    ax.semilogx(g.area_km2, 100 * g.past_found / n, '^-', label='found by the causal decision, frozen threshold')
    ax.semilogx(gb.area_km2, 100 * gb.past_found / n, 'v--', label='found by the causal decision, threshold per size')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('tune queries (%)')
    ax.set_title('Recall against the map area')
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(f'{OUT}/fig/scaling', exist_ok=True)
    fig.savefig(f'{OUT}/fig/scaling/r1_recall.png', dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
