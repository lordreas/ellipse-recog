"""G4 with 3 repetitions against C1, G1, G2 (docs/lamaria_gnssokvis.md, section "G4 with 3 repetitions").

Reads data/work/demos/lamaria_gnssokvis/eval_runs.csv (written by colcfg_eval.py runs --study gnss; evaluation only,
no method reads this). Per run: mean +- std over the repetitions. Per set: mean of the per-run means, so a run with a
missing repetition keeps its weight. Left out: diverged runs (DIVERGED), and in the no-alignment errors the runs
without a global pose (GPS never initialised). Writes g4_reps.md next to the input.
Usage: scripts/lamaria/py.sh scripts/lamaria/g4_reps.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

GNS = Path('/home/leonard/git/ellipse-recog/data/work/demos/lamaria_gnssokvis')
ROWS = ['C1', 'G1', 'G2', 'G4']
DIVERGED = [('C1', 'R_12_10cp', 2), ('G4', 'sequence_2_11', 3)]
SETS = {'A': ['sequence_2_11', 'R_11_5cp', 'R_12_10cp', 'sequence_1_19'], 'B': ['R_13_15cp', 'sequence_1_20']}
A3 = ['sequence_2_11', 'R_11_5cp', 'R_12_10cp']     # set A runs where G1 has a global pose
METRICS = [('c_se3', 'Causal ATE SE(3) [m]'), ('ba_se3', 'Final ATE after final BA, SE(3) [m]'),
           ('na_c_h', 'No-alignment error, causal, horizontal RMS [m]'),
           ('na_f_h', 'No-alignment error after final BA, horizontal RMS [m]'),
           ('d60_med', '60 s drift, median [m]'), ('jump_win_share', 'Share of 60 s windows with a jump')]


def main():
    d = pd.read_csv(GNS / 'eval_runs.csv')
    d = d[d.cfg.isin(ROWS)].copy()
    for c, s, r in DIVERGED:
        d = d[~((d.cfg == c) & (d.seq == s) & (d.rep == r))]
    never = d.gps_never_init.astype(str).isin(['True', '1', '1.0'])
    d.loc[never, ['na_c_h', 'na_f_h']] = np.nan
    L = []
    for m, name in METRICS:
        g = d.groupby(['seq', 'cfg'])[m]
        mean, std, n = g.mean().unstack(), g.std().unstack(), g.count().unstack()
        rows = [r for r in ROWS if r in mean.columns and mean[r].notna().any()]
        L += [f'### {name}', '', '| Run | ' + ' | '.join(rows) + ' |', '|---' * (len(rows) + 1) + '|']
        for s in SETS['A'] + SETS['B']:
            cells = []
            for r in rows:
                k = int(n.loc[s, r])
                cells.append('-' if k == 0 else f'{mean.loc[s, r]:.2f}' + (f' ± {std.loc[s, r]:.2f}' if k > 1 else '')
                             + ('' if k == 3 else f' ({k} of 3)'))
            L.append(f'| {s} | ' + ' | '.join(cells) + ' |')
        for lab, runs in [('Set A', SETS['A']), ('Set A without sequence_1_19', A3), ('Set B', SETS['B'])]:
            L.append(f'| **{lab}** | ' + ' | '.join(f'{mean.loc[runs, r].mean():.2f}' for r in rows) + ' |')
        L.append('')
    (GNS / 'g4_reps.md').write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
