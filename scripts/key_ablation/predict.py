"""The three model predictions of the key ablation against the measurements (docs/key_ablation.md section 5).
Reads eval.json, the oracle files and the map-only files; prints markdown tables.

P1 larger tuples repeat less, about q^n: share of query tuples whose n landmarks all have a map landmark within
   1 m at the true pose, against q^n (q = share of single landmarks found again); and the share whose partner
   tuple is in the map table (formed in a map view and kept by the stop list).
P2 chance votes per cell do not grow along roads: votes of the best wrong hypothesis (more than 15 m away) on the
   own map against the votes of the best hypothesis on the 100 km map without the own map (x100).
P3 the count needed grows with log map size: with an exponential tail the count at a fixed chance grows by
   sigma * ln(M_x100 / M_own) (M = map tuples). Predicted level against the largest excess count seen on x100.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('ka_evaluate', HERE / 'evaluate.py')
EV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EV)


def main():
    ev = json.loads((C.SMALL / 'eval.json').read_text())
    by = {(r['qset'], r['variant'], r['step']): r for r in ev}
    print('### P1: repeat of tuples (own map, queries within 5 m of a map keyframe)\n')
    print('| set | variant | n | q | q^n | all n found again | partner tuple in the map table |')
    print('|---|---|---|---|---|---|---|')
    for f in sorted((C.SMALL / 'oracle').glob('*.json')):
        o = json.loads(f.read_text())
        print(f"| {o['qset']} | {o['variant']} | {o['n']} | {o['q']:.3f} | {o['q_n']:.3f} | {o['share_repeat']:.3f} | "
              f"{o['share_in_table']:.3f} |")
    print('\n### P2 and P3: chance votes and counts, own map against x100\n')
    print('| set | variant | votes best wrong, own (median) | votes best, x100 (median / p99) | sigma | theta own | '
          'own null: best excess p99 / max | M x100 / M own | p99 predicted at x100 | excess best, x100 (p99 / max) | '
          'answers on x100 |')
    print('|' + '---|' * 11)
    for (qs, v, st), r in sorted(by.items()):
        if st != 'own' or (qs, v, 'x100') not in by:
            continue
        x = by[(qs, v, 'x100')]
        lev = EV.levels(qs, v)
        sig = lev['tb']['sigma'] if lev and lev['tb'] else float('nan')
        ratio = x['map_tuples'] / r['map_tuples']
        nb = EV.mn().file_rule(np.load(C.BIG / 'null' / f'{qs}_{v}.npz'))['best']
        nb = nb[np.isfinite(nb)]
        p99 = float(np.percentile(nb, 99))
        pred = p99 + sig * math.log(ratio)
        print(f"| {qs} | {v} | {r.get('votes_wrong_med', float('nan')):.0f} | {x.get('votes_wrong_med', float('nan')):.0f}"
              f" / {x.get('votes_wrong_p99', float('nan')):.0f} | {sig:.2f} | {r['theta']:.1f} | {p99:.1f} / {nb.max():.1f} | {ratio:.0f} | "
              f"{pred:.1f} | {x.get('excess_wrong_p99', float('nan')):.1f} / {x.get('excess_wrong_max', float('nan')):.1f}"
              f" | {x['answers']} |")


if __name__ == '__main__':
    main()
