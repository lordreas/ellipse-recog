"""More numbers of the held-out run (agent "fwopp"; from the per-scan tables of ``fo_ho_eval.py`` only):
fall-off with the distance to the map drive in finer bands, the near and wrong answers one by one, the per-set
comparison with the tuning part.

    env -u PYTHONPATH uv run python scripts/limits/fo_ho_more.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402

FINE = [0, 5, 15, 20, 25, 30, 35, 40, 45, 50, 60, 100, 150, np.inf]


def main():
    import pandas as pd
    lines = ['# Held-out run: more numbers (from tables/fo-ho-*.csv)', '']
    for kind in ('ho', 'sameall'):
        d = pd.read_csv(L.TABLES / f'fo-ho-{kind}.csv')
        lines += [f'## {kind}: found by distance to the map drive (reference -> single scan -> full)', '',
                  '| distance m | scans | reference | single scan | full | control answers |', '|---|---|---|---|---|---|']
        for a, b in zip(FINE[:-1], FINE[1:]):
            m = (d.near_map_m >= a) & (d.near_map_m < b)
            if not m.any():
                continue
            g = d[m]
            ctl = int(g.ctl_any.sum()) if 'ctl_any' in g else 0
            lab = f'{a}-{b:g}' if np.isfinite(b) else f'over {a}'
            lines.append(f"| {lab} | {len(g)} | {int((g.ref_cls == 'found').sum())} | "
                         f"{int((g.single == 'found').sum())} | {int((g.full == 'found').sum())} | {ctl} |")
        bad = d[d.full.isin(['near', 'wrong'])]
        lines += ['', f'{kind}: near and wrong answers of the full form ({len(bad)}):', '']
        for r in bad.itertuples():
            lines.append(f'- {r.uid} {r.full}, step {r.step}, near_map_m {r.near_map_m:.1f}, check pose error '
                         f'{r.te:.2f} m / {r.re:.2f} deg (reference answers carry their own class)')
        lines.append('')
    (L.OUT / 'fo-ho-more.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
