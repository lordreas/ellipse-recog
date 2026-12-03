"""Frozen row 11 on Bodleian Library (docs/spires_tls_bench.md, section 23.2): round-10 plain count c at 0.3 m,
rule b; second use of the opened site; values from round 10. Reads fair/prep_<variant>.pkl of tls_fair.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tls_fair as F  # noqa: E402

ROW11 = {'B': (22.0, 12.0), 'C': (20.0, 8.0), 'D': (41.0, 8.0)}


def main():
    from ellipse_recog.geometry import pose_errors
    T = F.fair_truth()
    out = ['| row | variant | found / near / wrong | indoor / outdoor found | control: Bodleian on development maps '
           '(of 999) | control: development on Bodleian (of 1,294) |', '|---|---|---|---|---|---|']
    for var, (th, de) in ROW11.items():
        o = dict(true=0, near=0, wrong=0, own=0, dev=0, tin=0, tout=0)
        for r in pd.read_pickle(F.FAIR / f'prep_{var}.pkl'):
            if not r['k']:
                continue
            c = r['c'][:, 0]
            i = int(np.argmax(c))
            far = np.hypot(*(r['t'][:, :2] - r['t'][i, :2]).T) > 5.0
            far[i] = False
            if not (c[i] >= th and c[i] - (c[far].max() if far.any() else 0.0) >= de):
                continue
            if r['form'] == 'own':
                P = F.E._pose_scan(dict(R=r['R'][i].tolist(), t=r['t'][i].tolist(), Rlev=np.asarray(r['Rlev'])))
                te, re = pose_errors(P, T[r['uid']])
                lab = 'true' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'
                o[lab] += 1
                if lab == 'true':
                    o['tin' if r['env'] == 'indoor' else 'tout'] += 1
            elif r['form'] == 'dev_on_bl':
                o['dev'] += 1
            else:
                o['own'] += 1
        out.append(f"| 11 | {var} | {o['true']} / {o['near']} / {o['wrong']} | {o['tin']} / {o['tout']} | "
                   f"{o['own']} | {o['dev']} |")
    print('\n'.join(out))


if __name__ == '__main__':
    main()
