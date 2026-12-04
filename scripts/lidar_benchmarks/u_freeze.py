"""Freeze of U (docs/unified_method.md, before the test runs): one (theta, delta) per data set and task from the
development runs, policy of docs/spires_tls_bench.md 19.0 with the delta grid widened (the KITTI and MulRan pairs sat
at the end of 0-12). Output: OUT/unified_frozen.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import u_eval as U  # noqa: E402
import data as Dm  # noqa: E402

GRID = (0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80)


def cal(d):
    import tls_lmrules as T
    th, de, _, _ = T.calibrate(d['s'].to_numpy(float), d['g'].to_numpy(float), d['lab'].to_numpy(object), GRID,
                               T.MARGIN_COUNT, np.ones(len(d), bool))
    return float(th), float(de)


def main():
    res = {}
    for m in ('ours_u', 'ours_ua'):
        k = U.pd.concat(U.lc_data('kitti', m), ignore_index=True)
        mul = U.mulran_data(m)
        lc = mul[mul['part'] == 'lc']
        xs = mul[mul['part'] != 'lc']                    # Riverside01 -> 03 and its control
        nc = U.nclt_data() if m == 'ours_u' else U.nclt_xs_data(m)
        for name, d in (('kitti', k), ('mulran_lc', lc), ('mulran_xs', xs), ('nclt', nc)):
            th, de = cal(d)
            res[f'{m}/{name}'] = dict(theta=th, delta=de, dev=U.fmt(U.evaluate(d, th, de)))
            print(m, name, res[f'{m}/{name}'], flush=True)
    (Dm.OUT / 'unified_frozen.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
