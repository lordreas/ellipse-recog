"""Identity check (agent "fwopp"): the reference with the object check, re-run by ``fo_run.py`` through the method's own
``localize``, against the stored held-out run ``runs/lv-ho-fw`` (tuning part and same-direction guard: answers and
poses) and against the per-scan class table. Set E of Glen Shields was never run against the freeway map before;
its reference answers must be none.

    env -u PYTHONPATH uv run python scripts/limits/fo_identity.py --tag l512
    env -u PYTHONPATH uv run python scripts/limits/fo_identity.py --tag horef --sets ho sameall fn gse   # held-out run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='l512')
    ap.add_argument('--sets', nargs='+', default=['tune', 'same', 'gse'])
    a = ap.parse_args()
    stored = {}
    for line in open(L.STORED_RUN / 'results' / f'{L.OBJ}.jsonl'):
        r = json.loads(line)
        stored[r['uid']] = r
    per = L.perscan().set_index('uid')
    for kind in a.sets:
        d = pd.read_csv(L.OUT / 'runs' / f'{a.tag}-{kind}.csv')
        if kind == 'gse':
            v = d.ref_cls.value_counts().to_dict()
            print(f'{kind}: {len(d)} scans, reference answers {v}')
            continue
        same_cls = same_pose = 0
        dmax = 0.0
        for r in d.itertuples():
            s = stored[r.uid]
            same_cls += int(per.loc[r.uid, 'obj'] == r.ref_cls)
            if s['est'] is None:
                same_pose += int(r.ref_cls == 'none')
            elif r.ref_cls != 'none':
                T = np.asarray(s['est']).reshape(4, 4)
                dd = float(np.linalg.norm(T[:3, 3] - [r.ref_x, r.ref_y, r.ref_z]))
                dmax = max(dmax, dd)
                same_pose += int(dd < 1e-6)
        print(f'{kind}: {len(d)} scans; class equal to the per-scan table {same_cls}; answer equal to the stored run '
              f'{same_pose} (largest position difference {dmax:.2e} m); classes {d.ref_cls.value_counts().to_dict()}')


if __name__ == '__main__':
    main()
