"""Pose-search bound (x, y, yaw) for D2 landmark sets (generic objects or oracle stems), revisits in one session.

Same maps as ``d2_digiforests.py eval`` (scans outside the query's block and its neighbours).
Usage: env -u PYTHONPATH uv run python scripts/forest/bound_d2.py --plot m1 --variant default --kind objects
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d2_digiforests import CFG, OUT, Sess, build_map, session_name, sessions  # noqa: E402
from digiforests import REPO  # noqa: E402
from pose_bound import PoseBound  # noqa: E402


def main(a):
    import torch
    torch.cuda.set_per_process_memory_fraction(2.0 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    cfg = tomllib.loads(CFG.read_text())
    rows = []
    for s in sessions(a.plot):
        S = Sess(OUT / f'{a.plot}_{session_name(s)}_{a.variant}.npz', a.kind)
        n = len(S.sets)
        B = cfg['map']['blocks']
        block = np.minimum((np.arange(n) * B) // n, B - 1)
        for b in range(B):
            lm = build_map(S, np.flatnonzero(np.abs(block - b) > 1), cfg['map']['merge_radius'], cfg['map']['min_obs'])
            pb = PoseBound(lm.x, radius=a.radius, cell=a.radius / 2, near_t=1.0, margin=2.0)
            for k in np.flatnonzero(block == b)[::a.stride]:
                P = S.pose(k)
                # the levelled frame is not exactly gravity-aligned: the bound works on the XY of the query
                # landmarks moved by the true rotation's tilt part, so that only yaw and XY are searched
                yaw = float(np.arctan2(P[1, 0], P[0, 0]))
                c, sn = np.cos(-yaw), np.sin(-yaw)
                Rz_inv = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
                q = S.sets[k] @ (Rz_inv @ P[:3, :3]).T          # tilt removed with the truth (diagnosis only)
                r = pb(q, yaw, P[:3, 3])
                rows.append(dict(session=session_name(s), scan=int(k), n=r['n'], true=r['true'], false=r['false'], ok=r['ok']))
            del pb
    df = pd.DataFrame(rows)
    name = f'bound_d2_{a.plot}_{a.variant}_{a.kind}'
    df.to_csv(REPO / 'data/work/demos/forest/results' / f'{name}.csv', index=False)
    s = dict(queries=len(df), bound=float(df.ok.mean()), true_med=float(df.true.median()),
             false_med=float(df.false.median()), radius=a.radius)
    (REPO / 'data/work/demos/forest/results' / f'{name}.json').write_text(json.dumps(s, indent=1))
    print(name, s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot', default='m1')
    ap.add_argument('--variant', default='default')
    ap.add_argument('--kind', default='objects')
    ap.add_argument('--radius', type=float, default=0.8)
    ap.add_argument('--stride', type=int, default=5)
    main(ap.parse_args())
