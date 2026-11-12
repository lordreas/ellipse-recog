"""Pose-search bound on the TreeLoc++ tree observations (inter pairs), against the offset-corrected truth.

Usage: env -u PYTHONPATH uv run python scripts/forest/bound_d3.py --query V03 --map V04 --stride 5 [--radius 0.4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d3_treeloc import build_map, session_offset  # noqa: E402
from pose_bound import PoseBound  # noqa: E402
from treeloc_data import FOREST, REPO, in_test_polygons, load_session  # noqa: E402


def main(a):
    import torch
    torch.cuda.set_per_process_memory_fraction(2.0 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    cfg = tomllib.loads((REPO / 'configs/forest/d3.toml').read_text())
    Sq, Sm = load_session('inter', a.query), load_session('inter', a.map)
    off = session_offset(Sq, Sm)
    lm = build_map(Sm, np.arange(len(Sm.index)), cfg['map']['merge_radius'], cfg['map']['min_obs'])
    pb = PoseBound(lm.x, radius=a.radius, cell=a.radius / 2)
    rows = []
    t0 = time.perf_counter()
    for qi in np.flatnonzero(in_test_polygons(Sq.xy))[::a.stride]:
        P = Sq.pose_lev(qi)
        r = pb(Sq.trees[qi], float(np.arctan2(P[1, 0], P[0, 0])), P[:3, 3] + off)
        rows.append(dict(query=int(Sq.index[qi]), n=r['n'], true=r['true'], false=r['false'], ok=r['ok']))
    df = pd.DataFrame(rows)
    name = f'bound_q{a.query[1:]}_m{a.map[1:]}_r{a.radius}'
    df.to_csv(FOREST / 'results' / f'{name}.csv', index=False)
    s = dict(queries=len(df), bound=float(df.ok.mean()), passed=int(df.ok.sum()), true_med=float(df.true.median()),
             false_med=float(df.false.median()), false_max=int(df.false.max()), s_per_query=(time.perf_counter() - t0) / len(df))
    (FOREST / 'results' / f'{name}.json').write_text(json.dumps(s, indent=1))
    print(name, s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--query', default='V03')
    ap.add_argument('--map', default='V04')
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--radius', type=float, default=0.4)
    main(ap.parse_args())
