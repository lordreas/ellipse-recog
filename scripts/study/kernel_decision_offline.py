"""The decision without a line applied offline to the groups stored by a kernel run (debug files of ours_gpu:
group_count, group_votes, group_t, n, vote_total), with the inputs of the engine (chance table of the map, number
of map views); counts of answered queries per set and, with the truth (evaluator), right / wrong.

    env -u PYTHONPATH uv run python scripts/study/kernel_decision_offline.py scale-k-fw-tri-k --split freeway
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.core.decision import chance_at, chance_table, decide_nfa
    from ellipse_recog.eval.runner import SequenceCache, load_results
    from ellipse_recog.landmarks.map import LandmarkMap
    from ellipse_recog.methods.ours_engine import boreas_views
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--split', default='freeway')
    ap.add_argument('--radius', type=float, default=0.8)
    a = ap.parse_args()
    wd = work_root() / 'maps' / a.split / 'ours-681279b46ff1'
    cache = work_root() / 'demos' / 'scale' / 'kernels' / 'chance' / f'{a.split}-ours-681279b46ff1-r{a.radius}.npz'
    lm = LandmarkMap.load(wd / 'landmarks.npz')
    if cache.exists():
        z = np.load(cache)
        table = dict(key=z['key'], p=z['p'], cell=float(z['cell']), origin=z['origin'], default=float(z['default']))
    else:
        table = chance_table(lm.xyz, a.radius)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **table)
    views = len(boreas_views(lm))
    run_dir = work_root() / 'runs' / a.run
    df = load_results(run_dir)
    seqs = SequenceCache(None)
    rows = []
    for r in df.itertuples():
        p = run_dir / 'debug' / r.method / f'{r.uid}.npz'
        z = np.load(p)
        if 'group_count' not in z.files:
            rows.append(dict(uid=r.uid, set=r.set, label=r.label, answered=False))
            continue
        # positions from the integer centimetres (the runner stores float debug arrays as float16)
        cnt, vts, t = z['group_count'], z['group_votes'], z['group_t_cm'].astype(np.float64) / 100.0
        top = int(np.lexsort((-vts, -cnt))[0])
        best, score, det = decide_nfa(cnt, vts, t, int(z['n']), int(z['vote_total']), chance_at(table, t[top]),
                                      None, min_tests=views)
        row = dict(uid=r.uid, set=r.set, label=r.label, answered=best is not None)
        if best is not None:
            T = seqs(r.sequence).gt_T_map_lidar(int(r.lidar_stamp))          # truth: evaluator only
            yaw = float(z['group_yaw'][best])
            dyaw = abs((yaw - math.atan2(T[1, 0], T[0, 0]) + math.pi) % (2 * math.pi) - math.pi)
            row.update(te=float(np.linalg.norm(t[best] - T[:3, 3])), dyaw_deg=math.degrees(dyaw))
        rows.append(row)
    d = pd.DataFrame(rows)
    out = []
    for st, g in d.groupby('set'):
        ans = g[g.answered]
        right = ((ans.te <= 2) & (ans.dyaw_deg <= 5)).sum() if len(ans) else 0
        out.append(dict(set=st, n=len(g), answered=int(len(ans)), right_2m5deg=int(right),
                        wrong_place=int((ans.te > 15).sum()) if len(ans) else 0))
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == '__main__':
    main()
