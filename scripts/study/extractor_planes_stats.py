"""Extra statistics for docs/extractor_planes.md from the stored query tables and the landmark cache.

  env -u PYTHONPATH uv run python scripts/study/extractor_planes_stats.py --dataset gs

Per extractor: landmarks per scan (min, median, max), queries with at least 1 / 4 landmarks, quads per scan,
position error of matched landmarks (median and 90th percentile of the per-query medians), share within 0.2 m
of the matched ones; per query scan: large planes, lines, removed share (medians, p10-p90).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
sys.path.insert(0, str(REPO / 'src'))
import extractor_planes as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['gs', 'spires', 'spires_sub'])
    a = ap.parse_args()
    d = E.OUT / a.dataset
    names = [n for n in list(E.EXTRACTORS) + ['objects_gtlevel'] if (d / f'queries_{n}.csv').exists()]
    rows = []
    for n in names:
        q = pd.read_csv(d / f'queries_{n}.csv')
        e = q[q['n'] > 0]
        rows.append(dict(extractor=n, queries=len(q), n_min=q['n'].min(), n_med=q['n'].median(), n_max=q['n'].max(),
                         q_ge1=int((q['n'] >= 1).sum()), q_ge4=int((q['n'] >= 4).sum()),
                         quads_med=q['quads'].median(), quads_p90=q['quads'].quantile(0.9),
                         qmatched_med=q['quads_matched'].median(), q_qmatched_ge10=int((q['quads_matched'] >= 10).sum()),
                         matched_total=int(e['n_matched_08'].sum()), landmarks_total=int(e['n'].sum()),
                         err_med=e['err_med_08'].median(), err_p90=e['err_med_08'].quantile(0.9),
                         within02_of_matched=float((e['rep_0.2'] * e['n']).sum() / max(e['n_matched_08'].sum(), 1))))
    t = pd.DataFrame(rows).set_index('extractor')
    items = pd.read_csv(d / 'items.csv')
    q_uids = items[items['set'] != 'map']['uid']
    info = []
    for u in q_uids:
        p = d / 'cache' / f'{u}.npz'
        if p.exists():
            info.append(json.loads(str(np.load(p)['info'])))
    info = pd.DataFrame(info)
    cols = [c for c in ('n_points', 'n_voxels', 'planar', 'n_surfaces', 'n_large', 'removed', 'n_lines',
                        't_planes', 't_clusters', 't_corners', 't_objects', 'imu_tilt_err_deg') if c in info]
    s = info[cols].quantile([0.1, 0.5, 0.9]).T
    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.float_format', '{:.3f}'.format):
        txt = f'{a.dataset}\n\n{t.to_string()}\n\nquery scans ({len(info)}), quantiles 10 / 50 / 90:\n{s.to_string()}'
    (d / 'stats.txt').write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
