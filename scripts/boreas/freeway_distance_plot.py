"""Plain plot: share of found freeway queries against the distance between the query and the map drive.

    env -u PYTHONPATH uv run python scripts/boreas/freeway_distance_plot.py

Reads the per-query table of the held-out run of the object check (data/work/demos/limits/tables/lv-ho-fw-perquery.csv:
reference triples and triples with the object check) and the quad reference of the run ref2-gpu-fw. Found = within
2 m and 5 deg. The 5,178 Glen Shields frames of the set FN (not on the freeway) are left out.
Output: data/work/demos/limits/fig/freeway_found_by_distance.png
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORK = Path(os.environ.get('WORK_ROOT', 'data/work'))
BANDS = [0, 5, 15, 20, 25, 30, 35, 40, 45, 50, 150]


def quad_status():
    out = {}
    for line in open(WORK / 'runs/ref2-gpu-fw/results/v3_quat_nb_q8.jsonl'):
        r = json.loads(line)
        ok = False
        if r.get('est') is not None:
            E, G = np.array(r['est'], float).reshape(4, 4), np.array(r['gt'], float).reshape(4, 4)
            te = np.linalg.norm(E[:3, 3] - G[:3, 3])
            re = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1)))
            ok = te <= 2 and re <= 5
        out[(r['sequence'], int(r['lidar_stamp']))] = ok
    return out


def main():
    d = pd.read_csv(WORK / 'demos/limits/tables/lv-ho-fw-perquery.csv')
    d = d[d['set'] != 'FN']
    q = quad_status()
    d['quad'] = [q[(s, int(t))] for s, t in zip(d['sequence'], d['lidar_stamp'])]
    d['band'] = pd.cut(d['near_map_m'], BANDS, right=False)
    g = d.groupby('band', observed=True)
    n = g.size()
    rows = pd.DataFrame({'queries': n, 'triples': g['cls_ref'].apply(lambda s: (s == 'found').mean()),
                         'check': g['cls_obj'].apply(lambda s: (s == 'found').mean()), 'quads': g['quad'].mean()})
    print(rows.round(3).to_string())
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(x, 100 * rows['check'], 'o-', c='#009E73', label='triples with the object check')
    ax.plot(x, 100 * rows['triples'], 's-', c='#0072B2', label='triples')
    ax.plot(x, 100 * rows['quads'], '^-', c='#E69F00', label='quads')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{int(b.left)}-{int(b.right)}\n({k:,})' for b, k in zip(rows.index, rows['queries'])], fontsize=8)
    ax.set_xlabel('distance between the query and the map drive (m), with the number of queries')
    ax.set_ylabel('found queries (%)')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    fig.suptitle('Freeway (57 km map): found queries against the distance to the map drive')
    fig.tight_layout()
    out = WORK / 'demos/limits/fig/freeway_found_by_distance.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print('wrote', out)


if __name__ == '__main__':
    main()
