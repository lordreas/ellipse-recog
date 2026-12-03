"""Table of the BEVPlace++ Jetson bench (docs/jetson_bevplace.md) from the copied Jetson results.

    WORK_ROOT=... python scripts/jetson/bev_table.py <folder with the Jetson out/ files>
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
WS = {('bev', 'sub'): 24.5, ('bev', 'scan'): 15.3, ('bev', 'kitti'): 17.9,
      ('ours', 'sub'): 9.96, ('ours', 'scan'): 6.07, ('ours', 'kitti'): 2.83}
NAME = {'sub': 'Spires 1 s submap', 'scan': 'Spires single scan', 'kitti': 'KITTI 07 scan'}
STAGES = {'bev': ('bev_s', 'network_s', 'retrieve_s', 'verify_s'), 'ours': ('frontend_s', 'engine_s', 'decision_s')}

marks = {}
for ln in (D / 'marks.txt').read_text().splitlines():
    w = ln.split()
    if w[0] in ('idle', 'start'):
        marks.setdefault((w[1], w[2]), {})[w[0]] = float(w[3])
    elif w[0] == 'end':
        marks[(w[1], w[2])]['end'] = float(w[4])
ts = []
for ln in (D / 'tegrastats.log').read_text().splitlines():
    t = datetime.strptime(ln[:19], '%m-%d-%Y %H:%M:%S').timestamp()
    g = re.search(r'GR3D_FREQ (\d+)%', ln)
    p = re.search(r'VDD_IN (\d+)mW', ln)
    ts.append((t, int(g.group(1)), int(p.group(1)) if p else np.nan))
ts = np.array(ts)


def window(a, b):
    s = ts[(ts[:, 0] >= a) & (ts[:, 0] <= b)]
    return (np.mean(s[:, 1]), np.nanmean(s[:, 2]) / 1e3) if len(s) else (np.nan, np.nan)


print('| method | query type | n | stages, median / p90 ms | total median / p90 ms | workstation total ms | '
      'GPU load before % | board power W (idle / row) |')
print('|---|---|---|---|---|---|---|---|')
for m in ('bev', 'ours'):
    for s in ('sub', 'scan', 'kitti'):
        f = D / f'{m}_{s}_jetson.json'
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        st = r['stats']
        stages = '; '.join(f'{k[:-2]} {st[k][0]:.2f} / {st[k][1]:.2f}' for k in STAGES[m])
        k = marks.get((m, s), {})
        g0, p0 = window(k.get('idle', 0), k.get('start', 0))
        _, p1 = window(k.get('start', 0), k.get('end', 0))
        print(f"| {'BEVPlace++' if m == 'bev' else 'ours (GPU)'} | {NAME[s]} | {r['n']} | {stages} | "
              f"**{st['total_s'][0]:.2f} / {st['total_s'][1]:.2f}** | {WS[(m, s)]} | {g0:.0f} | {p0:.1f} / {p1:.1f} |")
