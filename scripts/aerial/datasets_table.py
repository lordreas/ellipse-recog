"""Table of the prepared MARS-LVIG runs (docs/aerial_datasets.md section 3.2) from the summaries of the preparation
and the checks.

    env -u PYTHONPATH uv run python scripts/aerial/datasets_table.py
"""
from __future__ import annotations

import datetime
import json
import os

import numpy as np

D = '/home/leonard/git/ellipse-recog/data/datasets/mars_lvig'
O = '/home/leonard/git/ellipse-recog/data/work/demos/aerial_datasets/oracle'
ORDER = ['AMtown01', 'AMtown02', 'AMtown03', 'AMvalley01', 'AMvalley02', 'AMvalley03', 'HKairport01', 'HKairport02',
         'HKairport03', 'HKairport_GNSS01', 'HKairport_GNSS02', 'HKairport_GNSS03', 'HKairport_GNSS_Evening',
         'HKisland01', 'HKisland02', 'HKisland03', 'HKisland_GNSS01', 'HKisland_GNSS02', 'HKisland_GNSS03',
         'HKisland_GNSS_Evening']
TZ = {'AM': 4, 'HK': 8}


def first_run(s):
    if s.startswith('AMtown'):
        return 'AMtown01'
    if s.startswith('AMvalley'):
        return 'AMvalley01'
    return 'HKairport01' if s.startswith('HKairport') else 'HKisland01'


def main():
    print('| Sequence | Date, local time | Images (2 Hz) | Cruise | Queries (step) | Path km | Duration s | Speed m/s | '
          'AGL median (5-95%) m | Tilt median / 95% deg | Fit to RTK median / 95% m (offset s) | Buildings per query '
          '(median; none) | Satellite - drone offset E, N m (confident of 40) | Offset to the first run E, N m (pairs) |')
    print('|' + '---|' * 14)
    for s in ORDER:
        d = json.load(open(f'{D}/{s}/prep_summary.json'))
        t = datetime.datetime.strptime(d['date_utc'], '%Y-%m-%d %H:%M') + datetime.timedelta(hours=TZ[s[:2]])
        bq = '-'
        if os.path.exists(f'{D}/{s}/buildings_per_query.csv'):
            n = np.loadtxt(f'{D}/{s}/buildings_per_query.csv', delimiter=',', skiprows=1)[:, 1]
            bq = f'{np.median(n):.0f}; {int((n == 0).sum())}'
        oq = '-'
        if os.path.exists(f'{O}/{s}_summary.json'):
            x = json.load(open(f'{O}/{s}_summary.json'))
            oq = f'{x["median_offset_en"][0]:+.1f}, {x["median_offset_en"][1]:+.1f} ({x["confident"]})'
        f = first_run(s)
        cq = 'reference' if s == f else '-'
        if os.path.exists(f'{O}/cross_{s}_{f}.json'):
            x = json.load(open(f'{O}/cross_{s}_{f}.json'))      # first run minus this run -> this minus first
            cq = f'{-x["median_offset_en"][0] + 0.0:+.1f}, {-x["median_offset_en"][1] + 0.0:+.1f} ({x["confident"]})'
        print(f'| {s} | {t:%Y-%m-%d %H:%M} | {d["images"]} | {d["cruise"]} | {d["queries"]} ({d["query_every"]}) | '
              f'{d["path_km"]:.2f} | {d["duration_s"]:.0f} | {d["speed_cruise_median"]:.1f} | '
              f'{d["agl_cruise_median"]:.0f} ({d["agl_cruise_p5_p95"][0]:.0f}-{d["agl_cruise_p5_p95"][1]:.0f}) | '
              f'{d["tilt_cruise_median"]:.1f} / {d["tilt_cruise_p95"]:.1f} | {d["fit_residual_median_m"]:.2f} / '
              f'{d["fit_residual_p95_m"]:.2f} ({d["time_offset_s"]:+.2f}) | {bq} | {oq} | {cq} |')


if __name__ == '__main__':
    main()
