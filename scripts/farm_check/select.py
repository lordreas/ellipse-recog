"""Scans of the farm-loop stretch (docs/farm_check.md): path position 4,750-5,950 m of drive 09-01 and the scans of
drive 10-12 on the same road (nearest 09-01 pose within 20 m inside the stretch). Writes the --first CSV files of
scripts/boreas/download.py and a table of the selected scans (stamp, path position, nearest 09-01 path position).

  select.py <pose dir with poses_09-01.csv and poses_10-12.csv> <out dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

S0, S1 = 4750.0, 5950.0
DRIVES = {'09-01': 'boreas-2025-08-13-09-01', '10-12': 'boreas-2025-08-13-10-12'}
KEY_STAMP = 1755090882861847


def path(d):
    xy = d[['easting', 'northing']].to_numpy()
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(src / 'poses_09-01.csv')
    a['s'] = path(a)
    tree = cKDTree(a[['easting', 'northing']].to_numpy())
    for k, seq in DRIVES.items():
        d = pd.read_csv(src / f'poses_{k}.csv')
        d['s'] = path(d)
        dist, j = tree.query(d[['easting', 'northing']].to_numpy())
        d['s_ref'] = a['s'].to_numpy()[j]
        d['d_ref'] = dist
        if k == '09-01':
            sel = d[(d['s'] >= S0) & (d['s'] <= S1)]
        else:
            m = (d['d_ref'] < 20.0) & (d['s_ref'] >= S0) & (d['s_ref'] <= S1)
            idx = np.where(m)[0]
            sel = d.iloc[idx[0]:idx[-1] + 1]          # one contiguous pass
        sel = sel.assign(sequence=seq, lidar_stamp=sel['GPSTime'].astype(np.int64), camera_stamp=0)
        sel[['sequence', 'lidar_stamp', 'camera_stamp']].to_csv(out / f'first_{k}.csv', index=False)
        sel[['GPSTime', 'easting', 'northing', 's', 's_ref', 'd_ref']].to_csv(out / f'stretch_{k}.csv', index=False)
        print(k, len(sel), f's {sel["s"].min():.0f}-{sel["s"].max():.0f}', f'ref {sel["s_ref"].min():.0f}-'
              f'{sel["s_ref"].max():.0f}', 'key in' if KEY_STAMP in set(sel['lidar_stamp']) else '')


if __name__ == '__main__':
    main()
