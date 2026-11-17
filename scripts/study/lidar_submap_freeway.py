"""Freeway query subsample and the scans its query submaps need (docs/scale_submap.md, section 4).

Only the map keyframes and the query frames of the freeway split were downloaded. A query submap needs the scans
within its length before the query scan. This script fixes the subsample (every ``--every`` query of a set in
route order) and lists the scans within ``--span`` metres before each subsampled query (pose file distance; the
pose file only chooses which files to fetch, never a method input), writes

- ``data/work/demos/scale/submap/freeway/uids_<set>_e<every>.txt`` (the subsample, for ``lidar_submap_run.py --uids``),
- ``data/work/demos/scale/submap/freeway/scans_<set>_e<every>_s<span>.csv`` (sequence, lidar_stamp, camera_stamp
  of the scans not on disk; input of ``scripts/boreas/download.py --first <csv> --only --no-images``),

and prints the number of files and the estimated size (3.7 MB per scan of the 2025 sequences).

  env -u PYTHONPATH uv run python scripts/study/lidar_submap_freeway.py --set FC --every 10 --span 40
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence, frame_uid  # noqa: E402
from ellipse_recog.methods.ours_submap import submap_root  # noqa: E402
from ellipse_recog.submap.build import select_scans  # noqa: E402
from ellipse_recog.submap.motion import travelled  # noqa: E402

MB_PER_SCAN = 3.7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--every', type=int, required=True)
    ap.add_argument('--span', type=float, required=True)
    ap.add_argument('--spacing', type=float, default=None,
                    help='only the scans an oracle submap of this spacing takes (default: every scan)')
    a = ap.parse_args()
    out = submap_root() / 'freeway'
    out.mkdir(parents=True, exist_ok=True)
    q = splits_mod.load_queries('freeway')
    g = q[q['set'] == a.set].sort_values(['sequence', 'lidar_stamp']).iloc[::a.every]
    (out / f'uids_{a.set}_e{a.every}.txt').write_text(
        '\n'.join(frame_uid(s, t) for s, t in zip(g['sequence'], g['lidar_stamp'])) + '\n')
    rows, n_all = [], 0
    for name, h in g.groupby('sequence'):
        seq = Sequence(name, require_complete=False)
        s = travelled(seq.lidar.T)
        need = set()
        for t in h['lidar_stamp']:
            iq = seq.lidar_index(int(t))
            if a.spacing is not None:
                need.update(int(i) for i in select_scans(s, iq, a.span, a.spacing))
                continue
            i = iq
            while i >= 0 and s[iq] - s[i] <= a.span:
                need.add(i)
                i -= 1
        n_all += len(need)
        for i in sorted(need):
            st = int(seq.lidar.stamps[i])
            if not seq.scan_path(st).exists():
                rows.append(dict(sequence=name, lidar_stamp=st, camera_stamp=0))
    sp = '' if a.spacing is None else f'_d{a.spacing:g}'
    p = out / f'scans_{a.set}_e{a.every}_s{a.span:g}{sp}.csv'
    pd.DataFrame(rows, columns=['sequence', 'lidar_stamp', 'camera_stamp']).to_csv(p, index=False)
    print(f'{a.set}: {len(g)} queries, {n_all} scans within {a.span:g} m, {len(rows)} not on disk '
          f'(about {len(rows) * MB_PER_SCAN / 1000:.1f} GB) -> {p}')


if __name__ == '__main__':
    main()
