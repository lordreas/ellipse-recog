"""Item 1 of docs/odo_fix.md: scan periods and reference-time steps of the Road Trip drives (sensor data only)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import odo as O  # noqa: E402

N = O.N


def missing(q):
    """Pose rows of a drive that are not in the frame list: scan file absent (download listing) or no paired image."""
    D = N.FullDrive(q)
    S = D.S
    have = N.scan_files(q, S.path / 'lidar')
    ls = S.lidar.stamps
    nofile = [int(t) for t in ls if int(t) not in have]
    nopair = [int(t) for k, t in enumerate(ls) if int(t) in have and (k >= len(S.pairing) or S.pairing[k] < 0)]
    return len(ls), len(D.stamps), len(nofile), len(nopair), len(have)


def periods():
    for route, R in N.routes().items():
        for q in R['q'][:2] + [R['map']]:
            try:
                D = N.FullDrive(q)
            except Exception as e:                      # noqa: BLE001
                print(route, q, 'skip', e)
                continue
            S = D.S
            t = O.ref_times(D)
            dl = np.diff(D.stamps) * 1e-3
            dr = np.diff(t) * 1e3
            print(f'{route:8s} {q} scans {len(D.stamps)} pose rows {len(S.lidar.stamps)} | lidar period median '
                  f'{np.median(dl):.1f} ms | camera period median {np.median(np.diff(S.camera.stamps)) * 1e-3:.1f} ms | '
                  f'reference step 0 ms: {int((dr < 50).sum())}, ~100: {int(((dr >= 50) & (dr < 150)).sum())}, '
                  f'~200: {int(((dr >= 150) & (dr < 250)).sum())}, more: {int((dr >= 250).sum())} | '
                  f'lidar gaps > 150 ms: {int((dl > 150).sum())}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'missing':
        for q in sys.argv[2:]:
            print(q, 'pose rows, frames, scan file absent, no paired image, scan files', missing(q), flush=True)
    else:
        periods()
