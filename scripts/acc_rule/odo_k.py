"""Sensitivity of the accumulated query to the first guess of repair A (docs/proof/acc_rule.md section 6).

Repair A starts each scan-to-scan GICP step from the last step scaled by the ratio of the reference-time steps
(lc.StepGuess). Here that guess is scaled once more by a factor k (0.5, 0.75, 1.5, 2; k = 1 is repair A itself, bit
for bit). The rest of the odometry is that of rt_night.py odo (lc.odo_chain, de-skewed scans, 4 threads).

  odo_k.py --k K --drive Q       -> OUT/odo/k<K>/rel_<Q>.npy (+ .json with the time)

Development route only: Road Trip short road (map 2024-12-04-14-28, nine query drives). No ground truth is read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
import rt_night as N  # noqa: E402
import lc as L  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/acc_rule')
SHORT = ['2024-12-04-14-34', '2024-12-04-14-38', '2024-12-04-14-44', '2024-12-04-14-50', '2024-12-04-14-59',
         '2024-12-04-15-04', '2024-12-04-15-10', '2024-12-04-15-19', '2024-12-04-15-24']


class GuessK(L.StepGuess):
    """Repair A with its guess scaled by K (K = 1: lc.StepGuess unchanged)."""
    K = 1.0

    def guess(self, j):
        if self.last is None:
            return np.eye(4)
        return L.scale_motion(self.last[0], self.K * (self.t[j] - self.t[j - 1]) / self.last[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=float, required=True)
    ap.add_argument('--drive', required=True)
    a = ap.parse_args()
    f = OUT / 'odo' / f'k{a.k:g}' / f'rel_{a.drive}.npy'
    if f.exists():
        print(f, 'exists')
        return
    GuessK.K = a.k
    L.StepGuess = GuessK                       # lc.odo_chain builds its guess from this name
    D = N.FullDrive(a.drive)
    n = D.n()
    t = L.boreas_ref_times(D.S, D.stamps[:n])
    rel = np.tile(np.eye(4), (n, 1, 1))
    t0 = time.perf_counter()
    L.odo_chain(lambda j: D.scan(None, j), range(1, n), rel, t, 4, True)
    dt = time.perf_counter() - t0
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + '.tmp.npy')
    np.save(tmp, rel)
    tmp.replace(f)
    f.with_suffix('.json').write_text(json.dumps(dict(k=a.k, drive=a.drive, scans=int(n), s=dt)))
    print(f'k {a.k:g} {a.drive}: {n} scans, {dt / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
