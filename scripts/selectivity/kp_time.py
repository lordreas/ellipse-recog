"""Time per scan of the key point detectors on the GPU (exclusive lock): 40 scans of a development set, after warm-up.

  kp_time.py --set kitti13|nclt|spires_keble
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import kp_bench as KB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--set', required=True)
a = ap.parse_args()
ks = KB.KSETS[a.set]
D = KB.source(ks['src'])
det = KB.Dets(ks['nclt'])
n = D.n(ks['qseq'])
idx = np.linspace(20, n - 20, 45).astype(int)
times = []
for k, i in enumerate(idx):
    o = det(D.scan(ks['qseq'], int(i)), timed=True)
    if k >= 5:
        times.append(o['times'])
res = {key: float(np.median([t[key] for t in times]) * 1e3) for key in times[0]}
(C.OUT / 'keypoints' / f'time_{a.set}.json').write_text(json.dumps(res, indent=1))
print(a.set, json.dumps(res))
