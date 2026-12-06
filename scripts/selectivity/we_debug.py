"""Counts of the wall-edge steps on a few development scans (tuning aid of task 3).

  we_debug.py <set> ["dict(param=value, ...)"]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
import kp_bench as KB  # noqa: E402
from ellipse_recog.landmarks.wall_edges import WallEdges  # noqa: E402

name = sys.argv[1]
params = dict(eval(sys.argv[2])) if len(sys.argv) > 2 else {}
ks = KB.KSETS[name]
D = KB.source(ks['src'])
we = WallEdges(**params)
n = D.n(ks['qseq'])
for i in np.linspace(50, n - 50, 6).astype(int):
    p = D.scan(ks['qseq'], int(i))
    r = we.run(p, timed=True)
    r = we.run(p, timed=True)
    print(i, 'edges', len(r['xyz']), 'segments', len(r['segments']), 'seg len median',
          np.median(r['segments'][:, 4]) if len(r['segments']) else 0, 'gpu ms', round(r.get('gpu_s', 0) * 1e3, 1),
          'dbg', r.get('dbg'), flush=True)
