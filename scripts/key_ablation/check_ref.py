"""Row 3 check: the key engine with the reference key (tri5, r 0.8, read cap 256) on the stored engine cache of a map
must give the stored answers of the final design (pose, excess counts, pick, lead) on the development queries.
  check_ref.py --qset k13 --step own [--limit N]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qset', default='k13')
    ap.add_argument('--step', default='own')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    import torch
    stored = C.stored_rows(a.qset, a.step)
    frames, lms = C.queries(a.qset)
    meth, info = C.method_from_cache(a.qset, a.step, radius=0.8, cap=256)
    print(json.dumps(info), flush=True)
    idx = range(len(frames)) if not a.limit else np.linspace(0, len(frames) - 1, a.limit).astype(int)
    diff = dict(n=0, est=0, score=0, pick=0, lead=0, answer=0)
    worst = 0.0
    t0 = time.perf_counter()
    bad = []
    for k in idx:
        f, lm = int(frames[k]), lms[k]
        x = np.asarray(lm.xyz, np.float64)
        o = meth.localize(x, getattr(lm, 'tag', None))
        r = stored[f]
        diff['n'] += 1
        e0 = r['est']
        e1 = None if 'est' not in o else o['est'].ravel().tolist()
        if (e0 is None) != (e1 is None):
            diff['answer'] += 1
            bad.append(f)
            continue
        if e0 is None:
            continue
        d = float(np.abs(np.asarray(e0) - np.asarray(e1)).max())
        worst = max(worst, d)
        ok = True
        if d > 1e-6:
            diff['est'] += 1
            ok = False
        if not np.allclose(r['lm_score'], o['lm_score'], atol=1e-9):
            diff['score'] += 1
            ok = False
        if r['lm_pick'] != o['lm_pick']:
            diff['pick'] += 1
            ok = False
        if abs(r['lm_margin'] - o['lm_margin']) > 1e-9:
            diff['lead'] += 1
            ok = False
        if not ok:
            bad.append(f)
    print(json.dumps(dict(diff, worst_pose_diff=worst, s=time.perf_counter() - t0, bad=bad[:30])), flush=True)
    print(f'peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')


if __name__ == '__main__':
    main()
