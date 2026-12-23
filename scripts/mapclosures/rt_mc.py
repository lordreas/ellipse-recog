"""MapClosures on the Boreas Road Trip queries (docs/baseline_mapclosures.md, Road Trip section).

Same queries, scans and map keyframes as our Road Trip run and the other Road Trip baselines: the run machinery of
scripts/boreas/rt_baselines/rtb.py is imported unchanged (query lists, map keyframes of the map drive every 2 m with
truth poses, the 5 m queries of every drive, scans de-skewed with points within 1 m removed), with MapClosures as the
one method of its second pass. Our Road Trip run localises single scans, so the MapClosures row uses single scans on
both sides: the "local map" of a keyframe or query is the scan itself in the 0.5 m voxel map of the authors (at most
100 m range), described as in the authors' code (ground alignment, density image, ORB, HBST, 2-point RANSAC).
The pose of an answer is T_world_ref inv(T_query<-ref) from the 2-D alignment; score = RANSAC inliers.

  rt_mc.py map ROUTE             map database features of one route (map builder: truth poses of the keyframes)
  rt_mc.py query ROUTE KEY DRIVE one query drive (no truth)
  rt_mc.py list                  the (route, key, drive) pieces
  rt_mc.py eval                  labels and tables with the evaluator of rtb_eval.py (the only part that reads truth)

Cache: MC_RT_CACHE (default /media/leonard/T9/ellipse-recog/mapclosures/rt). Small outputs:
data/work/demos/mapclosures/rt/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

CACHE = Path(os.environ.get('MC_RT_CACHE', '/media/leonard/T9/ellipse-recog/mapclosures/rt'))
os.environ['RTB_CACHE'] = str(CACHE)
os.environ['RTB_METHODS'] = 'mapclosures'
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'scripts' / 'boreas' / 'rt_baselines'))
sys.path.insert(0, str(REPO / 'src'))
import numpy as np  # noqa: E402

import run_mc as MC  # noqa: E402
import rtb  # noqa: E402

OUT = REPO / 'data' / 'work' / 'demos' / 'mapclosures' / 'rt'


def log(text):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f'{time.strftime("%F %T")} {text}'
    with open(OUT / 'rt_mc.log', 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


rtb.log = log      # own log; the query lists stay those of rtb.OUT (read only)


def describe_scan(p: np.ndarray):
    m = MC.mcb()
    cloud = m.voxel_cloud([MC.clip(p)], MC.RES)
    return m.describe(cloud, MC.RES, MC.DENS_THR), len(cloud)


class Adapter:
    """build / load / query in the form rtb.py expects of a baseline adapter."""

    def build(self, views, wd: Path):
        w = MC.Writer()
        for i, p in enumerate(views):
            t0 = time.perf_counter()
            try:
                r, n = describe_scan(p)
            except Exception:                    # recorded as an empty entry
                r, n = None, 0
            w.add(i, r, npts=int(n), secs=time.perf_counter() - t0)
        w.save(wd / 'mapclosures.npz')

    def load(self, wd: Path, poses: np.ndarray):
        self.P = np.asarray(poses)
        self.F = MC.Feats(wd / 'mapclosures.npz')
        self.db = MC.mcb().Database(MC.HAMMING, MC.RES)
        t0 = time.perf_counter()
        for k in range(len(self.F)):
            r = self.F.at(k)
            if r is not None and len(r[1]):
                self.db.add(k, r[0], r[1], r[2])
        self.t_add = time.perf_counter() - t0

    def query(self, p: np.ndarray) -> dict:
        r, _ = describe_scan(p)
        if r is None or len(r['kp']) == 0:
            return dict(T=None, score=None, cand=[])
        o = self.db.query(r['T_ground'], r['kp'], r['desc'], -1)
        if len(o['ids']) == 0:
            return dict(T=None, score=None, cand=[])
        k = int(o['ids'][0])
        T = self.P[k] @ np.linalg.inv(o['poses'][0])
        return dict(T=T, score=float(o['inliers'][0]), cand=[int(x) for x in o['ids']])


rtb.make = lambda method: Adapter()


def cmd_eval():
    """rtb_eval.py with MapClosures as its one method: A = highest wrong score on the Glen Shields development drives,
    B = oracle per route, C = the frozen MulRan across-session value of mapclosures_same (as the other baselines use
    their MulRan value), K = the published rule (more than 5 inliers)."""
    os.environ['RTB_EVAL'] = ''
    import rtb_eval as E
    E.EVAL = ('mapclosures',)
    E.ROWS = [('ours', '-')] + [('mapclosures', r) for r in 'ABCK']
    E.NAME['mapclosures'] = 'MapClosures'
    fz = json.loads((REPO / 'configs' / 'lidar_benchmarks' / 'mapclosures_same_frozen.json').read_text())
    rtb.FROZEN_C['mapclosures'] = fz['thresholds_B'].get('mxs') or float(MC.INLIERS_A)
    rtb.FROZEN_KITTI['mapclosures'] = float(MC.INLIERS_A)
    rtb.PAIR = ('mapclosures',)
    rtb.run_file = lambda key, q, ms=None: (CACHE / 'runs_mapclosures' / f'{key}__{q}.jsonl'
                                            if tuple(ms or ()) == ('mapclosures',) else CACHE / 'none' / 'none.jsonl')
    md = rtb.map_dir
    rtb.map_dir = lambda method, route: md('mapclosures', route)
    rtb.OUT = OUT
    E.main()


def main():
    cmd = sys.argv[1]
    if cmd == 'eval':
        return cmd_eval()
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    rtb.main()


if __name__ == '__main__':
    main()
