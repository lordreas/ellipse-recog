"""Full chain of the final design per single-scan query, before against after (docs/runtime_frontend.md).

  chain_time.py --set kitti|nclt|mulran --tag T [--reps 3] [--n 200] [--map kitti_j100]

Method ``ours_uf`` (``lc.unified``) on its stored development map: KITTI 13 own map (the map of the cleanup
regression), NCLT 2012-01-15 (map of the regression; queries 2012-05-26), MulRan Riverside01 (queries Riverside03).
--map kitti_j100: the KITTI 13 queries against the 100 km joint map of docs/key_ablation.md (set k13j100 of
scripts/runtime_engine/engine_prof.py); output file chain_<set>_<map>_<tag>.json.
The map folders are mirrored by symlinks under <T9>/runtime_frontend/mirror/, so caches built at the load land there.
Queries: the 200 scans of the profile set (in memory). Per query 1 warm-up call and ``reps`` timed calls of
``OursLC.query`` (the call that the runners time: landmark extraction through the cache, engine, count check); every
call has its own frame uid, so the landmark cache is empty at every call (WORK_ROOT is a fresh folder). Per query the
median of the calls; output median and 90 % value over the queries of: whole call (wall), front-end (wall of the
extraction incl. the cache write, ``frontend_wall_s``), engine and decision (whole call minus front-end). The answers
(pose, scores, pick, lead) are stored for the before / after comparison. The package is the one on RTF_SRC (default:
this branch).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

DEMOS = Path('/home/leonard/git/ellipse-recog/data/work/demos')
# map mirror (symlinks only) and fresh work folder on a local disk: exFAT on the T9 holds no symlinks
LOCAL = Path(os.environ.get('RTF_LOCAL', '/tmp/claude-1000/s/500933519742/scratchpad/rtf_local'))
MAPS = {
    'kitti': (DEMOS / 'scale_lookup' / 'parts', 'ours_u_kitti', 'ours_u_kitti_own_k13'),
    'nclt': (DEMOS / 'mapsize' / 'parts', 'ours_u_nclt', 'ours_u_nclt_own_nclt0204'),
    'mulran': (DEMOS / 'lidar_benchmarks' / 'mulran_xs' / 'maps', 'ours_u', 'ours_u_Riverside01'),
    'kitti_j100': (DEMOS / 'scale_lookup' / 'maps', 'ours_u', 'ours_u_k13_all_100'),
}


def mirror(name: str) -> Path:
    parts, grp, mname = MAPS[name]
    out = LOCAL / 'mirror' / name
    wd = out / grp / mname / 'map'
    wd.mkdir(parents=True, exist_ok=True)
    for f in (parts / grp / mname / 'map').iterdir():
        if not (wd / f.name).exists():
            (wd / f.name).symlink_to(f)
    eng = out / 'demos' / 'boreas' / 'engine'
    eng.mkdir(parents=True, exist_ok=True)
    for f in (parts / 'demos' / 'boreas' / 'engine').glob(f'{mname}-*'):
        if not (eng / f.name).exists():
            (eng / f.name).symlink_to(f)
    return wd


def num(v):
    if v is None:
        return None
    a = np.asarray(v)
    return a.astype(float).tolist() if a.dtype.kind in 'fiub' else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=list(C.SETS))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--n', type=int, default=C.N)
    ap.add_argument('--map', default='', choices=['', 'kitti_j100'], help='map other than the set\'s own')
    a = ap.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='work-', dir=LOCAL))
    os.environ['WORK_ROOT'] = str(work)
    import cv2
    import lc as L
    import ellipse_recog
    data = C.SETS[a.set][0]
    wd = mirror(a.map or a.set)
    m = L.unified('ours_uf', data)
    t_load = m.load(wd)
    S = C.scans(a.set)[:a.n]
    import cupy as cp
    sync = cp.cuda.Device().synchronize
    for uid, p in S[:5]:
        m.query(p, f'{uid}_w')
    rows = []
    t0 = time.perf_counter()
    for k, (uid, p) in enumerate(S):
        m.query(p, f'{uid}_w0')
        per = []
        res = None
        for rep in range(a.reps):
            sync()
            t1 = time.perf_counter()
            r = m.query(p, f'{uid}_r{rep}')
            wall = time.perf_counter() - t1
            fe = r['timing'].get('frontend_wall_s', 0.0)
            per.append((wall, fe, wall - fe))
            res = r
        w, f, e = (float(np.median([x[j] for x in per])) for j in range(3))
        rows.append(dict(uid=uid, wall=w, frontend=f, engine=e, n_lm=res.get('n_lm'),
                         **{k2: num(res.get(k2)) for k2 in ('T', 'score', 'lm_score', 'lm_pick', 'lm_margin', 'top_t')}))
    dt = time.perf_counter() - t0
    shutil.rmtree(work, ignore_errors=True)
    st = {x: dict(median=round(1e3 * float(np.median([r[x] for r in rows])), 3),
                  p90=round(1e3 * float(np.percentile([r[x] for r in rows], 90)), 3)) for x in ('wall', 'frontend', 'engine')}
    meta = dict(set=a.set, tag=a.tag, package=str(Path(ellipse_recog.__file__).resolve()), queries=len(rows),
                reps=a.reps, map=str(wd), map_load_s=t_load, run_s=dt, load=os.getloadavg(),
                cv_threads=cv2.getNumThreads(), time=time.strftime('%Y-%m-%d %H:%M:%S'))
    (C.T9 / f'chain_{a.set}{"_" + a.map if a.map else ""}_{a.tag}.json').write_text(json.dumps(dict(meta=meta, stages=st, rows=rows), indent=1))
    print(json.dumps(dict(meta=meta, stages=st)), flush=True)


if __name__ == '__main__':
    main()
