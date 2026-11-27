"""Second geometric check of the best N hypotheses of a stored list (agent geo2; tune part only).

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/g2_check.py \
        --list pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa --strip 0 --N 300 --name tk2460-t12-s0 [--workers 5]

Per query: the count corners of the drone image (strip: the 7 images joined by the image motion), scaled by the
rangefinder height, with directions and strength; per hypothesis ``check2.check2`` on the map corners near it
(``cache/g2/countset_*.npz``, from ``g2_mapcache.py``). No image, no tile, no truth enters the check: the truth is
not read here at all. Output: ``results/g2-stats-<name>.npz`` (per statistic an array (queries, N), and the frames).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g2_mapcache import path_for  # noqa: E402

from ellipse_recog.aerial import check2 as C2  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402

RES = f'{OUT}/results'
CVAR = {'type': 'det', 'det': 'harris05_d12k_ow4', 'zoom': 19}       # variants.toml d_harris05_d12k_ow4_z19
HEIGHT = 80.0
_G = {}


def query_corners(frame: int, strip: int, agl: float, motion=None, allf=None):
    """Count corners of one query (no truth): points (metres at the rangefinder scale), directions, strength."""
    if strip:
        j = allf.index(frame)
        fs = allf[max(0, j - strip):j + strip + 1]
        p, s, _, _, d = Q.strip_points(fs, int(frame), CVAR, motion, with_dir=True)
    else:
        p, s, _ = Q.frame_points(int(frame), CVAR)
        d = Q.frame_dirs(int(frame), CVAR)
    f = agl / HEIGHT
    return np.asarray(p, np.float64).reshape(-1, 2) * f, np.asarray(d, np.float64), np.asarray(s, np.float64)


def load_queries(frames, strip: int):
    from ellipse_recog.aerial.data import Frames
    agl = Frames().agl                                  # rangefinder height above ground (a measurement)
    allf = list(Q.cached_frames())
    motion = Q.motion_table() if strip else None
    return [query_corners(int(fr), strip, float(agl[int(fr)]), motion, allf) for fr in frames]


def work(args):
    qi, N = args
    z, Qs, cmap, prm = _G['z'], _G['Qs'], _G['cmap'], _G['prm']
    q, qd, qs = Qs[qi]
    rows, ms = [], []
    for k in range(N):
        if z['count'][qi, k] < 0 or not np.isfinite(z['head'][qi, k]):
            rows.append(None)
            continue
        t0 = time.perf_counter()
        r = C2.check2(q, qd, qs, cmap, float(z['head'][qi, k]), z['t'][qi, k, :2], 1.0, prm)
        ms.append(1e3 * (time.perf_counter() - t0))
        rows.append(r)
    return qi, rows, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True, help='results/<list>.npz (hypotheses in list order)')
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--name', required=True)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--limit', type=int, default=0, help='first queries only (timing)')
    ap.add_argument('--half', type=float, default=24800.0, help='half size of the map box (m): 24800 = 2,460 km2, '
                    '12500 = 625 km2 (the corners of the 24800 cache inside the smaller box)')
    ap.add_argument('--area', default='amtown', help='map definition (aerial/mapdef.py); AMtown: the 2,460 km2 count set')
    ap.add_argument('--prm', default='', help='key=value,... overrides of check2.DEFAULTS')
    a = ap.parse_args()
    prm = {}
    for kv in filter(None, a.prm.split(',')):
        k, v = kv.split('=')
        prm[k] = tuple(float(x) for x in v.split(':')) if ':' in v else float(v)
    t0 = time.time()
    z = dict(np.load(f'{RES}/{a.list}.npz'))
    nq = len(z['frame']) if not a.limit else a.limit
    if a.area == 'amtown':
        cmap = C2.CornerMap.load(path_for('harris05_d12k_ow4', 24800.0), keep_half=None if a.half >= 24800 else a.half)
    else:                                              # another map: its whole count set (half: square box, 0: fixed box)
        cmap = C2.CornerMap.load(path_for('harris05_d12k_ow4', a.half or None, a.area))
    print(f'map corners {len(cmap.x)} ({cmap.nbytes / 1e6:.0f} MB), loaded in {time.time() - t0:.0f} s', flush=True)
    t1 = time.time()
    Qs = load_queries(z['frame'][:nq], a.strip)
    print(f'{nq} queries, count corners median {int(np.median([len(x[0]) for x in Qs]))}, '
          f'{time.time() - t1:.0f} s', flush=True)
    _G.update(z=z, Qs=Qs, cmap=cmap, prm=prm)
    out, times = {}, []
    t2 = time.time()
    jobs = [(qi, a.N) for qi in range(nq)]
    if a.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context('fork')
        with ctx.Pool(a.workers) as pool:
            res = pool.imap_unordered(work, jobs, chunksize=1)
            for n_done, (qi, rows, ms) in enumerate(res):
                out[qi] = rows
                times += ms
                if n_done % 20 == 0:
                    print(f'query {n_done + 1}/{nq}, {time.time() - t2:.0f} s', flush=True)
    else:
        for job in jobs:
            qi, rows, ms = work(job)
            out[qi] = rows
            times += ms
    keys = sorted({k for rows in out.values() for r in rows if r for k in r})
    S = {k: np.full((nq, a.N), np.nan) for k in keys}
    for qi, rows in out.items():
        for k_, r in enumerate(rows):
            if r:
                for k in keys:
                    S[k][qi, k_] = r.get(k, np.nan)
    n_q = np.array([len(x[0]) for x in Qs])
    path = f'{RES}/g2-stats-{a.name}.npz'
    np.savez(path + '.tmp.npz', frame=z['frame'][:nq], n_query=n_q, list=a.list, N=a.N, strip=a.strip,
             ms=np.array(times), prm=repr(dict(C2.DEFAULTS, **prm)), **S)
    os.replace(path + '.tmp.npz', path)
    t = np.array(times)
    print(f'wrote {path}: {len(t)} hypotheses, {np.median(t):.1f} ms per hypothesis (median, one worker), '
          f'mean {t.mean():.1f}; wall {time.time() - t2:.0f} s with {a.workers} workers', flush=True)


if __name__ == '__main__':
    main()
