"""Forest scans with the common extractor values (docs/cross_dataset.md, step A).

Today's ``objects`` (landmarks/objects.py) with the frozen Boreas values (``cross.data.FROZEN``) on every scan of
Wild-Places Venman (WildScenes clouds V-01, V-02) and DigiForests D2 (sessions 2023-03, 2023-10, 2024-07). The
levelling is the one of the forest pipeline, from the scan only: the ground plane ``L`` (digiforests.level_transform)
and the axis levelling ``L2`` (digiforests.axis_level), both read from that pipeline's caches
(data/work/demos/forest/d2/<stem>_trunks.npz, <stem>_level2.npz) and recomputed here for a check on the first scans.
Objects are extracted on the L-levelled cloud (as the forest pipeline) and then turned by L2; Lc = L2 L.

Output: data/work/demos/cross/forest/<stem>_common.npz (files, T truth scan -> world, Lc, n_obj, obj, obj_off,
extract_s, params). The truth T is copied from the forest cache for the map builder and the evaluation only.

    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python \
        scripts/cross/forest_extract.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts' / 'forest'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.cross.data import CROSS, FOREST, FROZEN  # noqa: E402

FD = work_root() / 'demos' / 'forest' / 'd2'
WS = REPO / 'data' / 'datasets' / 'wildscenes' / 'WildScenes3d'
DF = REPO / 'data' / 'datasets' / 'digiforests'


def cloud(forest: str, session: str, f: str) -> np.ndarray:
    if forest == 'venman':
        return np.fromfile(WS / session / 'Clouds' / f, np.float32).reshape(-1, 3).astype(np.float64)
    from digiforests import load_xyz
    month, exp = session.split('_', 1)
    (s,) = list((DF / exp.split('-')[1]).glob(f'raw/*/{month}/{exp}'))
    return load_xyz(s / 'ground_clouds' / f)


def one(job):
    forest, session, k, f, L, L2 = job
    from ellipse_recog.api import Frame
    from ellipse_recog.landmarks.objects import Objects
    p = cloud(forest, session, f)
    t0 = time.perf_counter()
    pl = p @ L[:3, :3].T
    n = len(pl)
    fr = Frame('x', pl.astype(np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros((1, 1, 3), np.uint8),
               np.eye(3), np.eye(4))
    lm = Objects(**FROZEN).extract(fr)
    dt = time.perf_counter() - t0
    x = np.asarray(lm.xyz, np.float64) @ L2[:3, :3].T
    return k, x, dt


def check_levelling(forest, session, z, l2, n=3):
    """The cached L and L2 against a recomputation from the first n scans (same code, scan only)."""
    from digiforests import axis_level, level_transform
    for k in range(n):
        p = cloud(forest, session, str(z['files'][k]))
        L, _ = level_transform(p)
        L2, _ = axis_level(p @ L[:3, :3].T)
        dL, dL2 = np.abs(L - z['L'][k]).max(), np.abs(L2 - l2['L2'][k]).max()
        print(f'  check {session} scan {k}: |L - cached| {dL:.1e}, |L2 - cached| {dL2:.1e}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--forests', nargs='*', default=list(FOREST))
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    out = CROSS / 'forest'
    out.mkdir(parents=True, exist_ok=True)
    for forest in a.forests:
        stem_fmt, ms, qs = FOREST[forest]
        for session in (ms, *qs):
            stem = stem_fmt.format(s=session)
            dst = out / f'{stem}_common.npz'
            if dst.exists():
                print('exists', dst, flush=True)
                continue
            z = np.load(FD / f'{stem}_trunks.npz')
            l2 = np.load(FD / f'{stem}_level2.npz')
            assert (l2['files'] == z['files']).all()
            check_levelling(forest, session, z, l2)
            jobs = [(forest, session, k, str(f), z['L'][k], l2['L2'][k]) for k, f in enumerate(z['files'])]
            objs, times = [None] * len(jobs), np.zeros(len(jobs))
            t0 = time.time()
            with mp.get_context('fork').Pool(a.workers) as pool:
                for i, (k, x, dt) in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
                    objs[k], times[k] = x, dt
                    if i % 200 == 0:
                        print(f'  {stem} {i}/{len(jobs)} ({time.time() - t0:.0f} s)', flush=True)
            nobj = np.array([len(o) for o in objs])
            Lc = np.einsum('kij,kjl->kil', l2['L2'], z['L'])
            np.savez_compressed(dst, files=z['files'], T=z['T'], Lc=Lc, n_obj=nobj, obj=np.concatenate(objs),
                                obj_off=np.r_[0, np.cumsum(nobj)], extract_s=times, params=json.dumps(FROZEN))
            print(f'{stem}: scans {len(jobs)}, objects per scan q10/50/90 {np.percentile(nobj, [10, 50, 90])}, '
                  f'extract s median {np.median(times):.3f}, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
