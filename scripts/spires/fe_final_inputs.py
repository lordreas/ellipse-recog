"""Front-end study on Oxford Spires: inputs of the final scoring of a scene-vertical candidate (mb_g3o23sv of
fe_run.py) on the validation split and on Bodleian Library. Landmark extraction only: no engine, no ground truth.

  query --split tune|val|bod [--views] [--out DIR] [--sample N --seed S] [--workers W]
        front-end C on the 1 s submap levelled by the scene vertical (the code of fe_gravity._scene2_job):
        estimate_up_multi(p, select='prefer_z') -> level_rotation -> run_detector('objects' | 'topview@r03').
        Writes DIR/{objects,topview}/<uid>.npz (xyz, score, size, R; existing files are kept) and the vertical with
        the processor times to UPS/<uid>.npz. Default DIR: run/_in/grav_scene2 (the stored tuning inputs).
  collect   run/_in/ups_scene2_all.npz: tuning verticals copied from run/_in/ups_scene2.npz, then val and bod
  proof     20 tuning queries (seed 0) recomputed into a temporary folder, compared bit by bit with the stored files
  grid --site S [--check]   3 m viewpoint grid of a TLS cloud, as tls_bench.cmd_vmap made the stored grids;
        --check: compare with the stored grid of S instead of writing
  dry --split val|bod       every query of the split has its landmark files and its vertical
  times     processor time per query of vertical, objects, corners (median) per split
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
import final_spires as FS  # noqa: E402

B = FS.B
RUN_IN = Path('/media/leonard/T9/ellipse-recog/spires_frontend/run/_in')
LM = RUN_IN / 'grav_scene2'
PREP = Path('/media/leonard/T9/ellipse-recog/spires_frontend/prep')
UPS = PREP / 'ups'
DETS = (('objects', 'objects'), ('topview', 'topview@r03'))      # (folder, detector)
_OUT = {}


def rows(split: str) -> list[dict]:
    return FS.queries(split).drop_duplicates('uid').to_dict('records')


def view_rows(split: str) -> list[dict]:
    """Earlier views of the accumulated query (final_spires.views_table) that are not queries of the split."""
    q = set(FS.queries(split)['uid'])
    V = FS.views_table(split).drop_duplicates('uid')
    return V[~V['uid'].isin(q)].to_dict('records')


def _job(r):
    """fe_gravity._scene2_job with other output folders."""
    from ellipse_recog.landmarks import scene_gravity as SG
    uid, out, ups = r['uid'], _OUT['lm'], _OUT['ups']
    if all((out / fo / f'{uid}.npz').exists() for fo, _ in DETS) and (ups / f'{uid}.npz').exists():
        return 'cached'
    p, _ = B.load_cloud(r, 'sub')
    t0 = time.perf_counter()
    u, q = SG.estimate_up_multi(p, select='prefer_z')
    t1 = time.perf_counter()
    R = B.level_rotation(u)
    t = {}
    for fo, det in DETS:
        o = B.run_detector(det, p, R, side='mobile')
        t[fo] = o['t']
        g = out / fo / f'{uid}.npz'
        if not g.exists():                       # never overwrite a stored file
            g.parent.mkdir(parents=True, exist_ok=True)
            tmp = g.with_name(f'{uid}.{os.getpid()}.tmp.npz')
            np.savez(tmp, xyz=o['xyz'], score=o['score'], size=o['size'], R=R)
            tmp.replace(g)
    ups.mkdir(parents=True, exist_ok=True)
    tmp = ups / f'{uid}.{os.getpid()}.tmp.npz'
    np.savez(tmp, up=u, sig=q['sigma_deg'], t_up=t1 - t0, t_obj=t['objects'], t_cor=t['topview'], n_points=len(p))
    tmp.replace(ups / f'{uid}.npz')
    return 'ok'


def run(R: list[dict], out: Path, ups: Path, workers: int):
    from multiprocessing import get_context
    _OUT.update(lm=out, ups=ups)
    t0 = time.time()
    with get_context('fork').Pool(workers) as pl:
        for i, s in enumerate(pl.imap_unordered(_job, R, chunksize=2)):
            if i % 100 == 0:
                print(f'{i}/{len(R)} {s} {time.time() - t0:.0f} s', flush=True)
    print(f'{len(R)} queries done ({time.time() - t0:.0f} s)', flush=True)


def cmd_query(a):
    R = view_rows(a.split) if a.views else rows(a.split)
    if a.sample:
        R = [R[i] for i in sorted(np.random.default_rng(a.seed).choice(len(R), a.sample, replace=False))]
    run(R, Path(a.out) if a.out else LM, Path(a.ups) if a.ups else UPS, a.workers)


def cmd_proof(a):
    import shutil
    tmp = PREP / '_proof'
    if tmp.exists():
        shutil.rmtree(tmp)
    R = rows('tune')
    R = [R[i] for i in sorted(np.random.default_rng(0).choice(len(R), 20, replace=False))]
    run(R, tmp / 'lm', tmp / 'ups', a.workers)
    ref = np.load(RUN_IN / 'ups_scene2.npz')
    bad = []
    for r in R:
        u = r['uid']
        if not np.array_equal(np.load(tmp / 'ups' / f'{u}.npz')['up'], ref[u]):
            bad.append((u, 'up'))
        for fo, _ in DETS:
            x, y = np.load(tmp / 'lm' / fo / f'{u}.npz'), np.load(LM / fo / f'{u}.npz')
            for k in ('xyz', 'score', 'size', 'R'):
                if x[k].dtype != y[k].dtype or not np.array_equal(x[k], y[k]):
                    bad.append((u, fo, k))
    print(f'proof: {len(R)} tuning queries, {len(bad)} differences', bad[:10], flush=True)
    print('uids:', ' '.join(r['uid'] for r in R))


def cmd_collect(a):
    ref = np.load(RUN_IN / 'ups_scene2.npz')
    d = {u: ref[u] for u in ref.files}
    miss = []
    for split in ('tune', 'val', 'bod'):
        for r in rows(split):
            u = r['uid']
            if u in d:
                continue
            f = UPS / f'{u}.npz'
            if f.exists():
                d[u] = np.load(f)['up']
            else:
                miss.append((split, u))
    if miss:
        raise SystemExit(f'{len(miss)} verticals missing, first {miss[:5]}')
    out = RUN_IN / 'ups_scene2_all.npz'
    if out.exists():
        raise SystemExit(f'exists: {out}')
    np.savez(out, **d)
    z = np.load(out)
    same = all(np.array_equal(z[u], ref[u]) and z[u].dtype == ref[u].dtype for u in ref.files)
    print(f'{out}: {len(z.files)} verticals; tuning entries bit-identical to ups_scene2.npz: {same}')


def grid_of(site: str) -> np.ndarray:
    """tls_bench.cmd_vmap: viewpoints(tls_cloud(site), step=spacing, height=VIEW_HEIGHT), spacing 3."""
    from ellipse_recog.spires_tls import viewpoints
    return viewpoints(B.tls_cloud(site), step=3.0, height=B.VIEW_HEIGHT)


def cmd_grid(a):
    import cand_cover as CC
    e = grid_of(a.site)
    if a.check:
        s = np.load(CC.grid_file(a.site, 'v3sub'))
        print(f'{a.site}: computed {e.shape}, stored {s.shape}, identical: {e.shape == s.shape and np.array_equal(e, s)}')
        return
    f = PREP / 'grid' / f'{a.site}_grid3.npy'
    if f.exists():
        raise SystemExit(f'exists: {f}')
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, e)
    print(f, e.shape)


def cmd_dry(a):
    ups = np.load(RUN_IN / 'ups_scene2_all.npz')
    have = set(ups.files)
    R = rows(a.split)
    if a.views:                                   # earlier views need landmarks only (the query's vertical levels)
        V = view_rows(a.split)
        mv = [(r['uid'], fo) for r in V for fo, _ in DETS if not (LM / fo / f"{r['uid']}.npz").exists()]
        print(f'{a.split} earlier views: {len(V)}, missing landmark files {len(mv)}')
        if mv:
            raise SystemExit(1)
    miss = [(r['uid'], fo) for r in R for fo, _ in DETS if not (LM / fo / f"{r['uid']}.npz").exists()]
    nu = [r['uid'] for r in R if r['uid'] not in have]
    print(f'{a.split}: {len(R)} queries, missing landmark files {len(miss)}, missing verticals {len(nu)}')
    if miss or nu:
        raise SystemExit(1)


def cmd_times(a):
    import pandas as pd
    for split in ('val', 'bod'):
        z = [np.load(UPS / f"{r['uid']}.npz") for r in rows(split) if (UPS / f"{r['uid']}.npz").exists()]
        d = pd.DataFrame([{k: float(x[k]) for k in ('t_up', 't_obj', 't_cor', 'n_points')} for x in z])
        n_o = [len(np.load(LM / 'objects' / f"{r['uid']}.npz")['xyz']) for r in rows(split)]
        n_c = [len(np.load(LM / 'topview' / f"{r['uid']}.npz")['xyz']) for r in rows(split)]
        print(f'{split}: {len(d)} queries; median ms vertical {1e3 * d.t_up.median():.0f}, objects '
              f'{1e3 * d.t_obj.median():.0f}, corners {1e3 * d.t_cor.median():.0f}; points median '
              f'{d.n_points.median():.0f}; landmarks per query median objects {np.median(n_o):.0f}, corners '
              f'{np.median(n_c):.0f}; queries with < 10 landmarks {int(sum(o + c < 10 for o, c in zip(n_o, n_c)))}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['query', 'proof', 'collect', 'grid', 'dry', 'times'])
    ap.add_argument('--split', default='tune', choices=['tune', 'val', 'bod'])
    ap.add_argument('--out', default='')
    ap.add_argument('--ups', default='')
    ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--site', default='')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--views', action='store_true', help='query: the earlier views (not queries) of the split')
    a = ap.parse_args()
    {'query': cmd_query, 'proof': cmd_proof, 'collect': cmd_collect, 'grid': cmd_grid, 'dry': cmd_dry,
     'times': cmd_times}[a.cmd](a)


if __name__ == '__main__':
    main()
