"""BEVPlace++ and Scan Context on the Boreas Road Trip queries with the protocol of our run (docs/boreas_rt_baselines.md).

  rtb.py plan                 query lists (sequence, stamp) per map and drive, from the stored rows of our run
  rtb.py map ROUTE            baseline maps of a route: the 2 m keyframes of the map drive (map builder: truth poses)
  rtb.py query ROUTE DRIVE    both baselines on the 5 m queries of one drive (no ground truth here)
  rtb_eval.py                 labels, thresholds (A dev, B oracle, C frozen), tables (evaluator: reads the truth)

Adapters: scripts/spires_baselines/run.py (the wrappers of the KITTI, MulRan and Sejong runs, unchanged):
  bevplace  official network, released KITTI weights, crop 40 m, 0.4 m cells, first candidate, FAST key points and
            2-point RANSAC on the local features: x, y, yaw; height, roll and pitch from the map keyframe
  sc        Scan Context 20 x 60, 80 m, 10 ring-key candidates; pose = the pose of the best map keyframe turned by
            the column shift (no metric step)
Scans: as our run (scripts/farm_check/rt.py Drive: de-skewed to the paired image time, points within 1 m removed),
drives through the folder of links of the overnight chain (data/work/demos/boreas_rt_full/roots).

Cache (descriptor maps and query rows): RTB_CACHE (default /media/leonard/T9/ellipse-recog/rt_baselines).
Small outputs: data/work/demos/boreas_rt_baselines/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
MAIN = Path('/home/leonard/git/ellipse-recog')
sys.path.insert(0, str(MAIN / 'scripts' / 'farm_check'))
sys.path.insert(0, str(MAIN / 'scripts' / 'spires_baselines'))
import rt as RT  # noqa: E402

LINKS = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_full' / 'roots'
RT.root_of = lambda s: LINKS                                     # every drive through the folder of links
OLD = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt' / 'runs'   # our single-scan rows (first and second chain)
FULL = Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full')
CACHE = Path(os.environ.get('RTB_CACHE', '/media/leonard/T9/ellipse-recog/rt_baselines'))
OUT = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_baselines'
LIMIT = int(os.environ.get('RTB_LIMIT', '0'))                    # smoke test: queries per drive
PAIR = ('bevplace', 'sc')                                        # first pass: one row file for both
ALL = ('bevplace', 'sc', 'egonn', 'btc')
METHODS = tuple(os.environ.get('RTB_METHODS', 'bevplace sc').split())   # second pass: egonn | btc, one per job
EGONN_GROUND = -1.9      # EgoNN ground cut (sensor frame): Boreas ground at -2.13 m (median of the lowest-height mode
                         # of 40 map scans at 4-12 m range) + 0.23 m, the rule of EgoNN's KITTI loader (-1.5 at 1.73 m)
os.environ.setdefault('EGONN_GROUND', str(EGONN_GROUND))
N_KEEP = 10                                                      # ranked candidates stored per query

# route -> map drive, our map key (rows), the keyframe count of our map
ROUTES = {
    'short': dict(name='Short road', map='2024-12-04-14-28', ours=['rt_short_map'], kf=800),
    'glen': dict(name='Glen Shields', map='2020-11-26-13-58', ours=['rt_glen_map'], kf=3196),
    'l0806': dict(name='Loop of 2025-08-06', map='2025-08-06-06-33', ours=['rt_l0806_map'], kf=3523),
    'l1204': dict(name='Loop of 2024-12-04', map='2024-12-04-11-45', ours=['rt_l1204_map'], kf=4042),
    'farm': dict(name='Farm loop', map='2025-08-13-10-12', ours=['rt_farm_map'], kf=4178),
    'l0718': dict(name='Loop of 2025-07-18', map='2025-07-18-10-00', ours=['rt_l0718_map'], kf=5927),
    'freeway': dict(name='Freeway', map='2025-07-18-16-24', ours=['rt_freeway_map', 'rt_farm_control_full'], kf=20011),
}
OURS_FILES = {k: (FULL / 'runs' if k in ('rt_freeway_map', 'rt_farm_control_full') else OLD)
              for r in ROUTES.values() for k in r['ours']}
GLEN_DEV = ['2024-12-03-10-24', '2025-02-15-16-58', '2025-09-22-13-16', '2024-12-10-12-07']   # first-chain drives
FROZEN_C = {'bevplace': 58.0, 'sc': 0.8398, 'egonn': 99.0, 'btc': 0.7778}       # MulRan across sessions (lidar_benchmarks.md B.2), used on Sejong
FROZEN_KITTI = {'bevplace': 66.0, 'sc': 0.8859, 'egonn': 75.0, 'btc': 0.1271}   # KITTI development (kitti_baselines.md 2.0), for information


def log(text):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f'{time.strftime("%F %T")} {text}'
    with open(OUT / 'rtb.log', 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


# ---- plan: query lists ---------------------------------------------------------------------------------------------
def cmd_plan(a):
    """(map key of ours, drive, stamps) of every stored row file; only the stamps reach the query step."""
    rows = []
    for r, R in ROUTES.items():
        for key in R['ours']:
            for f in sorted(OURS_FILES[key].glob(f'{key}__*.jsonl')):
                q = f.stem.split('__')[1]
                st = [json.loads(x)['stamp'] for x in f.read_text().splitlines()]
                rows.append(dict(route=r, key=key, drive=q, queries=len(st)))
                d = OUT / 'qlist'
                d.mkdir(parents=True, exist_ok=True)
                (d / f'{key}__{q}.txt').write_text('\n'.join(map(str, st)) + '\n')
    t = pd.DataFrame(rows)
    t.to_csv(OUT / 'plan.csv', index=False)
    print(t.groupby(['route', 'key'])['queries'].agg(['count', 'sum']))


def pieces():
    t = pd.read_csv(OUT / 'plan.csv')
    return [(r.route, r.key, r.drive) for r in t.itertuples()]


# ---- map -----------------------------------------------------------------------------------------------------------
def map_dir(method, route):
    return CACHE / 'maps' / method / route


def make(method):
    import run as RUN                                             # scripts/spires_baselines/run.py
    return RUN.make(method)


class Views:
    """Map scans read once: the BEVPlace++ adapter iterates them; the Scan Context descriptor of each scan is made
    on the way (the same function as the adapter's build: run.SC.build = stack of scan_context)."""

    def __init__(self, D):
        self.D, self.sc, self.t_sc = D, [], 0.0

    def __len__(self):
        return self.D.n()

    def __iter__(self):
        from ellipse_recog.methods.scan_context import scan_context
        for i in range(self.D.n()):
            p = self.D.scan(None, i).astype(np.float64)
            t0 = time.perf_counter()
            self.sc.append(scan_context(p))
            self.t_sc += time.perf_counter() - t0
            yield p


class Plain(Views):
    def __iter__(self):
        for i in range(self.D.n()):
            yield self.D.scan(None, i).astype(np.float64)


PART = int(os.environ.get('RTB_PART', 6000))     # BEVPlace++ maps above this size are built and searched in parts (memory: the adapter keeps the whole
                 # map in lists; the freeway map of 20,011 keyframes was killed at 12 GB). The answer is the same as
                 # with one map: first candidate = the part whose best global similarity is highest; RANSAC on it.


def parts(n):
    k = -(-n // PART)
    e = np.linspace(0, n, k + 1).astype(int)
    return list(zip(e[:-1], e[1:]))


class Slice:
    """The next n views of one shared iterator (each map scan is read once)."""

    def __init__(self, it, n):
        self.it, self.n = it, n

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            yield next(self.it)


class BEVParts:
    """BEVPlace++ on a map in parts (methods/bevplace.py, the values of run.BEV): each part answers; the part with
    the highest first global similarity gives the answer (= first candidate over the whole map, RANSAC on it)."""

    def __init__(self, wd):
        import run as RUN
        RUN.BEV()                                                    # sets the upstream folder
        from ellipse_recog.methods import bevplace as bp
        self.bp = bp
        self.dirs = sorted(wd.glob('part*'), key=lambda d: int(d.name[4:]))
        self.off = np.cumsum([0] + [len(np.load(d / 'bevplace.npz')['off']) - 1 for d in self.dirs])
        self.m = []
        for d in self.dirs:
            m = bp.BEVPlace(top_k=1, log_top=RUN.N_CAND, weights=bp.WEIGHTS)
            m.load_map(d)
            self.m.append(m)

    def query(self, p):
        import torch
        best = None
        for k, m in enumerate(self.m):
            est = m.localize(run_frame(p))
            torch.cuda.synchronize()
            txt = est.debug['text']
            sim = json.loads(txt[txt.index('sims ') + 5:txt.index(' inliers')])[0]
            cand = [int(c) + int(self.off[k]) for c in json.loads(txt[txt.index('top ') + 4:txt.index(' sims')])]
            if best is None or sim > best[0]:
                best = (sim, est, cand)
        _, est, cand = best
        return dict(cand=cand, T=est.T_map_lidar, score=float(est.score) if np.isfinite(est.score) else None)

    def close(self):
        self.bp._load_map.cache_clear()
        self.bp._metric_xy.cache_clear()


def run_frame(p):
    import run as RUN
    return RUN._frame('q', p)


def cmd_map(a):
    if METHODS != PAIR:
        return map_single(a, METHODS[0])
    R = ROUTES[a.route]
    if all((map_dir(m, a.route) / '.built').exists() for m in METHODS):
        return
    free = shutil.disk_usage(CACHE.parent).free / 1e9
    if free < float(os.environ.get('RTB_MIN_FREE_GB', 30)):
        log(f'STOP map {a.route}: T9 free {free:.0f} GB')
        sys.exit(3)
    D = RT.Drive(R['map'], RT.selection(R['map'], RT.KF_STEP))
    if D.n() != R['kf']:
        log(f'WARN map {a.route}: {D.n()} keyframes, ours {R["kf"]}')
    P = D.poses()
    wb, ws = map_dir('bevplace', a.route), map_dir('sc', a.route)
    for wd in (wb, ws):
        wd.mkdir(parents=True, exist_ok=True)
    V = Views(D)
    t0 = time.perf_counter()
    it = iter(V)
    for k, (a0, a1) in enumerate(parts(D.n())):
        pd_ = wb if a1 - a0 == D.n() else wb / f'part{k}'
        pd_.mkdir(parents=True, exist_ok=True)
        make('bevplace').build(Slice(it, a1 - a0), pd_)
        z = dict(np.load(pd_ / 'bevplace.npz'))                  # the adapter builds with identity poses
        z['poses'] = P[a0:a1]
        np.savez(pd_ / 'bevplace.npz', **z)
        del z
    t = time.perf_counter() - t0
    np.save(ws / 'sc.npy', np.stack(V.sc).astype(np.float32))
    for wd, tb in ((wb, t - V.t_sc), (ws, V.t_sc)):
        np.save(wd / 'poses.npy', P)
        np.save(wd / 'stamps.npy', D.stamps)
        size = sum(f.stat().st_size for f in wd.rglob('*') if f.is_file())
        (wd / 'cost.json').write_text(json.dumps(dict(keyframes=int(D.n()), build_s=tb, bytes=size,
                                                      note='build_s includes the scan reads (bevplace)',
                                                      load=os.getloadavg())))
        (wd / '.built').write_text('ok')
        log(f'DONE map {wd.parent.name} {a.route}: {D.n()} keyframes, {tb / 60:.1f} min, {size / 1e9:.2f} GB')


def map_single(a, m):
    """Second pass: one method (egonn or btc), the same keyframes, the adapter's own build."""
    R = ROUTES[a.route]
    wd = map_dir(m, a.route)
    if (wd / '.built').exists():
        return
    free = shutil.disk_usage(CACHE.parent).free / 1e9
    if free < float(os.environ.get('RTB_MIN_FREE_GB', 30)):
        log(f'STOP map {m} {a.route}: T9 free {free:.0f} GB')
        sys.exit(3)
    D = RT.Drive(R['map'], RT.selection(R['map'], RT.KF_STEP))
    if D.n() != R['kf']:
        log(f'WARN map {a.route}: {D.n()} keyframes, ours {R["kf"]}')
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    make(m).build(Plain(D), wd)
    t = time.perf_counter() - t0
    np.save(wd / 'poses.npy', D.poses())
    np.save(wd / 'stamps.npy', D.stamps)
    size = sum(f.stat().st_size for f in wd.rglob('*') if f.is_file())
    (wd / 'cost.json').write_text(json.dumps(dict(keyframes=int(D.n()), build_s=t, bytes=size,
                                                  note='build_s includes the scan reads', load=os.getloadavg())))
    (wd / '.built').write_text('ok')
    log(f'DONE map {m} {a.route}: {D.n()} keyframes, {t / 60:.1f} min, {size / 1e9:.2f} GB')


# ---- query ---------------------------------------------------------------------------------------------------------
def run_file(key, q, methods=None):
    methods = METHODS if methods is None else methods
    if tuple(methods) == PAIR:
        return CACHE / 'runs' / f'{key}__{q}.jsonl'
    return CACHE / f'runs_{methods[0]}' / f'{key}__{q}.jsonl'


def cmd_query(a):
    route, key, q = a.route, a.key, a.drive
    out = run_file(key, q)
    if out.exists():
        return
    st = np.loadtxt(OUT / 'qlist' / f'{key}__{q}.txt', dtype=np.int64, ndmin=1)
    if LIMIT:
        st = st[:LIMIT]
    D = RT.Drive(q, st)
    if D.n() != len(st):
        log(f'WARN {key} {q}: {D.n()} of {len(st)} query scans readable')
    ads = {}
    for m in METHODS:
        wd = map_dir(m, route)
        if m == 'bevplace' and (wd / 'part0').exists():
            ads[m] = BEVParts(wd)
            continue
        ad = make(m)
        ad.load(wd, np.load(wd / 'poses.npy'))
        ads[m] = ad
    rows = []
    t_all = time.perf_counter()
    for i in range(D.n()):
        t0 = time.perf_counter()
        p = D.scan(None, i).astype(np.float64)
        row = dict(key=key, seq=q, i=i, stamp=int(D.stamps[i]), n_points=int(len(p)),
                   t_load=time.perf_counter() - t0, load=os.getloadavg()[0] if i % 100 == 0 else None)
        for m, ad in ads.items():
            t1 = time.perf_counter()
            try:
                r = ad.query(p)
                err = None
            except Exception as e:                                       # recorded per query
                r, err = dict(T=None, score=None, cand=[]), f'{type(e).__name__}: {e}'[-300:]
            wall = time.perf_counter() - t1
            T = r.get('T')
            row[m] = dict(est=None if T is None else np.asarray(T, float).ravel().tolist(),
                          score=None if r.get('score') is None else float(r['score']),
                          cand=[int(c) for c in (r.get('cand') or [])[:N_KEEP]], wall_s=wall, error=err)
        rows.append(row)
    for ad in ads.values():
        if hasattr(ad, 'close'):
            ad.close()
    if LIMIT:
        out = out.with_name(out.stem + '_smoke.jsonl')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(x) + '\n' for x in rows))
    tmp.replace(out)
    log(f'DONE query {key} {q}: {len(rows)} queries, {(time.perf_counter() - t_all) / 60:.1f} min, median load '
        f'{1e3 * np.median([x["t_load"] for x in rows]):.0f} ms, '
        + ', '.join(f'{m} {1e3 * np.median([x[m]["wall_s"] for x in rows]):.1f} ms' for m in METHODS))


def cmd_list(a):
    for r, key, q in pieces():
        print(r, key, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'map', 'query', 'list'])
    ap.add_argument('args', nargs='*')
    a = ap.parse_args()
    if a.cmd == 'map':
        a.route = a.args[0]
    elif a.cmd == 'query':
        a.route, a.key, a.drive = a.args
    {'plan': cmd_plan, 'map': cmd_map, 'query': cmd_query, 'list': cmd_list}[a.cmd](a)


if __name__ == '__main__':
    main()
