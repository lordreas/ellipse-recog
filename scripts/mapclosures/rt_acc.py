"""MapClosures on the Boreas Road Trip with several scans per query (docs/baseline_mapclosures.md section 5.2).

Queries: the 5 m queries of our accumulated Road Trip run (`ours_ufa`, rows of rt_night.py in
/media/leonard/T9/ellipse-recog/work/boreas_rt_full/runs_acc; the farm control drives against the full freeway map:
the query list of the single-scan baselines). Odometry: the stored scan-to-scan GICP odometry of every scan of the
drive (rt_night.odo_file; no truth on the query side), chained as lc.Accum does.

  smap  ROUTE       same-data map: per 2 m map keyframe the keyframe scan and one earlier scan of the map drive every
                    10 m back to 60 m (the rule of the query, with the truth poses of the map drive: map builder)
  same  KEY DRIVE   same data as ours_ufa: the query scan and one earlier scan every 10 m back to 60 m (lc.Accum
                    views), moved into the query frame by the odometry, one 0.5 m voxel map (the authors' rule);
                    against the smap map
  samesm KEY DRIVE  the same queries against the single-scan map of 2 m keyframes (rt_mc.py map; the map entries of
                    ours_ufa on the Road Trip)
  nmap  ROUTE       native map: the authors' pipeline over every scan of the map drive with the truth poses (map
                    builder): a local map per 100 m of travel, with their carry-over
  native KEY DRIVE  native query: a local map of every scan of the last 100 m of travel (odometry), in the frame of
                    the query scan
  list  same|native the (route, key, drive) pieces in the route order of the brief
  eval  same|native labels and tables with the evaluator of rtb_eval.py, against the accumulated rows of ours

Rows: MC_RT_CACHE/runs_<form>/KEY__DRIVE.jsonl (form same | native), maps_native/ROUTE.npz. The rt_night.py module
of the boreas-night worktree is imported read only (FullDrive, odo_file, the folder of drive links).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import rt_mc as RM  # noqa: E402  (sets the rtb environment and its patches)

NIGHT = next(p for p in (REPO / 'scripts' / 'boreas', Path('/home/leonard/git/ellipse-recog/.claude/worktrees/boreas-night/scripts/boreas'))
             if (p / 'rt_night.py').exists())   # rt_night.py on devel, else the old boreas-night worktree
sys.path.insert(0, str(NIGHT))
import rt_night as N  # noqa: E402
import numpy as np  # noqa: E402

MC, rtb = RM.MC, RM.rtb
CACHE = RM.CACHE
OUT = RM.OUT
ACC = N.FULL / 'runs_acc'
STEP, LMAX = 10.0, 60.0                  # lc.Accum (frozen)
LOCAL_M = MC.LOCAL_M                     # 100 m: the native local map
STILL_M = float(os.environ.get('MC_STILL_M', '0'))   # see run_drive (native)
ORDER = ['l0718', 'freeway', 'farm', 'short', 'l0806', 'l1204', 'glen']     # route order of the brief
KEY2R = {k: r for r, R in rtb.ROUTES.items() for k in R['ours']}


def log(text):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f'{time.strftime("%F %T")} {text}'
    with open(OUT / 'rt_acc.log', 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


class ReadAhead:
    """Reads the scan files ahead of use in 8 threads (page cache), at most `depth` files ahead: the NAS gives
    0.4-0.7 s per file to one reader."""

    def __init__(self, paths, depth=48):
        self.paths, self.depth = list(paths), depth
        self.pool = ThreadPoolExecutor(8)
        self.q = deque()
        self.k = 0
        self.lock = threading.Lock()
        self.fill()

    @staticmethod
    def _read(p):
        try:
            with open(p, 'rb') as fh:
                while fh.read(1 << 22):
                    pass
        except OSError:
            pass

    def fill(self):
        while self.k < len(self.paths) and len(self.q) < self.depth:
            self.q.append(self.pool.submit(self._read, self.paths[self.k]))
            self.k += 1

    def next(self):
        if self.q:
            self.q.popleft().result()
        self.fill()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def odo_chain(q):
    rel = np.load(N.odo_file(q))
    P = np.tile(np.eye(4), (len(rel), 1, 1))
    for j in range(1, len(rel)):
        P[j] = P[j - 1] @ np.linalg.inv(rel[j])                   # T_{0 <- j}
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
    return P, path


def views(path, i):
    out, mark = [], STEP
    for j in range(i - 1, -1, -1):
        d = path[i] - path[j]
        if d > LMAX + 1e-9:
            break
        if d >= mark:
            out.append(j)
            mark += STEP
    return out


def query_stamps(key, q):
    f = ACC / f'{key}__{q}.jsonl'
    if f.exists():
        return [json.loads(x)['stamp'] for x in f.read_text().splitlines()]
    return [int(x) for x in (rtb.OUT / 'qlist' / f'{key}__{q}.txt').read_text().split()]


def scan_path(D, i):
    return D.S.path / 'lidar' / f'{int(D.stamps[i])}.bin'


def pieces():
    out = []
    for r in ORDER:
        for key in rtb.ROUTES[r]['ours']:
            for f in sorted((rtb.OUT / 'qlist').glob(f'{key}__*.txt')):
                q = f.stem.split('__')[1]
                if key != 'rt_farm_control_full' and not (ACC / f'{key}__{q}.jsonl').exists():
                    continue
                out.append((r, key, q))
    return out


def native_db(route, folder):
    F = MC.Feats(CACHE / folder / f'{route}.npz')
    db = MC.mcb().Database(MC.HAMMING, MC.RES)
    for k in range(len(F)):
        r = F.at(k)
        if r is not None and len(r[1]):
            db.add(k, r[0], r[1], r[2])
    return F, db, F.z['pose'].reshape(-1, 4, 4)


def answer(db, poses, r, kxyz):
    """Best reference -> (pose, inliers, cand, refs); cand = the map keyframe nearest to the answer position (the
    place answer; a reference local map can lie up to 100 m from the query)."""
    if r is None or len(r['kp']) == 0:
        return None, None, [], []
    o = db.query(r['T_ground'], r['kp'], r['desc'], -1)
    if len(o['ids']) == 0:
        return None, None, [], []
    k = int(o['ids'][0])
    T = poses[k] @ np.linalg.inv(o['poses'][0])
    c = int(np.argmin(np.linalg.norm(kxyz - T[:3, 3][None], axis=1)))
    return T, float(o['inliers'][0]), [c], [int(x) for x in o['ids'][:rtb.N_KEEP]]


def run_drive(form, route, key, q):
    out = CACHE / f'runs_{form}' / f'{key}__{q}.jsonl'
    if out.exists():
        return
    t0 = time.perf_counter()
    m = MC.mcb()
    kxyz = np.load(rtb.map_dir('mapclosures', route) / 'poses.npy')[:, :3, 3]
    if form == 'samesm':
        ad = RM.Adapter()
        wd = rtb.map_dir('mapclosures', route)
        ad.load(wd, np.load(wd / 'poses.npy'))
        db, poses = ad.db, ad.P
    else:
        _, db, poses = native_db(route, 'maps_same' if form == 'same' else 'maps_native')
    D = N.FullDrive(q)
    P, path = odo_chain(q)
    st = query_stamps(key, q)
    sel = [(int(t), D.pos[int(t)]) for t in st if int(t) in D.pos and D.pos[int(t)] < len(P)]
    if len(sel) != len(st):
        log(f'WARN {form} {key} {q}: {len(sel)} of {len(st)} queries with a scan and odometry')
    rows = []
    if form in ('same', 'samesm'):
        need = sorted({j for _, i in sel for j in [i] + views(path, i)})
    else:
        i0 = sel[0][1] if sel else 0
        j0 = max(0, int(np.searchsorted(path, path[i0] - LOCAL_M, 'left')))
        need = list(range(j0, sel[-1][1] + 1)) if sel else []
    ra = ReadAhead([scan_path(D, j) for j in need])
    pos = {j: k for k, j in enumerate(need)}
    done = -1

    def scan(j):                                             # in the order of `need`
        nonlocal done
        while done < pos[j]:
            ra.next()
            done += 1
        return MC.clip(D.scan(None, j))
    if form in ('same', 'samesm'):
        cache = {}
        for t, i in sel:
            t1 = time.perf_counter()
            js = sorted([i] + views(path, i))
            for j in [j for j in cache if j < js[0]]:
                del cache[j]
            parts = []
            for j in js:
                if j not in cache:
                    cache[j] = scan(j)
                T = np.linalg.inv(P[i]) @ P[j]
                parts.append(MC.tf(cache[j], T))
            r = m.describe(m.voxel_cloud(parts, MC.RES), MC.RES, MC.DENS_THR)
            T, sc, cand, refs = answer(db, poses, r, kxyz)
            rows.append(dict(key=key, seq=q, i=int(i), stamp=t, views=len(js), mapclosures=dict(
                est=None if T is None else T.ravel().tolist(), score=sc, cand=cand, refs=refs,
                wall_s=time.perf_counter() - t1, error=None)))
    else:
        want = {i: t for t, i in sel}
        sm = m.SlidingMap(MC.RES)
        t1 = time.perf_counter()
        last = None
        for j in need:
            pts = scan(j)
            # STILL_M > 0 (re-runs of drives whose window outgrew the memory limit while the car stood): a scan
            # moved less than STILL_M from the last added scan is not added (its points repeat the last scan's)
            if STILL_M <= 0 or last is None or np.linalg.norm(P[j][:3, 3] - P[last][:3, 3]) >= STILL_M:
                sm.add(j, MC.tf(pts, P[j]))
                last = j
            lo = int(np.searchsorted(path, path[j] - LOCAL_M, 'left'))
            sm.drop_before(lo)
            if j not in want:
                continue
            r = sm.describe(np.linalg.inv(P[j]), MC.RES, MC.DENS_THR)
            T, sc, cand, refs = answer(db, poses, r, kxyz)
            rows.append(dict(key=key, seq=q, i=int(j), stamp=want[j], frames=int(sm.num_frames()),
                             mapclosures=dict(est=None if T is None else T.ravel().tolist(), score=sc, cand=cand,
                                              refs=refs,
                                              wall_s=time.perf_counter() - t1, error=None)))
            t1 = time.perf_counter()
    ra.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(x) + '\n' for x in rows))
    tmp.replace(out)
    log(f'DONE {form} {key} {q}: {len(rows)} queries, {len(need)} scans read, {(time.perf_counter() - t0) / 60:.1f} min')


class RelDrive:
    """Map drive for the authors' pipeline: every scan, truth poses relative to the first scan (the pipeline starts
    at the identity); local-map poses are moved back to the map frame afterwards."""

    def __init__(self, s):
        self.D = N.FullDrive(s)
        self.G = self.D.poses()
        self.T0 = self.G[0].copy()
        self.P = np.linalg.inv(self.T0)[None] @ self.G
        self.ra = ReadAhead([scan_path(self.D, j) for j in range(self.D.n())])

    def n(self, s=None):
        return self.D.n()

    def poses(self, s=None):
        return self.P

    def scan(self, s, j):
        self.ra.next()
        return self.D.scan(None, j)


def cmd_smap(route):
    """Map entries of the same-data row: the 2 m keyframes of the single-scan map (same stamps and poses), each with
    the earlier scans of the map drive every 10 m back to 60 m (path and placement by the truth poses)."""
    f = CACHE / 'maps_same' / f'{route}.npz'
    if f.exists():
        return
    t0 = time.perf_counter()
    m = MC.mcb()
    wd = rtb.map_dir('mapclosures', route)
    st, KP = np.load(wd / 'stamps.npy'), np.load(wd / 'poses.npy')
    D = N.FullDrive(rtb.ROUTES[route]['map'])
    G = D.poses()
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))]
    ks = [D.pos.get(int(t), -1) for t in st]
    need = sorted({j for i in ks if i >= 0 for j in [i] + views(path, i)})
    ra = ReadAhead([scan_path(D, j) for j in need])
    pos = {j: k for k, j in enumerate(need)}
    done = -1
    cache = {}
    w = MC.Writer()
    for e, i in enumerate(ks):
        t1 = time.perf_counter()
        if i < 0:
            w.add(e, None, pose=KP[e].ravel().tolist(), npts=0, secs=0.0)
            continue
        js = sorted([i] + views(path, i))
        for j in [j for j in cache if j < js[0]]:
            del cache[j]
        parts = []
        for j in js:
            if j not in cache:
                while done < pos[j]:
                    ra.next()
                    done += 1
                cache[j] = MC.clip(D.scan(None, j))
            parts.append(MC.tf(cache[j], np.linalg.inv(G[i]) @ G[j]))
        cloud = m.voxel_cloud(parts, MC.RES)
        r = m.describe(cloud, MC.RES, MC.DENS_THR)
        w.add(e, r, pose=G[i].ravel().tolist(), npts=int(len(cloud)), views=len(js), secs=time.perf_counter() - t1)
    ra.close()
    w.save(f)
    log(f'DONE smap {route}: {len(ks)} entries ({sum(i < 0 for i in ks)} without a scan), {len(need)} scans read, '
        f'{(time.perf_counter() - t0) / 60:.1f} min')


def cmd_nmap(route):
    f = CACHE / 'maps_native' / f'{route}.npz'
    if f.exists():
        return
    t0 = time.perf_counter()
    RD = RelDrive(rtb.ROUTES[route]['map'])
    w = MC.mfeat_native(RD, None, None)
    RD.ra.close()
    for r in w.rows:
        r['pose'] = (RD.T0 @ np.asarray(r['pose']).reshape(4, 4)).ravel().tolist()
    w.save(f)
    log(f'DONE nmap {route}: {len(w.rows)} local maps from {RD.n()} scans, {(time.perf_counter() - t0) / 60:.1f} min')


def cmd_recand(form):
    """Rows written before the place answer was the nearest keyframe: cand = keyframe nearest to the answer, the
    former cand list kept as refs."""
    for f in sorted((CACHE / f'runs_{form}').glob('*.jsonl')):
        key = f.stem.split('__')[0]
        kxyz = np.load(rtb.map_dir('mapclosures', KEY2R[key]) / 'poses.npy')[:, :3, 3]
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        if rows and 'refs' in rows[0]['mapclosures']:
            continue
        for x in rows:
            e = x['mapclosures']
            e['refs'] = e['cand']
            if e['est'] is not None:
                t = np.asarray(e['est']).reshape(4, 4)[:3, 3]
                e['cand'] = [int(np.argmin(np.linalg.norm(kxyz - t[None], axis=1)))]
        f.write_text(''.join(json.dumps(x) + '\n' for x in rows))


def cmd_eval(form):
    """rtb_eval.py on these rows; ours = the accumulated rows (ours_ufa) where they exist, the single-scan rows of
    ours for the farm control drives (no accumulated run of ours there). Rows: B = oracle per route, C = frozen
    MulRan across-session value of the form (native > 5, same data > 4), K = published (> 5)."""
    os.environ['RTB_EVAL'] = ''
    import rtb_eval as E
    E.EVAL = ('mapclosures',)
    E.ROWS = [('ours', '-')] + [('mapclosures', r) for r in 'BCK']
    E.NAME['ours'] = 'Ours, accumulation (ours_ufa)'
    E.NAME['mapclosures'] = {'native': 'MapClosures native', 'same': 'MapClosures same data',
                             'samesm': 'MapClosures same queries, single-scan map'}[form]
    fz = json.loads((REPO / 'configs' / 'lidar_benchmarks' /
                     f'mapclosures_{"native" if form == "native" else "same"}_frozen.json').read_text())
    rtb.FROZEN_C['mapclosures'] = float(fz['thresholds_B']['mxs'])
    rtb.FROZEN_KITTI['mapclosures'] = float(MC.INLIERS_A)
    rtb.PAIR = ('mapclosures',)
    rtb.OURS_FILES = {k: (ACC if k != 'rt_farm_control_full' else v) for k, v in rtb.OURS_FILES.items()}
    have = {f.name for f in (CACHE / f'runs_{form}').glob('*.jsonl')}
    rtb.run_file = lambda key, q, ms=None: (CACHE / f'runs_{form}' / f'{key}__{q}.jsonl'
                                            if tuple(ms or ()) == ('mapclosures',) else CACHE / 'none' / 'none.jsonl')
    load = E.load

    def load_present():                      # routes not run (native budget): left out, listed in the log
        f = load()
        ok = [f'{k}__{s}.jsonl' in have for k, s in zip(f['key'], f['seq'])]
        miss = sorted({(k, s) for (k, s), o in zip(zip(f['key'], f['seq']), ok) if not o})
        if miss:
            log(f'eval {form}: {len(miss)} drives without rows of this form: {miss}')
        return f[np.asarray(ok)].reset_index(drop=True)
    E.load = load_present
    md = rtb.map_dir
    rtb.map_dir = lambda method, route: md('mapclosures', route)
    rtb.OUT = OUT / f'acc_{form}'
    rtb.OUT.mkdir(parents=True, exist_ok=True)
    E.main()


def main():
    cmd = sys.argv[1]
    if cmd in ('same', 'samesm', 'native'):
        key, q = sys.argv[2], sys.argv[3]
        run_drive(cmd, KEY2R[key], key, q)
    elif cmd == 'nmap':
        cmd_nmap(sys.argv[2])
    elif cmd == 'smap':
        cmd_smap(sys.argv[2])
    elif cmd == 'recand':
        cmd_recand(sys.argv[2])
    elif cmd == 'list':
        for r, key, q in pieces():
            print(r, key, q)
    elif cmd == 'eval':
        cmd_eval(sys.argv[2])


if __name__ == '__main__':
    main()
