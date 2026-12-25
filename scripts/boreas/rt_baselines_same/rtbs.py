"""BEVPlace++, EgoNN and Scan Context on the Boreas Road Trip with the same scans as our accumulated query (ours_ufa).

docs/boreas_rt_baselines_same.md. The wrappers, settings, map keyframes, labels and evaluator are those of
scripts/boreas/rt_baselines/ (rtb.py, rtb_eval.py), unchanged; only the cloud that reaches a method changes:

  query      the query scan plus one earlier scan per 10 m of odometry path back to 60 m (at most 7 scans; the rule of
             lc.Accum, the views of scripts/mapclosures/rt_acc.py), all points, joined in the frame of the query scan
             by the scan-to-scan odometry (default: the repaired odometry A, docs/odo_fix.md; no truth here)
  map entry  per 2 m keyframe of the map drive (the keyframes of rtb.py) the same window rule on the truth poses of
             the map drive (map builder)

Scans: rt_night.FullDrive (every scan with a file and a paired image; de-skewed, points within 1 m removed: the
function of the single-scan rows). Queries: the 5 m queries of our accumulated rows (runs_acc); the farm control drives
against the freeway map: the query list of the single-scan baselines.

  rtbs.py plan                      query lists from runs_acc (+ farm control) -> OUT/qlist, OUT/plan.csv
  rtbs.py map ROUTE                 joined map (RTB_METHODS: 'bevplace sc' or 'egonn'), maps in parts (RTB_PART)
  rtbs.py query ROUTE KEY DRIVE     joined queries of one drive against the joined map
  rtbs.py list [ROUTE ...]          pieces (route key drive) whose odometry file is complete
  rtbs.py odo DRIVE                 exit 0 if the odometry of the drive is complete

Env: RTBS_ODO = A (default) | stored; RTB_CACHE (default /media/leonard/T9/ellipse-recog/rt_baselines_same).
"""
from __future__ import annotations

import functools
import json
import os
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('RTB_CACHE', '/media/leonard/T9/ellipse-recog/rt_baselines_same')
os.environ.setdefault('RTB_PART', '4000')    # BEVPlace++ maps built in parts of 4,000 keyframes (build memory), merged
MAIN = Path('/home/leonard/git/ellipse-recog')
sys.path.insert(0, str(MAIN / 'scripts' / 'boreas' / 'rt_baselines'))
sys.path.insert(0, str(MAIN / '.claude' / 'worktrees' / 'boreas-night' / 'scripts' / 'boreas'))
import numpy as np  # noqa: E402

import rtb  # noqa: E402
import rt_night as N  # noqa: E402  (read only: FullDrive, odo_file, folder of drive links)

RT = rtb.RT
ODO = os.environ.get('RTBS_ODO', 'A')
ODO_A = Path('/media/leonard/T9/ellipse-recog/odo_fix/A')
ACC = N.FULL / 'runs_acc'
rtb.OUT = MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_baselines_same'
OUT = rtb.OUT
STEP, LMAX = 10.0, 60.0                      # lc.Accum (frozen)
MODE = {'side': 'query'}


def odo_path(q):
    if ODO == 'A':
        return ODO_A / f'rel_{q}.npy'
    return Path(N.odo_file(q))


def odo_ready(q):
    f = odo_path(q)
    if ODO == 'A':
        return f.exists() and Path(str(f) + '.DONE').exists()
    return f.exists()


def odo_chain(q):
    rel = np.load(odo_path(q))
    P = np.tile(np.eye(4), (len(rel), 1, 1))
    for j in range(1, len(rel)):
        P[j] = P[j - 1] @ np.linalg.inv(rel[j])                   # T_{0 <- j}
    return P


def path_of(P):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]


def views(path, i):
    """Earlier scans: the first one at least 10, 20, ... m of path back, up to 60 m (rt_acc.views, lc.Accum)."""
    out, mark = [], STEP
    for j in range(i - 1, -1, -1):
        d = path[i] - path[j]
        if d > LMAX + 1e-9:
            break
        if d >= mark:
            out.append(j)
            mark += STEP
    return out


class ReadAhead:
    """Reads the scan files ahead of use in 8 threads (page cache), at most `depth` files ahead (rt_acc.ReadAhead)."""

    def __init__(self, paths, depth=64):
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


class Joined:
    """Selected scans of one drive, each joined with its earlier views (index = position in the selection). The
    interface of rt.Drive (n, scan, poses, stamps), so that rtb.py builds maps and runs queries unchanged."""

    def __init__(self, s, stamps, side):
        self.s, self.side = s, side
        self.D = N.FullDrive(s)
        if side == 'map':
            self.P = self.D.poses()                              # truth poses of the map drive (map builder)
        else:
            self.P = odo_chain(s)                                # odometry; no truth on the query side
        self.path = path_of(self.P)
        keep = [(int(t), self.D.pos[int(t)]) for t in stamps
                if int(t) in self.D.pos and self.D.pos[int(t)] < len(self.P)]
        self.stamps = np.asarray([t for t, _ in keep], np.int64)
        self.idx = [i for _, i in keep]
        self.dropped = len(stamps) - len(keep)
        self.lists = [sorted([i] + views(self.path, i)) for i in self.idx]
        need = sorted({j for js in self.lists for j in js})
        self.pos = {j: k for k, j in enumerate(need)}
        self.ra = ReadAhead([self.D.S.path / 'lidar' / f'{int(self.D.stamps[j])}.bin' for j in need])
        self.done = -1
        self.cache = {}
        self.n_views = []

    def n(self, s=None):
        return len(self.idx)

    def poses(self, s=None):
        return self.P[self.idx]

    def _scan(self, j):
        if j not in self.cache:
            while self.done < self.pos[j]:
                self.ra.next()
                self.done += 1
            self.cache[j] = self.D.scan(None, j)
        return self.cache[j]

    def scan(self, s, k):
        i, js = self.idx[k], self.lists[k]
        for j in [j for j in self.cache if j < js[0]]:
            del self.cache[j]
        Ti = np.linalg.inv(self.P[i])
        parts = []
        for j in js:
            p = self._scan(j)
            if j == i:
                parts.append(np.asarray(p, np.float32))
            else:
                T = Ti @ self.P[j]
                parts.append((np.asarray(p, np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
        self.n_views.append(len(js))
        return np.ascontiguousarray(np.concatenate(parts))

    def close(self):
        self.ra.close()


# ---- BEVPlace++ map: one merged map, local descriptors read from disk -------------------------------------------------
def merge_bev(route):
    """The parts of rtb.cmd_map in one map (the answer of one map: global similarity over every keyframe, RANSAC on
    the first candidate). The local descriptors go to desc.npy, read memory-mapped: only the slice of the first
    candidate is moved to the GPU per query (same values; the GPU holds the global descriptors and key point positions,
    so the job stays below the shared-lock limit of 4 GB). The BEV images of the map are not kept."""
    wd = rtb.map_dir('bevplace', route)
    if (wd / 'desc.npy').exists():
        return
    parts = sorted(wd.glob('part*'), key=lambda d: int(d.name[4:])) or [wd]
    G, kp, off, poses, uid = [], [], [0], [], []
    for d in parts:
        z = np.load(d / 'bevplace.npz')
        G.append(z['G']); kp.append(z['kp']); poses.append(z['poses']); uid.append(z['uid'])
        off.extend((z['off'][1:] + off[-1]).tolist())
    # descriptors streamed part by part into one memory-mapped file (the freeway map holds about 8 GB)
    first = np.load(parts[0] / 'bevplace.npz')['desc']
    out = np.lib.format.open_memmap(wd / 'desc.tmp.npy', mode='w+', dtype=first.dtype, shape=(off[-1], first.shape[1]))
    del first
    a = 0
    for d in parts:
        x = np.load(d / 'bevplace.npz')['desc']
        out[a:a + len(x)] = x
        a += len(x)
        del x
    out.flush()
    del out
    np.savez(wd / 'bevplace.tmp.npz', G=np.concatenate(G), kp=np.concatenate(kp), off=np.asarray(off),
             poses=np.concatenate(poses), uid=np.concatenate(uid))
    (wd / 'bevplace.tmp.npz').replace(wd / 'bevplace.npz')
    (wd / 'desc.tmp.npy').replace(wd / 'desc.npy')
    import shutil
    for d in parts:
        if d != wd:
            shutil.rmtree(d)
    rtb.log(f'merged bevplace map {route}: {len(parts)} parts, {off[-1]:,} key points, '
            f'{sum(f.stat().st_size for f in wd.rglob("*") if f.is_file()) / 1e9:.2f} GB')


def patch_bev():
    import torch
    from ellipse_recog.methods import bevplace as bp

    class MDesc:
        def __init__(self, a):
            self.a = a

        def __getitem__(self, s):
            return torch.from_numpy(np.ascontiguousarray(self.a[s])).cuda()

    @functools.lru_cache(maxsize=None)
    def _load_map(workdir):
        z = np.load(Path(workdir) / 'bevplace.npz')
        d = Path(workdir) / 'desc.npy'
        desc = MDesc(np.load(d, mmap_mode='r')) if d.exists() else torch.from_numpy(z['desc']).cuda()
        return z['poses'], z['off'], torch.from_numpy(z['G']).cuda(), z['kp'].astype(np.int64), desc
    bp._load_map = _load_map


def drive_factory(s, stamps):
    return Joined(s.split('#')[0], stamps, MODE['side'])          # 'drive#c': chunk c of the drive's queries


RT.Drive = drive_factory


CHUNK = int(os.environ.get('RTBS_CHUNK', 1500))      # queries per job (GPU-lock holds under 30 min)
CHUNK_NAS = int(os.environ.get('RTBS_CHUNK_NAS', 200))
KF_PART = int(os.environ.get('RTBS_KF_PART', 2500))  # map keyframes per job


def cmd_plan():
    import pandas as pd
    rows = []
    d = OUT / 'qlist'
    d.mkdir(parents=True, exist_ok=True)
    for r, R in rtb.ROUTES.items():
        for key in R['ours']:
            if key == 'rt_farm_control_full':
                files = sorted((MAIN / 'data' / 'work' / 'demos' / 'boreas_rt_baselines' / 'qlist').glob(f'{key}__*.txt'))
            else:
                files = sorted(ACC.glob(f'{key}__*.jsonl'))
            for f in files:
                q = f.stem.split('__')[1]
                if f.suffix == '.txt':
                    st = [int(x) for x in f.read_text().split()]
                else:
                    st = [json.loads(x)['stamp'] for x in f.read_text().splitlines()]
                (d / f'{key}__{q}.txt').write_text('\n'.join(map(str, st)) + '\n')
                nas = str(os.path.realpath(N.LINKS / RT.seqname(q))).startswith('/mnt')
                n = -(-len(st) // (CHUNK_NAS if nas else CHUNK))     # NAS drives: short chunks (reads at ~3 files/s)
                for c, part in enumerate(np.array_split(np.asarray(st), n)):
                    (d / f'{key}__{q}#{c}.txt').write_text('\n'.join(map(str, part)) + '\n')
                rows.append(dict(route=r, key=key, drive=q, queries=len(st), chunks=n, nas=nas))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / 'plan.csv', index=False)
    print(t.groupby(['route', 'key'])[['queries', 'chunks']].sum())


def run_name(key, drive):
    return rtb.run_file(key, drive)


def merge_chunks():
    """Chunk rows key__drive#c.jsonl -> key__drive.jsonl once every chunk of the drive is there."""
    import pandas as pd
    t = pd.read_csv(OUT / 'plan.csv')
    for x in t.itertuples():
        out = run_name(x.key, x.drive)
        if out.exists():
            continue
        parts = [out.with_name(f'{x.key}__{x.drive}#{c}.jsonl') for c in range(x.chunks)]
        if all(p.exists() for p in parts):
            tmp = out.with_suffix('.tmp')
            rows = [json.loads(y) for p in parts for y in p.read_text().splitlines()]
            for i, y in enumerate(rows):
                y['seq'], y['i'] = x.drive, i
            tmp.write_text(''.join(json.dumps(y) + '\n' for y in rows))
            tmp.replace(out)
            for p in parts:
                p.unlink()
            rtb.log(f'merged rows {out.parent.name}/{out.name}: {x.chunks} chunks')


def map_part(route, k):
    """Keyframes [k * KF_PART, (k + 1) * KF_PART) of the route's map, joined (map builder: truth poses)."""
    R = rtb.ROUTES[route]
    st = RT.selection(R['map'], RT.KF_STEP)
    a0, a1 = k * KF_PART, min(len(st), (k + 1) * KF_PART)
    import time
    done = all((rtb.map_dir(m, route) / f'kpart{k}' / '.done').exists() for m in rtb.METHODS)
    if done or a0 >= len(st):
        return
    MODE['side'] = 'map'
    D = Joined(R['map'], st[a0:a1], 'map')
    t0 = time.perf_counter()
    if rtb.METHODS == rtb.PAIR:
        wb, ws = rtb.map_dir('bevplace', route) / f'kpart{k}', rtb.map_dir('sc', route) / f'kpart{k}'
        for w in (wb, ws):
            w.mkdir(parents=True, exist_ok=True)
        V = rtb.Views(D)
        rtb.make('bevplace').build(V, wb)
        z = dict(np.load(wb / 'bevplace.npz'))
        z['poses'] = D.poses()
        z.pop('bev', None)
        np.savez(wb / 'bevplace.npz', **z)
        np.save(ws / 'sc.npy', np.stack(V.sc).astype(np.float32))
        t = time.perf_counter() - t0
        for w, tb in ((wb, t - V.t_sc), (ws, V.t_sc)):
            np.save(w / 'stamps.npy', D.stamps)
            (w / 'cost.json').write_text(json.dumps(dict(keyframes=int(D.n()), build_s=tb, load=os.getloadavg())))
            (w / '.done').write_text('ok')
    else:
        m = rtb.METHODS[0]
        w = rtb.map_dir(m, route) / f'kpart{k}'
        w.mkdir(parents=True, exist_ok=True)
        rtb.make(m).build(rtb.Plain(D), w)
        np.save(w / 'stamps.npy', D.stamps)
        (w / 'cost.json').write_text(json.dumps(dict(keyframes=int(D.n()), build_s=time.perf_counter() - t0,
                                                     load=os.getloadavg())))
        (w / '.done').write_text('ok')
    D.close()
    rtb.log(f'DONE map part {route} {k} ({a0}-{a1}) {" ".join(rtb.METHODS)}: {(time.perf_counter() - t0) / 60:.1f} min')


def map_merge(route):
    """Parts -> one map per method (the files of rtb.py / merge_bev), keyframe count checked."""
    import shutil
    R = rtb.ROUTES[route]
    st = RT.selection(R['map'], RT.KF_STEP)
    n = -(-len(st) // KF_PART)
    for m in rtb.METHODS:
        wd = rtb.map_dir(m, route)
        if (wd / '.built').exists():
            continue
        parts = [wd / f'kpart{k}' for k in range(n)]
        for k, p in enumerate(parts):                  # a merge stopped after the renaming (bevplace)
            if not p.exists() and (wd / f'part{k}' / '.done').exists():
                (wd / f'part{k}').rename(p)
        if not all((p / '.done').exists() for p in parts):
            raise SystemExit(f'map {m} {route}: parts missing')
        stamps = np.concatenate([np.load(p / 'stamps.npy') for p in parts])
        D = N.FullDrive(R['map'])
        G = D.poses()
        P = G[[D.pos[int(t)] for t in stamps]]
        if len(stamps) != R['kf']:
            rtb.log(f'WARN map {m} {route}: {len(stamps)} keyframes, single-scan map {R["kf"]}')
        if m == 'bevplace':
            for k, p in enumerate(parts):
                p.rename(wd / f'part{k}')
            merge_bev(route)
        elif m == 'sc':
            np.save(wd / 'sc.npy', np.concatenate([np.load(p / 'sc.npy') for p in parts]))
        elif m == 'egonn':
            zs = [np.load(p / 'egonn.npz') for p in parts]
            off = [0]
            for z in zs:
                off.extend((z['off'][1:] + off[-1]).tolist())
            np.savez(wd / 'egonn.npz', G=np.concatenate([z['G'] for z in zs]), kp=np.concatenate([z['kp'] for z in zs]),
                     desc=np.concatenate([z['desc'] for z in zs]), off=np.asarray(off))
        cost = [json.loads((p / 'cost.json').read_text()) if (p / 'cost.json').exists() else {} for p in parts]
        np.save(wd / 'poses.npy', P)
        np.save(wd / 'stamps.npy', stamps)
        size = sum(f.stat().st_size for f in wd.rglob('*') if f.is_file())
        (wd / 'cost.json').write_text(json.dumps(dict(keyframes=int(len(stamps)), parts=cost, bytes=size,
                                                      build_s=sum(c.get('build_s', 0) for c in cost))))
        for p in parts:
            if p.exists():
                shutil.rmtree(p)
        (wd / '.built').write_text('ok')
        rtb.log(f'DONE map {m} {route}: {len(stamps)} keyframes from {n} parts, {size / 1e9:.2f} GB')


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'plan':
        return cmd_plan()
    if cmd == 'odo':
        sys.exit(0 if odo_ready(args[0]) else 1)
    if cmd == 'mergerows':
        return merge_chunks()
    if cmd == 'list':                      # list [--nas] ROUTE ...: chunk pieces without rows, odometry complete
        import pandas as pd
        nas = '--nas' in args
        args = [x for x in args if x != '--nas']
        t = pd.read_csv(OUT / 'plan.csv')
        t['dev'] = ~t['drive'].isin(rtb.GLEN_DEV)            # the 4 Glen Shields development drives first (row A)
        t = t.sort_values('dev', kind='stable')
        for r in (args or list(rtb.ROUTES)):
            for x in t[t['route'] == r].itertuples():
                if bool(x.nas) != nas or not odo_ready(x.drive) or run_name(x.key, x.drive).exists():
                    continue
                for c in range(x.chunks):
                    if not run_name(x.key, f'{x.drive}#{c}').exists():
                        print(x.route, x.key, f'{x.drive}#{c}')
        return
    if cmd == 'mapparts':
        R = rtb.ROUTES[args[0]]
        print(-(-len(RT.selection(R['map'], RT.KF_STEP)) // KF_PART))
        return
    a = type('A', (), {})()
    if cmd == 'mappart':
        return map_part(args[0], int(args[1]))
    if cmd == 'mapmerge':
        return map_merge(args[0])
    if cmd == 'query':
        MODE['side'] = 'query'
        a.route, a.key, a.drive = args
        drive = a.drive.split('#')[0]
        if not odo_ready(drive):
            rtb.log(f'SKIP query {a.key} {a.drive}: odometry {ODO} not complete')
            sys.exit(4)
        rtb.log(f'start query {a.key} {a.drive} methods {" ".join(rtb.METHODS)} odometry {ODO}')
        if 'bevplace' in rtb.METHODS:
            if not (rtb.map_dir('bevplace', a.route) / 'desc.npy').exists():
                raise SystemExit(f'bevplace map {a.route} not merged')
            patch_bev()
        return rtb.cmd_query(a)
    raise SystemExit(f'unknown command {cmd}')


if __name__ == '__main__':
    main()
