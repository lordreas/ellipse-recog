"""MapClosures (Gupta et al., IJRR 2026; github.com/PRBonn/MapClosures v2.2.0) on the LiDAR test sets with the protocol
of the stored baselines (docs/baseline_mapclosures.md). Runs in data/work/mapclosures/venv (the authors' wheel
map_closures 2.2.0 and the binding mc_bench built from their v2.2.0 source, scripts/mapclosures/native/). Writes
per-query rows in the stored layout, method ``mapclosures_native`` or ``mapclosures_same``, so the readers of the stored
baselines read them. Task specification (queries, map entries, exclusion, control maps, row fields): that of
scripts/segmap/run_segmap.py.

  run_mc.py qfeat --data D --seq S --side qlc|qxs --form F [--piece i/n]   features of the query local maps
  run_mc.py mfeat --data D --seq S --form F [--limit N]                    features of the map local maps
  run_mc.py merge-feat --data D --seq S --side ... --form F                 pieces into one file
  run_mc.py run  --task T --seq S [--kind K] [--map M] [--tag X] [--qstride k] --form F
  run_mc.py plan --phase dev|test --form F                                  one job per line: '<stage> <arguments>'
  run_mc.py time --set kitti|nclt|mulran --form F [--n 400]                 full chain per query
  run_mc.py size --form F                                                   stored map bytes per km

Forms:
  native  query: the authors' local map over the last 100 m of travel before the query scan (every scan of the drive,
          range 100 m, the authors' voxel map: 0.5 m voxels, at most 20 points), placed with the stored scan-to-scan
          GICP odometry of our accumulation row (no ground truth); map: the authors' pipeline (a new local map after
          100 m, the points within 100 m of the end carried into the next one) over every scan of the map drive placed
          with the map poses of the protocol.
  same    query: the scans that our accumulation row ours_ufa reads (lc.Accum: the query scan and one earlier scan per
          10 m back to 60 m, odometry), map: ours' map entries (keyframes every 2 m) with the same rule on the map
          poses (scripts/lidar_benchmarks/same_data_cloud.py); each cloud through the authors' voxel map (0.5 m, 20).
Matching (both forms): the authors' density image (0.5 m, 5% threshold), ORB (500, one level), self-similarity
pruning (35 bits), HBST tree (Hamming 50), 2-point RANSAC per reference map (inliers within 3 pixels), pose
T_query<-ref with the two ground alignments; answer = the reference with the most inliers; score = its inlier count.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('KITTI_POSES', 'semantic')        # stage 1: SemanticKITTI poses (docs/kitti_baselines.md 2R)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('lidar_benchmarks', 'kitti_baselines'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
sys.path.insert(0, str(REPO / 'data' / 'work' / 'mapclosures' / 'build'))
import data as Dm  # noqa: E402
import kitti as K  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402
import same_data_cloud as SD  # noqa: E402

METHOD = {'native': 'mapclosures_native', 'same': 'mapclosures_same'}
WORK = Dm.MAIN / 'data' / 'work' / 'demos'
OWN = WORK / 'mapclosures'
CACHE = Path(os.environ.get('MC_CACHE', '/media/leonard/T9/ellipse-recog/mapclosures'))
RES = 0.5                    # density_map_resolution (MapClosuresConfig) = voxel size of the local map
DENS_THR = 0.05              # density_threshold
HAMMING = 50                 # hamming_distance_threshold
INLIERS_A = 5                # inliers_threshold: a closure if number_of_inliers > 5 (pipeline.py)
MAX_RANGE = 100.0            # KISSConfig.data.max_range of the pipeline; also the local-map travel (pipeline.py)
LOCAL_M = 100.0              # native query: travel of the window (the pipeline closes a map after 100 m)
N_CAND_KGL = 25
PIECE = 1500                 # query windows per qfeat job


NAS = '/mnt/ugnas/Datasets/'
MIRROR = str(CACHE / 'scans') + '/'
_fromfile = np.fromfile


def _fromfile_mirror(f, *args, **kw):
    """Scan files are read from the T9 copy of scripts/mapclosures/mirror.sh when it holds the file (the same bytes;
    the NAS gives 0.4-0.7 s per file), else from the NAS. Only the readers of this process are affected."""
    p = os.fspath(f) if isinstance(f, (str, os.PathLike)) else None
    if p is not None and p.startswith(NAS):
        q = MIRROR + p[len(NAS):]
        if os.path.exists(q):
            f = q
    return _fromfile(f, *args, **kw)


np.fromfile = _fromfile_mirror


def mcb():
    import mc_bench
    return mc_bench


def clip(p: np.ndarray) -> np.ndarray:
    """KISS-ICP preprocessing of the pipeline: points within max_range 100 m (min_range 0). No deskewing: every
    method of the benchmark reads the scans as stored."""
    p = np.asarray(p[:, :3], np.float64)
    r2 = np.einsum('ij,ij->i', p, p)
    return p[(r2 <= MAX_RANGE * MAX_RANGE) & (r2 > 0.0)]


def tf(p: np.ndarray, T: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


# ---- frame sets -------------------------------------------------------------------------------------------------------
def qbase(D, seq) -> np.ndarray:
    """Frames a query of the protocol can be: KITTI every frame, MulRan and NCLT one per 1 m."""
    return np.arange(D.n(seq)) if D.name == 'kitti' else np.asarray(D.sampled(seq), int)


def odometry_path(data: str, side: str, seq: str) -> Path:
    """Stored scan-to-scan GICP odometry of the accumulation rows: qlc = kitti_lc (KITTI stage 1 and loop closure) or
    mulran_lc (MulRan loop closure) rel.npy; qxs = <data>_xs rel.npz (across sessions, Sejong, NCLT, controls)."""
    if side == 'qlc':                      # the odometry chosen for the run (lc.select_odo; review finding 3)
        return L.odo_path(L.out_root(data), seq, 'npy')
    return L.odo_path(X.out_root(data), seq, 'npz')


def same_side(data: str, side: str) -> str:
    if side == 'qlc':
        return 'klc' if data == 'kitti' else 'mlc'
    return 'xs'


def feat_path(form: str, data: str, seq: str, side: str, limit: int | None = None) -> Path:
    lim = f'_lim{limit}' if limit is not None else ''
    return CACHE / 'feat' / form / f'{data}_{seq}_{side}{lim}.npz'


class Writer:
    """Features of many local maps in one npz: per local map T_ground, key point count and extra fields."""

    def __init__(self):
        self.rows, self.kp, self.desc = [], [], []

    def add(self, frame, f: dict | None, **extra):
        if f is None:
            self.rows.append(dict(frame=int(frame), err=True, n=0, Tg=np.eye(4), **extra))
            return
        self.rows.append(dict(frame=int(frame), err=False, n=len(f['kp']), Tg=np.asarray(f['T_ground']),
                              n_orb=int(f['n_orb']), rows=int(f['shape'][0]), cols=int(f['shape'][1]), **extra))
        self.kp.append(np.asarray(f['kp'], np.float32))
        self.desc.append(np.asarray(f['desc'], np.uint8))

    def save(self, path: Path, **meta):
        keys = sorted({k for r in self.rows for k in r} - {'Tg'})
        out = {}
        for k in keys:
            vals = [r.get(k, -1) for r in self.rows]
            out[k] = np.asarray(vals)
        out['Tg'] = np.asarray([r['Tg'] for r in self.rows]).reshape(-1, 4, 4)
        out['kp'] = np.concatenate(self.kp) if self.kp else np.zeros((0, 2), np.float32)
        out['desc'] = np.concatenate(self.desc) if self.desc else np.zeros((0, 32), np.uint8)
        for k, v in meta.items():
            out[f'meta_{k}'] = np.asarray(v)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, **out)
        os.replace(tmp, path)


class Feats:
    """Read side of a feature file: get(frame) -> (T_ground, kp, desc) or None (error); also by row index."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}
        self.off = np.concatenate([[0], np.cumsum(self.z['n'])])
        self.row = {int(v): k for k, v in enumerate(self.z['frame'])}

    def __len__(self):
        return len(self.z['frame'])

    def at(self, k: int):
        if bool(self.z['err'][k]):
            return None
        s = slice(int(self.off[k]), int(self.off[k + 1]))
        return self.z['Tg'][k], self.z['kp'][s], self.z['desc'][s]

    def get(self, frame: int):
        return self.at(self.row[int(frame)])


# ---- query side -------------------------------------------------------------------------------------------------------
def cmd_qfeat(a):
    D = Dm.dataset(a.data)
    f = feat_path(a.form, a.data, a.seq, a.side)
    if f.exists():
        print(f'{f} exists', flush=True)
        return
    fr = qbase(D, a.seq)
    pi, pn = (int(v) for v in a.piece.split('/')) if a.piece else (0, 1)
    part = f.parent / f'{f.stem}.parts' / f'{pi:04d}of{pn:04d}.npz'
    if part.exists():
        print(f'{part} exists', flush=True)
        return
    fr = np.array_split(fr, pn)[pi]
    t0 = time.perf_counter()
    w = qfeat_native(a, D, fr) if a.form == 'native' else qfeat_same(a, D, fr)
    w.save(part, form=a.form, side=a.side, odometry=str(odometry_path(a.data, a.side, a.seq)))
    print(f'{part}: {len(fr)} local maps, {time.perf_counter() - t0:.0f} s', flush=True)


def odo_poses(data, side, seq):
    rel, done = SD.load_odometry(str(odometry_path(data, side, seq)))
    return SD.chain(rel), done


def qfeat_native(a, D, fr) -> Writer:
    """Sliding local map: every scan from LOCAL_M of travel before the first window to the last, placed with the
    odometry chain; the window of frame i holds the scans j <= i with travel(i) - travel(j) <= LOCAL_M; a missing
    odometry step empties it (as a lost track)."""
    m = mcb()
    P, done = odo_poses(a.data, a.side, a.seq)
    path = SD.path_length(P)
    w = Writer()
    want = set(int(i) for i in fr)
    f0, f1 = int(fr[0]), int(fr[-1])
    j0 = max(0, int(np.searchsorted(path, path[f0] - LOCAL_M, 'left')))
    sm = m.SlidingMap(RES)
    first = j0                          # oldest frame that may be in the window (after a reset: the reset frame)
    for j in range(j0, f1 + 1):
        t1 = time.perf_counter()
        if not done[j] and j > j0:
            sm = m.SlidingMap(RES)
            first = j
        sm.add(j, tf(clip(D.scan(a.seq, j)), P[j]))
        lo = max(first, int(np.searchsorted(path, path[j] - LOCAL_M, 'left')))
        sm.drop_before(lo)
        if j not in want:
            continue
        r = sm.describe(np.linalg.inv(P[j]), RES, DENS_THR)
        w.add(j, r, npts=int(r['n_points']), nframes=int(sm.num_frames()), secs=time.perf_counter() - t1)
    return w


def scan_points(D, seq, cache: dict, j: int) -> np.ndarray:
    if j not in cache:
        cache[j] = clip(D.scan(seq, j))
    return cache[j]


def qfeat_same(a, D, fr) -> Writer:
    m = mcb()
    sd = SD.SameData(a.data, a.seq, same_side(a.data, a.side))
    w = Writer()
    cache = {}
    for i in fr:
        t1 = time.perf_counter()
        lst = sorted(sd.scans(int(i)), key=lambda x: x[0])        # oldest first, the query scan last
        keep = {j for j, _ in lst}
        for j in [j for j in cache if j < min(keep)]:
            del cache[j]
        parts = [scan_points(D, a.seq, cache, j) if T is None else tf(scan_points(D, a.seq, cache, j), T)
                 for j, T in lst]
        cloud = m.voxel_cloud(parts, RES)
        r = m.describe(cloud, RES, DENS_THR)
        w.add(int(i), r, npts=int(len(cloud)), nframes=len(lst), secs=time.perf_counter() - t1)
    return w


def cmd_merge_feat(a):
    f = feat_path(a.form, a.data, a.seq, a.side)
    if f.exists():
        print(f'{f} exists', flush=True)
        return
    d = f.parent / f'{f.stem}.parts'
    ps = sorted(d.glob('*.npz'))
    pn = int(ps[0].stem.split('of')[1]) if ps else -1
    if len(ps) != pn:
        raise SystemExit(f'{d}: {len(ps)} of {pn} pieces')
    z = [dict(np.load(p)) for p in ps]
    out = {}
    for k in z[0]:
        if k.startswith('meta_'):
            out[k] = z[0][k]
        else:
            out[k] = np.concatenate([x[k] for x in z])
    tmp = f.with_suffix('.tmp.npz')
    np.savez(tmp, **out)
    os.replace(tmp, f)
    for p in ps:
        p.unlink()
    d.rmdir()
    print(f'{f}: {len(out["frame"])} local maps, {len(out["kp"])} key points', flush=True)


# ---- map side ---------------------------------------------------------------------------------------------------------
def cmd_mfeat(a):
    D = Dm.dataset(a.data)
    lim = a.limit if a.limit >= 0 else None
    f = feat_path(a.form, a.data, a.seq, 'map', lim)
    if f.exists():
        print(f'{f} exists', flush=True)
        return
    t0 = time.perf_counter()
    w = mfeat_native(D, a.seq, lim) if a.form == 'native' else mfeat_same(D, a.seq)
    w.save(f, form=a.form, side='map', poses='map poses of the protocol', limit=-1 if lim is None else lim)
    print(f'{f}: {len(w.rows)} local maps, {time.perf_counter() - t0:.0f} s', flush=True)


def mfeat_native(D, seq, limit) -> Writer:
    """The authors' pipeline (map_closures/pipeline.py, _run_pipeline) over the scans 0 .. limit-1 of the map drive with
    the map poses in place of KISS-ICP: integrate every scan into the voxel map in the frame of the current local map;
    after more than 100 m from the local map's origin (or at the last scan) describe it, keep the points within
    100 m of the current scan, and start the next local map at the current scan. Row 'frame' = the last scan of the
    local map; 'start' its first; 'pose' = T_world_localmap (the first local map: the world frame, as the pipeline's
    identity)."""
    from map_closures.voxel_map import VoxelMap
    m = mcb()
    P = D.poses(seq)
    n = D.n(seq) if limit is None else int(limit)
    vm = VoxelMap(voxel_size=RES, max_distance=MAX_RANGE)
    cur = np.eye(4)
    start = 0
    w = Writer()
    t1 = time.perf_counter()
    for j in range(n):
        f2m = np.linalg.inv(cur) @ P[j]
        vm.integrate_frame(clip(D.scan(seq, j)), f2m)
        if np.linalg.norm(f2m[:3, 3]) > MAX_RANGE or j == n - 1:
            cloud = vm.point_cloud()
            r = m.describe(cloud, RES, DENS_THR)
            w.add(j, r, start=start, pose=cur.ravel().tolist(), npts=int(len(cloud)), secs=time.perf_counter() - t1)
            vm.remove_far_away_points(f2m[:3, 3])
            keep = vm.point_cloud()
            vm.clear()
            vm.integrate_frame(keep, np.linalg.inv(P[j]) @ cur)
            cur = P[j].copy()
            start = j
            t1 = time.perf_counter()
    return w


def mfeat_same(D, seq) -> Writer:
    m = mcb()
    sd = SD.SameData(D.name, seq, 'map')
    P = D.poses(seq)
    w = Writer()
    cache = {}
    for e in sd.entries():
        t1 = time.perf_counter()
        lst = sorted(sd.scans(int(e)), key=lambda x: x[0])
        keep = {j for j, _ in lst}
        for j in [j for j in cache if j < min(keep)]:
            del cache[j]
        parts = [scan_points(D, seq, cache, j) if T is None else tf(scan_points(D, seq, cache, j), T) for j, T in lst]
        cloud = m.voxel_cloud(parts, RES)
        r = m.describe(cloud, RES, DENS_THR)
        w.add(int(e), r, start=int(lst[0][0]), pose=P[int(e)].ravel().tolist(), npts=int(len(cloud)),
              secs=time.perf_counter() - t1)
    return w


class MapDB:
    """Database of the map local maps in map order (the authors' matchAndAdd), grown up to the allowed count."""

    def __init__(self, path: Path):
        self.F = Feats(path)
        self.db = mcb().Database(HAMMING, RES)
        self.added = 0
        z = self.F.z
        self.frame = z['frame'].astype(int)              # last scan of each local map (native) / the entry (same)
        self.pose = z['pose'].reshape(-1, 4, 4)          # T_world_localmap
        self.t_add = 0.0

    def grow(self, n: int):
        t0 = time.perf_counter()
        while self.added < n:
            r = self.F.at(self.added)
            if r is not None and len(r[1]):
                self.db.add(self.added, r[0], r[1], r[2])
            self.added += 1
        self.t_add += time.perf_counter() - t0

    def allowed(self, limit: int) -> int:
        """Local maps whose scans all lie below the frame limit (native: last scan < limit; same: entry < limit)."""
        return int(np.searchsorted(self.frame, limit, 'left'))


# ---- query runs -------------------------------------------------------------------------------------------------------
def method(a) -> str:
    return METHOD[a.form]


def spec(a):
    """(output file, query data set, query frames, map data set, map sequence, frame limit rule, row kind, query side,
    map limit of the native map file)."""
    D = Dm.dataset('kitti' if a.task in ('kgl', 'klc') else 'mulran' if a.task == 'mlc' else a.data)
    if a.task == 'kgl':
        mseq = a.seq if a.kind == 'own' else K.CONTROL[a.seq] if a.kind == 'control' else K.NEG_MAP
        out = K.OUT / 'runs' / method(a) / f'{a.seq}_{a.kind}{a.tag}.jsonl'
        lim = int(K.split(mseq))
        return out, D, K.query_frames(a.seq), 'kitti', mseq, (lambda i: lim), 'kgl', 'qlc', lim
    if a.task == 'klc':
        mseq = a.seq if a.kind == 'lc' else D.CONTROL[a.seq]
        out = L.out_root('kitti') / 'runs' / method(a) / f'{a.seq}_{a.kind}_main.jsonl'
        q = np.arange(D.n(a.seq)) if a.kind == 'lc' else np.arange(0, D.n(a.seq), 10)
        nm = D.n(mseq)
        rule = (lambda i: max(0, int(i) - L.EXCL['main'])) if a.kind == 'lc' else (lambda i: nm)
        return out, D, q, 'kitti', mseq, rule, 'lc', 'qlc', None
    if a.task == 'mlc':
        out = L.out_root('mulran') / 'runs' / method(a) / f'{a.seq}_lc_main.jsonl'
        t = D.times(a.seq)
        return (out, D, D.sampled(a.seq), 'mulran', a.seq,
                (lambda i: int(np.searchsorted(t, t[i] - L.EXCL_S, 'left'))), 'lc', 'qlc', None)
    if a.task == 'xs':
        kind = 'control' if a.kind == 'control' else 'own'
        if kind == 'control':
            mdata, mseq = X.control_map(D, a.seq)
        else:
            mdata, mseq = a.data, a.map or D.MAP
        out = X.out_root(a.data) / 'runs' / method(a) / f'{a.seq}_{kind}{a.tag}.jsonl'
        q = D.sampled(a.seq)
        if kind == 'control':
            q = q[::10]
        elif a.qstride > 1:
            q = q[::a.qstride]
        nm = Dm.dataset(mdata).n(mseq)
        return out, D, q, mdata, mseq, (lambda i: nm), 'xs', 'qxs', None
    raise ValueError(a.task)


def make_row(kindrow, a, D, mdata, mseq, frame, r, wall, n, t_load):
    r['odo'] = L._ODO['name']              # odometry of the row (None: no window, no odometry read)
    r = dict(r)
    if kindrow == 'kgl':
        T = r.pop('T', None)
        cand = r.pop('cand', [])
        return dict(method=method(a), seq=a.seq, kind=a.kind, map=mseq, frame=int(frame), status=r.pop('status', 'ok'),
                    est=None if T is None else [float(v) for v in np.asarray(T).ravel()], cand=cand[:N_CAND_KGL],
                    wall_s=wall, map_load_s=t_load, **r)
    r.pop('status', None)
    if kindrow == 'lc':
        ns = SimpleNamespace(method=method(a), data=D.name, seq=a.seq, kind=a.kind if a.task == 'klc' else 'lc',
                             rule='main')
        return L._row(ns, mseq, int(frame), r, wall, n_map=int(n))
    ns = SimpleNamespace(method=method(a), data=a.data)
    kind = 'control' if a.kind == 'control' else 'own'
    return X.Row(ns, a.seq, mdata, mseq, kind)(frame, r, wall, map_load_s=t_load)


def map_frames_of(mdata: str, mseq: str) -> np.ndarray:
    """Map scans for the place-only answer (cand): KITTI every frame, MulRan and NCLT one per 1 m (the entries of the
    stored baselines)."""
    DM = Dm.dataset(mdata)
    return qbase(DM, mseq)


def answer(o: dict, mdb: MapDB, PM: np.ndarray, mfr: np.ndarray, limit: int) -> dict:
    """Best closure -> row fields. est = T_world_q = T_world_ref inv(T_q<-ref) (query local map in the query scan
    frame); cand = the map scan (below the limit) nearest to the answer's position (place-only answer)."""
    if len(o['ids']) == 0:
        return dict(T=None, cand=[], score=None, second=None, n_cand=0)
    k = int(o['ids'][0])
    T = mdb.pose[k] @ np.linalg.inv(o['poses'][0])
    nlim = int(np.searchsorted(mfr, limit, 'left'))
    cand = []
    if nlim > 0:
        d = np.linalg.norm(PM[:nlim, :3, 3] - T[:3, 3][None, :], axis=1)
        cand = [int(mfr[int(np.argmin(d))])]
    return dict(T=T, cand=cand, score=int(o['inliers'][0]),
                second=int(o['inliers'][1]) if len(o['inliers']) > 1 else 0, ref=k, ref_frame=int(mdb.frame[k]),
                matches=int(o['matches'][0]), n_cand=int(len(o['ids'])))


def cmd_run(a):
    out, D, q, mdata, mseq, nrule, kindrow, side, mlim = spec(a)
    if a.root:
        out = OWN / a.root / out.relative_to(WORK)
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    t0 = time.perf_counter()
    mlim = mlim if a.form == 'native' else None
    mdb = MapDB(feat_path(a.form, mdata, mseq, 'map', mlim))
    QF = Feats(feat_path(a.form, D.name, a.seq, side))
    mfr = map_frames_of(mdata, mseq)
    PM = Dm.dataset(mdata).poses(mseq)[mfr]
    t_load = time.perf_counter() - t0
    load0 = os.getloadavg()
    rows, t_run = [], time.perf_counter()
    for k, i in enumerate(np.asarray(q)):
        lim = int(nrule(int(i)))
        n = mdb.allowed(lim)
        mdb.grow(n)
        t1 = time.perf_counter()
        qsecs = None
        try:
            qf = QF.get(int(i))
            if qf is None:
                raise KeyError('no odometry for the window')
            qsecs = float(QF.z['secs'][QF.row[int(i)]])
            o = mdb.db.query(qf[0], qf[1], qf[2], n)
            r = answer(o, mdb, PM, mfr, lim)
            r['n_kp'] = int(len(qf[1]))
            r['status'] = 'ok'
        except Exception as e:                                          # recorded per query
            r = dict(T=None, cand=[], score=None, status='error', error=f'{type(e).__name__}: {e}'[-300:])
        wall = time.perf_counter() - t1
        r['feat_s'] = qsecs
        r['match_s'] = wall
        rows.append(make_row(kindrow, a, D, mdata, mseq, i, r, wall + (qsecs or 0.0), n, t_load))
        if (k + 1) % 2000 == 0:
            print(f'{k + 1} / {len(q)} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
    meta = dict(load_start=load0, load_end=os.getloadavg(), queries=len(rows), run_s=time.perf_counter() - t_run,
                form=a.form, map=f'{mdata}/{mseq}', map_local_maps=len(mdb.F), db_add_s=mdb.t_add,
                map_file=str(feat_path(a.form, mdata, mseq, 'map', mlim)),
                query_file=str(feat_path(a.form, D.name, a.seq, side)),
                odometry=str(odometry_path(D.name, side, a.seq)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, default=L._js) + '\n')
    out.with_suffix('.meta.json').write_text(json.dumps(meta))
    acc = sum(r['est'] is not None and (r.get('score') or 0) > INLIERS_A for r in rows)
    print(f'{out.name}: {len(rows)} queries, {sum(r["est"] is not None for r in rows)} candidates, {acc} above '
          f'{INLIERS_A} inliers, median {1e3 * np.median([r["wall_s"] for r in rows]):.1f} ms', flush=True)


# ---- job plans -------------------------------------------------------------------------------------------------------
def run_list(phase: str) -> list[str]:
    kit, mul, ncl = Dm.dataset('kitti'), Dm.dataset('mulran'), Dm.dataset('nclt')
    r = []
    if phase == 'smoke':
        return ['--task kgl --seq 07 --kind own']
    if phase == 'dev':
        for s in K.DEV:
            r += [f'--task kgl --seq {s} --kind own', f'--task kgl --seq {s} --kind control']
        r += [f'--task kgl --seq {s} --kind neg' for s in K.NEG]
        r += [f'--task klc --seq {s} --kind lc' for s in kit.DEV + kit.NEG]
        r += [f'--task klc --seq {s} --kind control' for s in kit.DEV]
        r += [f'--task xs --data mulran --map {m} --seq {s}' for m, s in mul.XS_DEV]
        r += [f'--task mlc --seq {s}' for s in mul.LC_DEV]
        r += [f'--task xs --data mulran --seq {s} --kind control' for s in mul.LC_DEV]
        for s in ncl.DEV:
            r += [f'--task xs --data nclt --seq {s}', f'--task xs --data nclt --seq {s} --kind control']
        return r
    if phase == 'test':
        for s in K.TEST:
            r += [f'--task kgl --seq {s} --kind own', f'--task kgl --seq {s} --kind control']
        for s in kit.TEST:
            r += [f'--task klc --seq {s} --kind lc', f'--task klc --seq {s} --kind control']
        r += [f'--task mlc --seq {s}' for s in mul.LC_TEST]
        r += [f'--task xs --data mulran --map {m} --seq {s}' for m, s in mul.XS_TEST]
        r += [f'--task xs --data mulran --seq {s} --kind control'
              for s in ('KAIST01', 'KAIST02', 'KAIST03', 'DCC02', 'DCC03', 'Riverside02')]
        for s in ncl.TEST:
            r += [f'--task xs --data nclt --seq {s}', f'--task xs --data nclt --seq {s} --kind control']
        r += ['--task xs --data mulran --map Sejong01 --seq Sejong02',
              '--task xs --data mulran --seq Sejong02 --kind control',
              '--task xs --data mulran --map Sejong01 --seq DCC02 --tag _ctlSejong01 --qstride 10']
        return r
    if phase == 'heldout':                     # HeLiPR held-out test (docs/proof/heldout_protocol.md 3, 6.2)
        return ['--task xs --data helipr --map Town01 --seq Town02',
                '--task xs --data helipr --seq Town02 --kind control',
                '--task xs --data helipr --map Town01 --seq DCC02 --tag _ctlTown01 --qstride 10']
    raise ValueError(phase)


def set_of(args: str) -> str:
    """Test set of a run line: kgl, klc, mlc (with its control runs), mxs, nclt, sejong."""
    t = args.split()
    task = t[t.index('--task') + 1]
    if task != 'xs':
        return task
    if 'nclt' in t:
        return 'nclt'
    if 'Sejong' in args:
        return 'sejong'
    seq = t[t.index('--seq') + 1]
    return 'mlc' if ('control' in t and seq not in ('DCC02', 'Riverside02')) else 'mxs'


def plan_jobs(a) -> list[str]:
    """Stages: Q query-feature pieces, M map features, G merges, R runs. A stage starts when the one before is done
    (chain.sh). --sets limits the runs to some test sets (kgl,klc,mlc,mxs,nclt,sejong)."""
    runs = run_list(a.phase)
    if a.sets:
        runs = [r for r in runs if set_of(r) in a.sets.split(',')]
    qsides, maps, rjobs = [], [], []
    for args in runs:
        b = parser().parse_args(['run'] + args.split() + [f'--form={a.form}'])
        if b.task == 'klc' and b.kind == 'own':
            b.kind = 'lc'
        _, D, q, mdata, mseq, _, _, side, mlim = spec(b)
        key = (D.name, b.seq, side)
        if key not in qsides:
            qsides.append(key)
        mk = (mdata, mseq, mlim if a.form == 'native' else None)
        if mk not in maps:
            maps.append(mk)
        rjobs.append(f'R run {args} --form {a.form}')
    qj, gj = [], []
    for data, seq, side in qsides:
        if feat_path(a.form, data, seq, side).exists():
            continue
        nw = len(qbase(Dm.dataset(data), seq))
        pn = max(1, -(-nw // PIECE))
        qj += [f'Q qfeat --data {data} --seq {seq} --side {side} --form {a.form} --piece {i}/{pn}' for i in range(pn)]
        gj.append(f'G merge-feat --data {data} --seq {seq} --side {side} --form {a.form}')
    mj = [f'M mfeat --data {d} --seq {s} --form {a.form}' + (f' --limit {lim}' if lim is not None else '')
          for d, s, lim in maps if not feat_path(a.form, d, s, 'map', lim).exists()]
    if a.phase == 'heldout':                   # held-out test: every job reads the chosen odometry (red-team finding 6)
        if not a.odo:
            raise SystemExit('phase heldout: pass --odo A (the feature and run jobs read the repair-A odometry)')
        return [f'{j} --odo {a.odo}' for j in mj + qj + gj + rjobs]
    return mj + qj + gj + rjobs


def cmd_plan(a):
    for j in plan_jobs(a):
        print(j)


# ---- full chain per query (run time) ---------------------------------------------------------------------------------
TIME_SETS = {    # the development sets of docs/runtime_cuda.md section 10.5 (as SegMap and UniLGL)
    'kitti': dict(data='kitti', qseq='13', mseq='13', side='qlc', task='kgl'),
    'nclt': dict(data='nclt', qseq='2012-05-26', mseq='2012-01-15', side='qxs', task='xs'),
    'mulran': dict(data='mulran', qseq='Riverside03', mseq='Riverside01', side='qxs', task='xs'),
}


def cmd_time(a):
    """Full chain per query from the raw scans in host memory (and the stored odometry steps) to the answer.
    native: what one new scan costs: range filter, placing it in the sliding local map and dropping the oldest scans,
    the local map's points, ground alignment, density image, ORB, pruning, tree match, RANSAC, pose.
    same: range filter of the 7 scans, joining, voxel map, then the same steps. One warm-up and ``reps`` timed runs per
    query, the median per query. Reading the scans from disk is not timed; the map database is built before."""
    m = mcb()
    s = TIME_SETS[a.set]
    D = Dm.dataset(s['data'])
    if s['data'] == 'kitti':
        q = K.query_frames(s['qseq'])
        lim = int(K.split(s['mseq']))
    else:
        q = D.sampled(s['qseq'])
        lim = D.n(s['mseq'])
    q = np.sort(q[np.linspace(0, len(q) - 1, min(a.n, len(q))).astype(int)])
    mlim = lim if (a.form == 'native' and s['data'] == 'kitti') else None
    mdb = MapDB(feat_path(a.form, s['data'], s['mseq'], 'map', mlim))
    n = mdb.allowed(lim)
    mdb.grow(n)
    rows = []
    if a.form == 'native':
        P, done = odo_poses(s['data'], s['side'], s['qseq'])
        path = SD.path_length(P)
    else:
        sd = SD.SameData(s['data'], s['qseq'], same_side(s['data'], s['side']))
    for i in q:
        i = int(i)
        if a.form == 'native':
            lo = int(np.searchsorted(path, path[i] - LOCAL_M, 'left'))
            raw = {j: D.scan(s['qseq'], j) for j in range(lo, i + 1)}
            sm = m.SlidingMap(RES)
            for j in range(lo, i):
                sm.add(j, tf(clip(raw[j]), P[j]))
        else:
            lst = sorted(sd.scans(i), key=lambda x: x[0])
            raw = {j: D.scan(s['qseq'], j) for j, _ in lst}
        ts = []
        for rep in range(a.reps + 1):
            if a.form == 'native':
                sm2 = sm if rep == 0 else sm2_copy(m, raw, P, lo, i)
                t0 = time.perf_counter()
                sm2.add(i, tf(clip(raw[i]), P[i]))
                sm2.drop_before(lo)
                t1 = time.perf_counter()
                r = sm2.describe(np.linalg.inv(P[i]), RES, DENS_THR)
            else:
                t0 = time.perf_counter()
                parts = [clip(raw[j]) if T is None else tf(clip(raw[j]), T) for j, T in lst]
                cloud = m.voxel_cloud(parts, RES)
                t1 = time.perf_counter()
                r = m.describe(cloud, RES, DENS_THR)
            t2 = time.perf_counter()
            o = mdb.db.query(r['T_ground'], r['kp'], r['desc'], n)
            t3 = time.perf_counter()
            if rep or not a.reps:
                ts.append(dict(local_map=t1 - t0, describe=t2 - t1, match=t3 - t2, total=t3 - t0))
        rows.append(dict(frame=i, score=int(o['inliers'][0]) if len(o['ids']) else None, n_kp=int(len(r['kp'])),
                         t={k: float(np.median([x[k] for x in ts])) for k in ts[0]}))
    path_out = OWN / 'runtime' / f'{a.set}_{a.form}.jsonl'
    path_out.parent.mkdir(parents=True, exist_ok=True)
    with open(path_out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    st = {k: (round(1e3 * float(np.median([r['t'][k] for r in rows])), 2),
              round(1e3 * float(np.quantile([r['t'][k] for r in rows], .9)), 2)) for k in rows[0]['t']}
    meta = dict(set=a.set, form=a.form, queries=len(rows), reps=a.reps, map_local_maps=n, load=os.getloadavg(),
                ms_median_p90=st, threads=1)
    path_out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


def sm2_copy(m, raw, P, lo, i):
    """A fresh sliding map holding the scans lo .. i-1 (the state before the query scan), for a repeated timing."""
    sm = m.SlidingMap(RES)
    for j in range(lo, i):
        sm.add(j, tf(clip(raw[j]), P[j]))
    return sm


def cmd_size(a):
    """Stored map per km of map path: per local map the ground alignment (16 float64) and per kept key point its image
    position (2 float32) and ORB descriptor (32 bytes), as the authors' database file holds them (HBST tree: descriptor
    and key point per matchable)."""
    out = {}
    for name, s in TIME_SETS.items():
        D = Dm.dataset(s['data'])
        lim = int(K.split(s['mseq'])) if s['data'] == 'kitti' else D.n(s['mseq'])
        mlim = lim if (a.form == 'native' and s['data'] == 'kitti') else None
        F = Feats(feat_path(a.form, s['data'], s['mseq'], 'map', mlim))
        n = int(np.searchsorted(F.z['frame'], lim, 'left'))
        P = D.poses(s['mseq'])[:lim]
        km = float(np.sum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))) / 1e3
        nkp = int(F.off[n])
        byts = n * 16 * 8 + nkp * (2 * 4 + 32)
        out[name] = dict(map=f"{s['data']}/{s['mseq']}", local_maps=n, map_km=round(km, 3), keypoints=nkp,
                         keypoints_per_local_map=round(nkp / max(n, 1), 1), mb_per_km=round(byts / km / 1e6, 3))
        print(name, out[name], flush=True)
    f = OWN / f'map_size_{a.form}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['qfeat', 'mfeat', 'merge-feat', 'run', 'plan', 'time', 'size'])
    ap.add_argument('--task', default='')
    ap.add_argument('--odo', choices=['stored', 'A'], default=None, help='odometry of the window forms (explicit)')
    ap.add_argument('--data', default='kitti')
    ap.add_argument('--seq', default='')
    ap.add_argument('--side', default='qlc', choices=('qlc', 'qxs', 'map'))
    ap.add_argument('--piece', default='')
    ap.add_argument('--limit', type=int, default=-1)
    ap.add_argument('--kind', default='own')
    ap.add_argument('--map', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--qstride', type=int, default=1)
    ap.add_argument('--phase', default='dev')
    ap.add_argument('--set', default='kitti')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--root', default='', help='outputs under data/work/demos/mapclosures/<root> (checks)')
    ap.add_argument('--form', default='native', choices=('native', 'same'))
    ap.add_argument('--sets', default='', help='plan: only the runs of these test sets')
    return ap


def main():
    a = parser().parse_args()
    if a.odo:
        L.select_odo(a.odo)
    if a.cmd == 'run' and a.task == 'klc' and a.kind == 'own':
        a.kind = 'lc'
    {'qfeat': cmd_qfeat, 'mfeat': cmd_mfeat, 'merge-feat': cmd_merge_feat, 'run': cmd_run, 'plan': cmd_plan,
     'time': cmd_time, 'size': cmd_size}[a.cmd](a)


if __name__ == '__main__':
    main()
