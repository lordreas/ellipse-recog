"""Loop closure (docs/lidar_benchmarks.md part A, section A.1): every scan queries the earlier scans of its walk.

  lc.py run --data kitti --seq S --method M [--kind lc|control] [--rule main|paper] [--frontend cpu|cuda]

Methods: ours (block-causal map), sc, bevplace, egonn (a table of every frame; the query sees the frames
j < i - E), std, btc (key frames of 10 scans, online runner). kind ``control``: every 10th frame (STD / BTC: every key
frame) against the whole map of ``CONTROL[seq]``. Rules: main (E = 100 frames; STD / BTC 10 key frames), paper (Scan
Context 50 frames; STD / BTC 50 key frames). Ground truth: map builders only (map poses of ours, the pose of a map entry
of the baselines). Output: OUT/<data>_lc/runs/<method>/<seq>_<kind>_<rule>.jsonl (+ .meta.json).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
import data as Dm  # noqa: E402

EXCL = {'main': 100, 'paper': 50}             # frames (Scan Context paper: 50); STD / BTC: key frames 10 / 50
EXCL_KF = {'main': 10, 'paper': 50}
EXCL_S = 90.0                                  # MulRan (LoGG3D-Net): the last 90 s excluded
BLOCK = 100                                    # ours: map rebuilt every 100 frames
SUB = 10                                       # STD / BTC: scans per key frame
N_CAND = 5
NATIVE = Dm.OUT / 'native'                     # runners with the online mode (scripts/native/build_online.sh)
CONFIG = Dm.REPO / 'configs' / 'boreas' / 'kernels_gs.toml'


def out_root(data: str) -> Path:
    return Dm.OUT / f'{data}_lc'


def _frame(uid, p):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame(uid, np.asarray(p, np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))


class Lazy:
    def __init__(self, D, seq, frames):
        self.D, self.seq, self.frames = D, seq, frames

    def __len__(self):
        return len(self.frames)

    def __iter__(self):
        for i in self.frames:
            yield self.D.scan(self.seq, int(i))


# ---- table methods: Scan Context, BEVPlace++, EgoNN ---------------------------------------------------------------
class Table:
    """The adapter of scripts/spires_baselines/run.py with a table of every frame of the map sequence; ``query(p, n)``
    searches the first n entries only (the frames j < i - E)."""

    def __init__(self, name):
        import run
        self.a = run.make(name)
        self.name = name

    def ensure(self, D, root, mseq):
        return self.ensure_entries(D, root / 'desc' / self.name / mseq, mseq, np.arange(D.n(mseq)))

    def ensure_entries(self, D, wd, mseq, frames):
        """The table of the frames ``frames`` of ``mseq`` in ``wd`` (built once), loaded with their poses."""
        if not (wd / '.built').exists():
            wd.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            self.a.build(Lazy(D, mseq, frames), wd)
            t = time.perf_counter() - t0
            size = sum(f.stat().st_size for f in wd.rglob('*') if f.is_file())
            (wd / 'cost.json').write_text(json.dumps(dict(entries=len(frames), build_s=t, bytes=size,
                                                          load=os.getloadavg())))
            (wd / '.built').write_text('ok')
            print(f'table {self.name} {mseq}: {len(frames)} entries, {t:.0f} s', flush=True)
        self.a.load(wd, D.poses(mseq)[frames])
        if self.name == 'sc':
            from ellipse_recog.methods.scan_context import ring_key
            self.rk = np.stack([ring_key(s) for s in self.a.sc])
        return frames

    def query(self, p, n):
        if n <= 0:
            return dict(T=None, score=None, cand=[])
        return {'sc': self._sc, 'bevplace': self._bev, 'egonn': self._egonn}[self.name.split('_')[0]](p, n)

    def _sc(self, p, n):          # SC.query of run.py on the first n entries (exact nearest ring keys)
        from ellipse_recog.geometry import rot_z
        from ellipse_recog.methods.scan_context import ring_key, sc_distance, scan_context
        a = self.a
        t0 = time.perf_counter()
        q = scan_context(np.asarray(p, np.float64))
        t1 = time.perf_counter()
        d = np.linalg.norm(self.rk[:n] - ring_key(q), axis=1)
        k = min(a.top_k, n)
        cand = np.argpartition(d, k - 1)[:k] if n > k else np.arange(n)
        cand = cand[np.argsort(d[cand], kind='stable')]
        t2 = time.perf_counter()
        res = sorted((sc_distance(q, a.sc[c]) + (int(c),)) for c in cand)
        t3 = time.perf_counter()
        dist, s, c = res[0]
        T = a.poses[c].copy()
        T[:3, :3] = T[:3, :3] @ rot_z(s * 2 * np.pi / a.sc.shape[2])
        return dict(cand=[r[2] for r in res], T=T, score=1.0 - dist, t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)

    def _bev(self, p, n):         # BEVPlace.localize (methods/bevplace.py) with the similarities of entries >= n masked
        import torch
        from ellipse_recog.methods.bevplace import describe, rigid_ransac
        m = self.a.m
        P = m.params
        t0 = time.perf_counter()
        img, kp = m._front(_frame('q', p))
        g, local = describe([img], P['weights'])
        k = torch.from_numpy(kp).cuda()
        dq = local[0][:, k[:, 0], k[:, 1]].T.contiguous()
        xq = torch.from_numpy(m._metric(kp)).cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        sims = m.G[:n] @ g[0]
        order = torch.argsort(sims, descending=True)[:max(P['log_top'], P['top_k'])].cpu().numpy()
        t2 = time.perf_counter()
        gen = torch.Generator(device='cuda').manual_seed(P['seed'])
        best = (0, None, -1)
        for c in order[:P['top_k']]:
            a, b = m.off[c], m.off[c + 1]
            if len(kp) < 2 or b - a < 1:
                continue
            nn = torch.argmax(dq @ m.desc[a:b].float().T, dim=1)
            R, t, cnt = rigid_ransac(xq, m.xy[a:b][nn], P['ransac_iters'], P['ransac_thr'], gen)
            if cnt > best[0] and cnt >= 2:
                best = (cnt, (R.cpu().numpy().astype(np.float64), t.cpu().numpy().astype(np.float64)), int(c))
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        cnt, Rt, c = best
        T = None
        if Rt is not None:
            T_kq = np.eye(4)
            T_kq[:2, :2], T_kq[:2, 3] = Rt
            T = m.poses[c] @ T_kq
        return dict(cand=[int(x) for x in order[:N_CAND]], T=T, score=float(cnt) if T is not None else None,
                    t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)

    def _egonn(self, p, n):       # EgoNN.query of egonn_adapter.py on the first n entries
        from egonn_adapter import ransac
        a = self.a
        t0 = time.perf_counter()
        g, k, d = a._embed(p)
        t1 = time.perf_counter()
        dist = np.linalg.norm(a.G[:n] - g, axis=1)
        order = np.argsort(dist)[:N_CAND]
        t2 = time.perf_counter()
        c = int(order[0])
        lo, hi = a.off[c], a.off[c + 1]
        r = ransac(d, a.desc[lo:hi], k, a.kp[lo:hi])
        cnt = len(r.correspondence_set)
        t3 = time.perf_counter()
        T = a.poses[c] @ np.asarray(r.transformation) if cnt >= 3 else None
        return dict(cand=[int(x) for x in order], T=T, score=float(cnt) if T is not None else None,
                    t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)

    def close(self):
        if hasattr(self.a, 'close'):
            self.a.close()


def run_table(a, D, root):
    m = Table(a.method)
    if a.data != 'kitti':                    # MulRan: entries = queries = one frame per 1 m; the last 90 s excluded
        entries = D.sampled(a.seq)
        m.ensure_entries(D, root / 'desc' / a.method / a.seq, a.seq, entries)
        t = D.times(a.seq)
        te = t[entries]
        rows = []
        for i in entries:
            n = int(np.searchsorted(te, t[i] - EXCL_S, 'left'))
            p = D.scan(a.seq, int(i))
            t1 = time.perf_counter()
            r = m.query(p, n)
            wall = time.perf_counter() - t1
            r['cand'] = [int(entries[c]) for c in (r.get('cand') or [])]
            rows.append(_row(a, a.seq, int(i), r, wall, n_map=n))
        m.close()
        return rows
    mseq = a.seq if a.kind == 'lc' else D.CONTROL[a.seq]
    entries = m.ensure(D, root, mseq)
    E = EXCL[a.rule]
    q = np.arange(D.n(a.seq)) if a.kind == 'lc' else np.arange(0, D.n(a.seq), 10)
    rows = []
    for i in q:
        n = max(0, int(i) - E) if a.kind == 'lc' else len(entries)
        p = D.scan(a.seq, int(i))
        t1 = time.perf_counter()
        r = m.query(p, n)
        wall = time.perf_counter() - t1
        rows.append(_row(a, mseq, int(i), r, wall, n_map=n))
    m.close()
    return rows


def _row(a, mseq, frame, r, wall, **extra):
    T = r.pop('T', None)
    cand = r.pop('cand', None) or []
    return dict(method=a.method, data=a.data, seq=a.seq, map=mseq, kind=a.kind, rule=a.rule, frame=frame, odo=_ODO['name'],
                est=None if T is None else [float(v) for v in np.asarray(T).ravel()], cand=[int(c) for c in cand[:N_CAND]],
                wall_s=wall, **extra, **r)


# ---- initial guess of the scan-to-scan odometry (repair A, docs/odo_fix.md) --------------------------------------
def scale_motion(T, k):
    """Motion T scaled by k: rotation vector and translation times k. k == 1 returns T unchanged (bit for bit)."""
    T = np.asarray(T, np.float64)
    if k == 1.0:
        return T.copy()
    from scipy.spatial.transform import Rotation
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(T[:3, :3]).as_rotvec() * k).as_matrix()
    out[:3, 3] = T[:3, 3] * k
    return out


class StepGuess:
    """Initial guess of each GICP step of the scan-to-scan odometry. Repair A (docs/odo_fix.md section 4, frozen in
    data/work/demos/odo_fix/choice.json): the last step with a time step above zero, scaled by the ratio of the
    reference-time steps (this step / that step). ``times``: reference time of every scan in s (the time to which the
    loader moves the scan points; sensor data, no ground truth). ``times=None``: the previous step as it is (the
    guess before 2026-12-25). Call ``reset`` where the chain of scans is broken."""

    def __init__(self, times=None):
        self.t = None if times is None else np.asarray(times, np.float64)
        self.last = None

    def reset(self):
        self.last = None

    def guess(self, j):
        if self.last is None:
            return np.eye(4)
        if self.t is None:
            return self.last[0]
        return scale_motion(self.last[0], (self.t[j] - self.t[j - 1]) / self.last[1])

    def update(self, j, T):
        if self.t is None:
            self.last = (T, 1.0)
            return
        dt = self.t[j] - self.t[j - 1]
        if dt > 1e-3:
            self.last = (T, dt)


def ref_times(D, seq):
    """Reference time of every scan of ``seq`` (s): ``D.ref_times(seq)``. No fall-back to another time
    (docs/proof/design_changes_review.md finding 6): a loader states its reference time itself. KITTI, MulRan and
    NCLT (data.py): the scan time (``ref_times = times``; the points are not moved). Boreas: ``boreas_ref_times``."""
    f = getattr(D, 'ref_times', None)
    if f is None:
        raise ValueError(f'{type(D).__name__} states no reference time (method ref_times); repair A needs it')
    return np.asarray(f(seq), np.float64)


def boreas_ref_times(S, lidar_stamps):
    """Boreas: reference time (s) of the scans with these LiDAR stamps = the stamp of the paired camera image, to
    which Sequence.deskewed_scan moves the points. The camera stamps are read from applanix/camera_poses.csv (only
    its stamp column, equal to the image file names; no pose). Raises for a stamp that is not in the LiDAR table or
    has no paired image."""
    st = np.asarray(lidar_stamps)
    idx = np.searchsorted(S.lidar.stamps, st)
    ok = (idx < len(S.lidar.stamps)) & (S.lidar.stamps[np.minimum(idx, len(S.lidar.stamps) - 1)] == st)
    if not ok.all():
        raise ValueError(f'boreas_ref_times: {int((~ok).sum())} stamps not in the LiDAR table')
    pr = np.asarray(S.pairing)[idx]
    if (pr < 0).any():
        raise ValueError(f'boreas_ref_times: {int((pr < 0).sum())} scans without a paired image')
    return S.camera.stamps[pr] * 1e-6


# ---- the scan-to-scan GICP odometry: one implementation for every caller -----------------------------------------
# Repair A (frozen 2026-12-24, data/work/demos/odo_fix/choice.json) is defined by the 65 stored A files of the Road
# Trip (scripts/odo_fix/odo.py, rt_night.py odo): each scan preprocessed once (0.25 m voxels, covariances from 20
# neighbours), GICP with at most 1.0 m correspondences and 30 iterations, guess = StepGuess on the reference times.
# The odometry before 2026-12-25 (repair=False, files rel.*) used the array call of small_gicp (10 neighbours) and
# the previous step as guess; kept so that the stored files can be reproduced (docs/proof/design_changes_review.md
# finding 4).
ODO_DS, ODO_NEIGHBORS, ODO_MAXC, ODO_ITERS = 0.25, 20, 1.0, 30


def odo_prep(p, threads=4, repair=True):
    """One scan for the odometry: (cloud, tree) of small_gicp (repair A), or (points, None) for the old array call."""
    import small_gicp
    p = np.asarray(p, np.float64)
    if not repair:
        return p, None
    return small_gicp.preprocess_points(p, ODO_DS, num_neighbors=ODO_NEIGHBORS, num_threads=threads)


def odo_align(cur, prev, guess, threads=4, repair=True, full=False):
    """T_{cur <- prev} by GICP from ``guess``; cur, prev from odo_prep. full: also the small_gicp result."""
    import small_gicp
    if repair:
        r = small_gicp.align(cur[0], prev[0], cur[1], guess, registration_type='GICP',
                             max_correspondence_distance=ODO_MAXC, num_threads=threads, max_iterations=ODO_ITERS)
    else:
        r = small_gicp.align(cur[0], prev[0], guess, registration_type='GICP', downsampling_resolution=ODO_DS,
                             max_correspondence_distance=ODO_MAXC, num_threads=threads, max_iterations=ODO_ITERS)
    T = np.asarray(r.T_target_source)
    return (T, r) if full else T


def odo_chain(scan, js, rel, times=None, threads=4, repair=True, resume=False, on_step=None):
    """Scan-to-scan odometry rel[j] = T_{j <- j-1} for every j of ``js`` (ascending); ``scan(j)``: points of scan j.
    The guess restarts at identity where ``js`` has a gap. ``resume``: the guess state is taken from rel[1 : js[0]]
    (a chain continued from a checkpoint). ``on_step(j)`` after each step (checkpoints). times: reference times of
    all scans (repair A); None with repair=False. Returns rel."""
    g = StepGuess(times if repair else None)
    prev_j, prev = -2, None
    for j in js:
        j = int(j)
        if prev_j != j - 1:
            prev = odo_prep(scan(j - 1), threads, repair)
            g.reset()
            if resume and prev_j == -2:
                for k in range(1, j):
                    g.update(k, rel[k])
        cur = odo_prep(scan(j), threads, repair)
        rel[j] = odo_align(cur, prev, g.guess(j), threads, repair)
        g.update(j, rel[j])
        prev, prev_j = cur, j
        if on_step is not None:
            on_step(j)
    return rel


# The odometry that the accumulated rows of ours and the "same data in" baselines read (review finding 3): chosen
# explicitly per run (command-line --odo stored|A, lc.select_odo), written into each row; never a default.
_ODO = {'name': None}
ODO_STEM = {'stored': 'rel', 'A': 'rel_a'}


def select_odo(name):
    """Choose the odometry of this run: 'stored' (files rel.*, before 2026-12-25) or 'A' (repair A, rel_a.*)."""
    if name not in ODO_STEM:
        raise ValueError(f'odometry must be chosen explicitly: --odo stored|A (got {name!r})')
    _ODO['name'] = name


def selected_odo():
    if _ODO['name'] is None:
        raise ValueError('no odometry chosen for this run: pass --odo stored|A (lc.select_odo)')
    return _ODO['name']


def odo_path(root, seq, kind):
    """File of the chosen odometry: <root>/kf/<seq>/rel[_a].<kind> (kind 'npy': lc.odometry, 'npz': xs.odometry_at)."""
    return Path(root) / 'kf' / seq / f'{ODO_STEM[selected_odo()]}.{kind}'


def time_ratio_count(times, lo=1 / 3, hi=3.0):
    """Steps of the guess whose time ratio (this step / last step with a time step above zero) is above ``hi`` or
    below ``lo`` (docs/proof/design_changes_review.md finding 6; counted, no limit applied)."""
    t = np.asarray(times, np.float64)
    dt = np.diff(t)
    last, n_hi, n_lo, n = None, 0, 0, 0
    for d in dt:
        if last is not None:
            r = d / last
            n += 1
            n_hi += int(r > hi)
            n_lo += int(r < lo)
        if d > 1e-3:
            last = d
    return dict(steps=n, above=n_hi, below=n_lo)


# ---- STD / BTC: key frames of 10 scans, GICP odometry, online runner --------------------------------------------
def odometry(D, root, seq, threads=4, repair=None):
    """Scan-to-scan GICP odometry of the walk (no ground truth): rel[j] = T_{j <- j-1} (rel[0] = I). Initial guess:
    repair A on the reference times of the scans (StepGuess; file rel_a.npy); ``repair=False``: the previous step
    (the odometry before 2026-12-25, file rel.npy). ``repair=None``: the odometry chosen for the run (select_odo;
    raises when none was chosen)."""
    if repair is None:
        repair = selected_odo() == 'A'
    f = root / 'kf' / seq / ('rel_a.npy' if repair else 'rel.npy')
    if f.exists():
        return np.load(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    n = D.n(seq)
    t = ref_times(D, seq) if repair else None
    rel = np.tile(np.eye(4), (n, 1, 1))
    t0 = time.perf_counter()
    odo_chain(lambda j: D.scan(seq, j), range(1, n), rel, t, threads, repair)
    np.save(f, rel)
    (f.parent / ('odometry_a.json' if repair else 'odometry.json')).write_text(json.dumps(dict(
        scans=n, s=time.perf_counter() - t0, threads=threads, repair='A' if repair else None,
        time_ratio=time_ratio_count(t) if repair else None)))
    return rel


def keyframe_clouds(D, root, seq, ds=0.25):
    """Key frame k = scans 10k .. 10k + 9 joined in the frame of the last one (odometry), voxel centroids at ds."""
    from run import _voxel4
    d = root / 'kf' / seq
    lst = d / 'list.txt'
    if lst.exists():
        return [ln for ln in lst.read_text().split('\n') if ln]
    rel = odometry(D, root, seq)
    paths = []
    t_join = []
    for k in range(D.n(seq) // SUB):
        t0 = time.perf_counter()
        last = SUB * k + SUB - 1
        T = np.eye(4)
        parts = [D.scan(seq, last).astype(np.float64)]
        for f in range(last - 1, SUB * k - 1, -1):
            T = T @ rel[f + 1]                       # T_{last <- f}
            parts.append(D.scan(seq, f).astype(np.float64) @ T[:3, :3].T + T[:3, 3])
        c = _voxel4(np.concatenate(parts), ds)
        path = d / f'kf_{k:05d}.bin'
        c.tofile(path)
        paths.append(str(path))
        t_join.append(time.perf_counter() - t0)
    np.save(d / 'join_s.npy', np.asarray(t_join))
    lst.write_text('\n'.join(paths) + '\n')
    return paths


class Runner:
    """The STD / BTC runner (online or serve mode) of NATIVE, one process."""

    def __init__(self, kind, mode, config, map_list=None):
        from ellipse_recog.methods.native_triangle import OVERRIDES, UPSTREAM
        cfg = {**UPSTREAM[kind], **OVERRIDES[kind], **config}
        self.tmp = Path(tempfile.mkdtemp(prefix=f'{kind}-lc-'))
        (self.tmp / 'config.txt').write_text(''.join(f'{k} {v}\n' for k, v in cfg.items()))
        rt = NATIVE / 'runtime'
        cmd = [str(rt / 'lib64/ld-linux-x86-64.so.2'), '--library-path',
               f'{rt}/lib/x86_64-linux-gnu:{rt}/usr/lib/x86_64-linux-gnu', str(NATIVE / 'build' / f'{kind}_forest'), mode]
        cmd += ([map_list] if map_list else []) + [str(self.tmp / 'config.txt')]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                     stderr=open(self.tmp / 'native.log', 'a'))
        line = ''
        while not line.startswith('READY'):
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'{kind} runner exited; see {self.tmp / "native.log"}')
        self.ready = line.split()
        self.cfg = cfg

    def ask(self, path, skip=None):
        self.proc.stdin.write(f'{path} 0' + ('' if skip is None else f' {int(skip)}') + '\n')
        self.proc.stdin.flush()
        line = []
        while not line or line[0] != 'RESULT':
            raw = self.proc.stdout.readline()
            if not raw:
                raise RuntimeError('runner exited')
            line = raw.split()
        v = [float(x) for x in line[1:]]
        cand, score = int(v[0]), v[1]
        if cand < 0:
            return cand, None, None, v[14], int(v[15])
        T = np.eye(4)
        T[:3, 3] = v[2:5]
        T[:3, :3] = np.array(v[5:14]).reshape(3, 3)
        return cand, score, T, v[14], int(v[15])

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


def run_native(a, D, root):
    kind = a.method
    if a.data != 'kitti':          # MulRan: the key frame ending at each 1 m entry; database ids < entries of t - 90 s
        import xs
        entries = D.sampled(a.seq)
        paths = xs.kf_clouds_at(D, xs.kf_root(a.data), a.seq, entries)
        r = Runner(kind, 'online', dict(skip_near_num=0))
        t = D.times(a.seq)
        te = t[entries]
        P = D.poses(a.seq)
        rows = []
        for k, (i, path) in enumerate(zip(entries, paths)):
            n = int(np.searchsorted(te, t[i] - EXCL_S, 'left'))
            t1 = time.perf_counter()
            c, score, T, native_s, ndesc = r.ask(path, k - n)
            wall = time.perf_counter() - t1
            est = None if T is None else P[entries[c]] @ T
            rows.append(_row(a, a.seq, int(i), dict(T=est, score=score, cand=[] if c < 0 else [int(entries[c])]),
                             wall, kf=k, n_map=n, t_native=native_s, descriptors=ndesc))
        r.close()
        return rows
    paths = keyframe_clouds(D, root, a.seq)
    P = D.poses(a.seq)
    if a.kind == 'lc':
        mseq, mpaths = a.seq, paths
        r = Runner(kind, 'online', dict(skip_near_num=EXCL_KF[a.rule]))
    else:
        mseq = D.CONTROL[a.seq]
        mpaths = keyframe_clouds(D, root, mseq)
        lst = Path(tempfile.mkdtemp(prefix='kf-map-')) / 'map_list.txt'
        lst.write_text('\n'.join(mpaths) + '\n')
        r = Runner(kind, 'serve', {}, str(lst))
    PM = D.poses(mseq)
    join = np.load(root / 'kf' / a.seq / 'join_s.npy')
    rows = []
    for k, path in enumerate(paths):
        t1 = time.perf_counter()
        c, score, T, native_s, ndesc = r.ask(path)
        wall = time.perf_counter() - t1
        est = None if T is None else PM[SUB * c + SUB - 1] @ T
        rows.append(_row(a, mseq, SUB * k + SUB - 1, dict(T=est, score=score, cand=[] if c < 0 else [SUB * c + SUB - 1]),
                         wall, kf=k, t_native=native_s, descriptors=ndesc, t_join=float(join[k])))
    r.close()
    _ = P
    return rows


# ---- ours: block-causal map ---------------------------------------------------------------------------------------
class OursLC:
    """ours_gpu_tri_comb (kernels_gs.toml), objects front-end; frontend 'cuda': the query objects from objects_cuda
    (option live_frontend), the map from the processor landmark cache (the same objects, docs/runtime_cuda.md)."""

    def __init__(self, frontend: str, config: Path | None = None, name: str = 'ours_gpu_tri_comb'):
        import tomllib
        from ellipse_recog.api import make_method
        p = dict(tomllib.loads((config or CONFIG).read_text())['methods'][name])
        if frontend == 'cuda':
            p['live_frontend'] = dict(kind='frontend_cuda', objects=dict(p['landmark_params']))
        self.m = make_method(p.pop('method'), p)

    def build(self, D, seq, kf, wd):
        from ellipse_recog.api import MapFrame
        P = D.poses(seq)
        ex = self.m.extract

        def frames():
            for i in kf:
                uid = D.uid(seq, i)
                pts = np.zeros((0, 3), np.float32) if ex.path(uid).exists() else D.scan(seq, int(i))
                yield MapFrame(_frame(uid, pts), P[i])
        wd.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        self.m.build_map(frames(), wd)
        t = time.perf_counter() - t0
        (wd / 'cost.json').write_text(json.dumps(dict(keyframes=len(kf), build_s=t, load=os.getloadavg())))
        (wd / '.built').write_text('ok')
        return t

    def load(self, wd):
        t0 = time.perf_counter()
        self.m.load_map(wd)
        return time.perf_counter() - t0

    def query(self, p, uid):
        from run_kitti import _num, _text
        est = self.m.localize(_frame(uid, p), None)
        d = est.debug
        gt = d.get('group_t')
        tm = est.timing
        return dict(T=est.T_map_lidar, score=float(est.score) if np.isfinite(est.score) else None, cand=[],
                    count=_num(d.get('count')) if 'count' in d else _text(d.get('text', ''), 'count'),
                    count_far=_num(d.get('count_far')), log10_nfa=_num(d.get('log10_nfa')),
                    top_t=None if gt is None or not len(gt) else [float(v) for v in np.asarray(gt)[0]],
                    top_yaw=float(d['group_yaw'][0]) if 'group_yaw' in d and len(d['group_yaw']) else None,
                    n_lm=int(d['n']) if 'n' in d else None,
                    lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                    lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                    lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                    lm_obj=np.asarray(d['lm_obj']).tolist() if 'lm_obj' in d else None,
                    t_desc=tm.get('frontend_s'), t_pose=tm.get('backend_s'),
                    timing={k: float(v) for k, v in tm.items() if np.isscalar(v)})


UNIFIED = Dm.REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml'


def unified(method, data):
    """Unified method U (docs/unified_method.md): ours_u = objects + top-view corners, ours_uo = objects only; the
    sensor values of the data set (car: KITTI, MulRan)."""
    if method in ('ours_uf', 'ours_ufa'):          # final design (docs/map_null.md section 13): U + finer index
        return OursLC('cpu', UNIFIED, f'ours_uf_{"nclt" if data == "nclt" else "car"}')
    if data == 'nclt':
        return OursLC('cpu', UNIFIED, 'ours_u_nclt')
    return OursLC('cpu', UNIFIED, f'{"ours_u" if method == "ours_ua" else method}_car')


class Accum:
    """Ours with accumulation (docs/unified_method.md): the landmarks of the query scan joined with those of earlier
    scans of the same drive, one view at every 10 m of travel back to 60 m (the growing horizon of Oxford Spires,
    docs/spires_tls_bench.md sections 15-16), moved into the query frame by the scan-to-scan GICP odometry of the
    STD / BTC key frames (``rel[j] = T_{j <- j-1}``; no ground truth); engine option ``query_views``. The map is the
    single-scan map of U."""
    # one view every STEP m of path back to LMAX; CAP corners per earlier view (Spires D); MAXQ landmarks per query
    # (group kernel room); the same values as the accumulated map views (ellipse_recog.core.map_statistics)
    from ellipse_recog.core.map_statistics import (WINDOW_CORNERS as CAP, WINDOW_LENGTH as LMAX,
                                                   WINDOW_MAX as MAXQ, WINDOW_STEP as STEP)

    def __init__(self, m, D, seq, rel):
        self.m, self.D, self.seq = m, D, seq
        P = np.tile(np.eye(4), (len(rel), 1, 1))
        for j in range(1, len(rel)):
            P[j] = P[j - 1] @ np.linalg.inv(rel[j])                   # T_{0 <- j}
        self.P = P
        self.path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]

    @staticmethod
    def need(D, seq, frames, n):
        """Frames whose odometry step the windows of ``frames`` use (all steps up to LMAX before each; by frame
        count, 2,000 scans at most)."""
        out = set()
        for i in frames:
            out.update(range(max(1, int(i) - 2000), int(i) + 1))
        return np.asarray(sorted(out), int)

    def views(self, i):
        out, mark = [], self.STEP
        for j in range(i - 1, -1, -1):
            d = self.path[i] - self.path[j]
            if d > self.LMAX + 1e-9:
                break
            if d >= mark:
                out.append(j)
                mark += self.STEP
        return out

    def query(self, i, p, uid):
        from ellipse_recog.landmarks.base import Landmarks
        mm = self.m.m
        ex = mm.extract
        parts = [ex(_frame(uid, p))]
        for j in self.views(i):
            lj = ex(_frame(self.D.uid(self.seq, j), self.D.scan(self.seq, int(j))))
            T = np.linalg.inv(self.P[i]) @ self.P[j]
            k = np.arange(len(lj))
            if lj.tag is not None:          # earlier views: objects and the strongest CAP corners (Spires variant D)
                c = k[lj.tag == 1]
                c = c[np.argsort(-np.asarray(lj.saliency)[c], kind='stable')[:self.CAP]]
                k = np.sort(np.r_[k[lj.tag != 1], c])
            if sum(len(q) for q in parts) + len(k) > self.MAXQ:    # room of the group kernel: older views dropped
                break
            parts.append(Landmarks((np.asarray(lj.xyz, float)[k] @ T[:3, :3].T + T[:3, 3]).astype(np.float32),
                                   np.asarray(lj.saliency)[k], np.asarray(lj.size)[k], {}, lj.kind, 0.0,
                                   None if lj.tag is None else np.asarray(lj.tag)[k]))
        parts = [q for q in parts if len(q)]
        if not parts:
            return self.m.query(p, uid)
        tag = None if parts[0].tag is None else np.concatenate([q.tag for q in parts])
        lm = Landmarks(np.concatenate([q.xyz for q in parts]), np.concatenate([q.saliency for q in parts]),
                       np.concatenate([q.size for q in parts]), {}, parts[0].kind, 0.0, tag)
        ends = np.cumsum([len(q) for q in parts])
        views = [(int(e - len(q)), int(e)) for q, e in zip(parts, ends)]
        mm.extract = lambda frame: lm
        mm.query_views = views if len(views) > 1 else None
        try:
            r = self.m.query(p, uid)
        finally:
            mm.extract, mm.query_views = ex, None
        r['views'] = len(views)
        return r


def block_limit(D, seq, b):
    """Map frames of block b: [0, limit). KITTI: 100 (b - 1) (the exclusion window of 100 frames before the first
    query of the block); MulRan: the frames older than 90 s before the first frame of the block."""
    if D.name == 'kitti':
        return BLOCK * (b - 1)
    t = D.times(seq)
    return int(np.searchsorted(t, t[BLOCK * b] - EXCL_S, 'left'))


def block_map(D, root, seq, b, frontend_m, cost, prev=None, method='ours'):
    """The map of block b: the 2 m keyframes of frames [0, block_limit); the previous block's map when the keyframes
    are the same (``prev`` = (wd, keyframes))."""
    P = D.poses(seq)
    lim = block_limit(D, seq, b)
    if lim <= 0:
        return None, 0
    kf = Dm.keyframes(P, np.arange(lim))
    if prev is not None and prev[1] == len(kf):
        return prev
    wd = root / 'maps' / method / (f'{seq}_b{b:03d}' if method == 'ours' else f'{method}_{seq}_b{b:03d}') / 'map'
    if (wd / '.empty').exists():
        return None, len(kf)
    if not (wd / '.built').exists():
        try:
            cost.append(dict(block=b, keyframes=len(kf), build_s=frontend_m.build(D, seq, kf, wd)))
        except (ValueError, RuntimeError) as e:         # a few keyframes with no map tuple: no map, no answer
            (wd / '.empty').write_text(f'{type(e).__name__}: {e}')
            return None, len(kf)
    return wd, len(kf)


def run_ours(a, D, root):
    sys.path.insert(0, str(Dm.REPO / 'scripts' / 'kitti_baselines'))
    m = OursLC(a.frontend) if a.method == 'ours' else unified(a.method, D.name)
    n = D.n(a.seq)
    acc = Accum(m, D, a.seq, odometry(D, root, a.seq)) if a.method in ('ours_ua', 'ours_ufa') else None
    mapm = 'ours_u' if a.method in ('ours_ua', 'ours_uf', 'ours_ufa') else a.method    # the single-scan maps of U
    rows, cost = [], []
    if a.kind == 'lc':
        nb = (n + BLOCK - 1) // BLOCK
        qset = None if D.name == 'kitti' else set(D.sampled(a.seq).tolist())     # MulRan: queries every 1 m
        if getattr(a, 'sample', 0):                    # timing runs: evenly spread queries (off by default)
            allq = np.arange(n) if qset is None else np.asarray(sorted(qset), int)
            qset = set(allq[np.linspace(0, len(allq) - 1, min(a.sample, len(allq))).astype(int)].tolist())
        prev, loaded = None, None
        for b in range(nb):
            frames = np.arange(BLOCK * b, min(n, BLOCK * (b + 1)))
            if qset is not None:
                frames = np.asarray([i for i in frames if int(i) in qset], int)
                if getattr(a, 'sample', 0) and not len(frames):
                    continue
            wd, nkf = prev = block_map(D, root, a.seq, b, m, cost, prev, mapm)
            if wd is not None and wd != loaded:
                t_load = m.load(wd)
                loaded = wd
            elif wd is None:
                t_load = 0.0
            for i in frames:
                p = D.scan(a.seq, int(i))
                t1 = time.perf_counter()
                r = (acc.query(int(i), p, D.uid(a.seq, i)) if acc else m.query(p, D.uid(a.seq, i))) \
                    if wd is not None else dict(T=None, score=None, cand=[])
                rows.append(_row(a, a.seq, int(i), r, time.perf_counter() - t1, block=b, map_keyframes=nkf,
                                 map_load_s=t_load))
            print(f'block {b}/{nb}: {nkf} keyframes, {sum(r["est"] is not None for r in rows)} answers so far',
                  flush=True)
    else:
        mseq = D.CONTROL[a.seq]
        nm = D.n(mseq)
        wd, nkf = block_map(D, root, mseq, (nm + BLOCK - 1) // BLOCK - 1, m, cost, None, mapm)
        t_load = m.load(wd)
        for i in np.arange(0, n, 10):
            p = D.scan(a.seq, int(i))
            t1 = time.perf_counter()
            r = acc.query(int(i), p, D.uid(a.seq, i)) if acc else m.query(p, D.uid(a.seq, i))
            rows.append(_row(a, mseq, int(i), r, time.perf_counter() - t1, map_keyframes=nkf, map_load_s=t_load))
    return rows, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--data', default='kitti')
    ap.add_argument('--seq', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--kind', default='lc', choices=['lc', 'control'])
    ap.add_argument('--rule', default='main', choices=['main', 'paper'])
    ap.add_argument('--frontend', default='cuda', choices=['cpu', 'cuda'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--sample', type=int, default=0, help='timing runs: this many evenly spread queries (off by default)')
    ap.add_argument('--odo', choices=['stored', 'A'], default=None, help='odometry of the accumulated query (explicit)')
    a = ap.parse_args()
    if a.odo:
        select_odo(a.odo)
    D = Dm.dataset(a.data)
    root = out_root(a.data)
    name = a.method + ('' if a.method != 'ours' or a.frontend == 'cuda' else '_cpufe') + a.tag
    out = root / 'runs' / name / f'{a.seq}_{a.kind}_{a.rule}.jsonl'
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    load0 = os.getloadavg()
    t0 = time.perf_counter()
    cost = None
    if a.method in ('ours', 'ours_u', 'ours_uo', 'ours_ua', 'ours_uf', 'ours_ufa'):
        rows, cost = run_ours(a, D, root)
    elif a.method in ('std', 'btc'):
        rows = run_native(a, D, root)
    else:
        rows = run_table(a, D, root)
    meta = dict(load_start=load0, load_end=os.getloadavg(), queries=len(rows), run_s=time.perf_counter() - t0,
                map_builds=cost, frontend=a.frontend if a.method == 'ours' else None)
    with open(out, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, default=_js) + '\n')
    out.with_suffix('.meta.json').write_text(json.dumps(meta, default=_js))
    ans = sum(r['est'] is not None for r in rows)
    print(f'{name} {a.seq} {a.kind} {a.rule}: {len(rows)} queries, {ans} answers, median '
          f'{1e3 * np.median([r["wall_s"] for r in rows]):.1f} ms, load {load0[0]:.1f} -> {meta["load_end"][0]:.1f}',
          flush=True)


def _js(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


if __name__ == '__main__':
    main()
