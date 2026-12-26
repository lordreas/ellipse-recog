"""SegMap runs on the LiDAR test sets with the protocol of the stored baselines (docs/baseline_segmap.md). Runs in the
environment data/work/envs/segmap/venv; writes per-query rows in the layout of the stored runs, method name
``segmap_j10`` (10 joined scans, the main row) or ``segmap`` (one scan), so the readers of the stored baselines read
them. The task specification (queries, map entries, exclusion, control maps, row fields) is that of
scripts/unilgl/run_unilgl.py.

  run_segmap.py seg --data D --seq S --side map|qlc|qxs [--sub k] [--piece i/n]   segments of the local maps of a
                                                     frame set (map side: the map poses; query side: the stored odometry)
  run_segmap.py segmerge --data D --seq S --side ...  pieces into one file
  run_segmap.py target --data D --seq S               target segment map of a map sequence (entry order, validity)
  run_segmap.py run  --task T --seq S [--kind K] [--map M] [--tag X] [--qstride k] [--chunk i/n]
  run_segmap.py merge --task T --seq S [--kind K] [--tag X] --chunks n
  run_segmap.py plan --phase choice|dev|test          one job per line: '<stage> <arguments>' (stage S, M, T, R, G)
  run_segmap.py time --set kitti|nclt|mulran [--n 400] [--reps 3]   full chain per query (processor)
  run_segmap.py size                                  stored target bytes per km of map path

Query side (10 joined scans): scan i and the 9 scans before it, joined in the frame of scan i with the stored
scan-to-scan GICP odometry of the accumulation rows (the same files as UniLGL's joined row): KITTI
kitti_lc/kf/<seq>/rel.npy (side qlc; stage 1 and loop closure), MulRan loop closure mulran_lc/kf/<seq>/rel.npy (qlc),
MulRan across sessions, Sejong, NCLT and every control run <data>_xs/kf/<seq>/rel.npz (qxs). Map side: the scans
i-9 .. i of the map drive joined with the map poses of the protocol. Ground truth: map poses only.

Step of the input filter per sensor and the pose form: configs/lidar_benchmarks/segmap_frozen.json after the
development choice; before it the options --step and --root.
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
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN_REPO = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
for sub in ('lidar_benchmarks', 'kitti_baselines'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402
import kitti as K  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402
import segmap_core as S  # noqa: E402
import same_data_cloud as SD  # noqa: E402

METHOD = {'j10': 'segmap_j10', 'single': 'segmap', 'native': 'segmap_native', 'same': 'segmap_same'}
JOIN_N = 10
WORK = Dm.MAIN / 'data' / 'work' / 'demos'
OWN = WORK / 'segmap'
FROZEN = REPO / 'configs' / 'lidar_benchmarks' / 'segmap_frozen.json'
FROZEN_FORM = {'native': REPO / 'configs' / 'lidar_benchmarks' / 'segmap_native_frozen.json',
               'same': REPO / 'configs' / 'lidar_benchmarks' / 'segmap_same_frozen.json'}
WARM_M = 150.0                       # native: travel streamed before the first window of a piece
ADD_M = {'kitti': 0.0, 'mulran': 1.0, 'nclt': 1.0, 'helipr': 1.0}   # native: a scan joins the local map after this travel
N_CAND_KGL = 25
PIECE = 1500                         # windows per seg job (about 3-8 minutes of one process)


def frozen(form: str = 'j10') -> dict:
    f = FROZEN_FORM.get(form, FROZEN)
    return json.loads(f.read_text()) if f.exists() else {}


def step_of(a, data: str) -> int:
    """Step of the input filter for a sensor: --step 'kitti=1,mulran=1,nclt=1' or a single number for all, else the
    frozen value, else the authors' value."""
    if a.step:
        if '=' not in a.step:
            return int(a.step)
        return int(dict(kv.split('=') for kv in a.step.split(','))[data])
    default = 1 if a.form == 'same' else S.STEP_AUTHORS[data]
    return int(frozen(a.form).get('step', {}).get(data, default))


def pose_field(a) -> str:
    return a.pose or frozen(a.form).get('pose', 'ransac')


def redirect(p: Path, a) -> Path:
    """Choice runs write under data/work/demos/segmap/<root>/ in the stored layout."""
    return OWN / a.root / p.relative_to(WORK) if a.root else p


# ---- local maps ---------------------------------------------------------------------------------------------------------
def qbase(D, seq) -> np.ndarray:
    """Frames a query of the protocol can be: KITTI every frame, MulRan and NCLT one per 1 m."""
    return np.arange(D.n(seq)) if D.name == 'kitti' else np.asarray(D.sampled(seq), int)


def entries(D, seq, form: str = 'j10') -> np.ndarray:
    """Map entries: KITTI every frame (the tables of lc.py / run_kitti.py), MulRan and NCLT one per 1 m (the entries
    of the stored baselines); form 'same': the map entries of ours (one per 2 m, same_data_cloud)."""
    if form == 'same':
        return SD.SameData(D.name, seq, 'map').entries()
    return qbase(D, seq)


SAME_SIDE = {'map': 'map', 'qxs': 'xs'}


def same_side(data: str, side: str) -> str:
    """Query side of same_data_cloud for a window side: KITTI qlc = the kitti_lc odometry (stage 1 and loop
    closure), MulRan qlc = mulran_lc (loop closure), qxs = <data>_xs."""
    if side == 'qlc':
        return 'klc' if data == 'kitti' else 'mlc'
    return SAME_SIDE[side]


def odometry_file(data: str, side: str) -> callable:
    if side == 'qlc':                      # the odometry chosen for the run (lc.select_odo; review finding 3)
        return lambda seq: L.odo_path(L.out_root(data), seq, 'npy')
    return lambda seq: L.odo_path(X.out_root(data), seq, 'npz')


@functools.lru_cache(maxsize=None)
def odometry(path: str):
    f = Path(path)
    if f.suffix == '.npy':
        rel = np.load(f)
        return rel, np.ones(len(rel), bool)
    z = np.load(f)
    done = np.zeros(len(z['rel']), bool)
    done[z['done']] = True
    return z['rel'], done


def window_transforms(data: str, seq: str, side: str, form: str):
    """Function i -> [(j, T_i_j)] of the scans of the local map of frame i (T None for scan i itself)."""
    if form == 'single':
        return lambda i: [(int(i), None)]
    if form == 'same':
        sd = SD.SameData(data, seq, same_side(data, side))
        return sd.scans
    D = Dm.dataset(data)
    if side == 'map':
        P = D.poses(seq)

        def gt(i):
            Pi = np.linalg.inv(P[i])
            return [(j, None if j == i else Pi @ P[j]) for j in range(max(0, i - JOIN_N + 1), i + 1)]
        return gt
    f = odometry_file(data, side)(seq)
    rel, done = odometry(str(f))

    def odo(i):
        out = [(int(i), None)]
        M = np.eye(4)
        for j in range(int(i) - 1, max(0, int(i) - JOIN_N + 1) - 1, -1):
            if not done[j + 1]:
                raise KeyError(f'{f}: no odometry for frame {j + 1}')
            M = M @ rel[j + 1]
            out.append((j, M.copy()))
        return out[::-1]
    return odo


def seg_path(a, data: str, seq: str, side: str) -> Path:
    side = 'one' if a.form == 'single' else side
    return OWN / 'seg' / f'{a.form}_s{step_of(a, data)}' / f'{data}_{seq}_{side}.npz'


def cmd_seg(a):
    """Segments of the local maps of a frame set (map side: the entries; query side: the protocol's query frames with
    stride sub); one piece of PIECE windows per call."""
    D = Dm.dataset(a.data)
    f = seg_path(a, a.data, a.seq, a.side)
    if f.exists():
        print(f'{f} exists', flush=True)
        return
    fr = entries(D, a.seq, a.form) if a.side == 'map' else qbase(D, a.seq)[::a.sub]
    pi, pn = (int(v) for v in a.piece.split('/')) if a.piece else (0, 1)
    part = f.parent / f'{f.stem}.parts' / f'{pi:04d}of{pn:04d}.npz'
    if part.exists():
        print(f'{part} exists', flush=True)
        return
    fr = np.array_split(fr, pn)[pi]
    if a.form == 'native':
        return seg_native(a, D, fr, part)
    sen = S.sensor(a.data, step_of(a, a.data))
    tf = window_transforms(a.data, a.seq, a.side, a.form)
    net = S.Network(threads=a.threads)
    cache = {}
    out = dict(frames=[], n=[], err=[], secs=[], centroid=[], desc=[], npts=[], scale=[])
    t_all = time.perf_counter()
    for i in fr:
        t0 = time.perf_counter()
        try:
            lst = tf(int(i))
        except KeyError:
            out['frames'].append(int(i)); out['n'].append(0); out['err'].append(True); out['secs'].append(0.0)  # noqa: E702
            continue
        for j, _ in lst:
            if j not in cache:
                cache[j] = S.prep_scan(D.scan(a.seq, j), sen)
        keep = {j for j, _ in lst}
        for j in [j for j in cache if j not in keep and (a.form != 'same' or j < min(keep))]:
            del cache[j]
        C = S.local_map([(cache[j], T) for j, T in lst])
        r = S.describe_window(C, net)
        out['frames'].append(int(i)); out['n'].append(len(r['desc'])); out['err'].append(False)  # noqa: E702
        out['secs'].append(time.perf_counter() - t0)
        for k in ('centroid', 'desc', 'npts', 'scale'):
            out[k].append(r[k])
    part.parent.mkdir(parents=True, exist_ok=True)
    cat = {k: (np.concatenate(out[k]) if out[k] else np.zeros((0,))) for k in ('centroid', 'desc', 'npts', 'scale')}
    np.savez(part, frames=np.asarray(out['frames'], np.int64), n=np.asarray(out['n'], np.int64),
             err=np.asarray(out['err'], bool), secs=np.asarray(out['secs']), **cat)
    print(f'{part}: {len(fr)} windows, {int(np.sum(out["n"]))} segments, {time.perf_counter() - t_all:.0f} s', flush=True)


class NativeMap:
    """The authors' local map (LocalMap of cnn_kitti_loop_closure.yaml) streamed along a drive: every scan (MulRan,
    NCLT: one scan per 1 m of travel, ADD_M) through the authors' input filter, placed with the drive poses (map side:
    the map poses; query side: the stored odometry); a point leaves for good once it is more than 50 m (x, y) from the
    pose of a later scan. ``window(i)`` = the voxel grid (0.1 m) of the remaining points in the frame of scan i. A
    missing odometry step clears the local map (laser_slam would lose its track)."""

    def __init__(self, D, seq, side, sen, data):
        self.D, self.seq, self.sen = D, seq, sen
        if side == 'map':
            self.P = D.poses(seq)
            self.done = np.ones(len(self.P), bool)
        else:
            rel, done = odometry(str(odometry_file(data, side)(seq)))
            self.P = SD.chain(rel)
            self.done = done.copy()
            self.done[0] = True
        self.path = SD.path_length(self.P)
        self.add_m = ADD_M[data]
        self.buf, self.last, self.resets, self.added = [], None, 0, 0

    def start(self, f0: int) -> int:
        """First frame to stream for a window at f0: WARM_M of travel before it (or the drive start)."""
        j = int(np.searchsorted(self.path, self.path[f0] - WARM_M, 'right')) - 1
        return max(0, min(j, f0))

    def step(self, j: int):
        if not self.done[j]:
            self.buf, self.last = [], None
            self.resets += 1
        pos = self.P[j][:3, 3]
        if self.last is None or self.add_m <= 0 or self.path[j] - self.path[self.last] >= self.add_m:
            p = S.prep_scan(self.D.scan(self.seq, int(j)), self.sen).astype(np.float64)
            self.buf.append(p @ self.P[j][:3, :3].T + self.P[j][:3, 3])
            self.last = j
            self.added += 1
        keep = []
        for w in self.buf:
            d = w[:, :2] - pos[:2]
            w = w[np.einsum('ij,ij->i', d, d) <= S.RADIUS * S.RADIUS]
            if len(w):
                keep.append(w)
        self.buf = keep

    def window(self, i: int) -> np.ndarray:
        if not self.buf:
            return np.zeros((0, 3), np.float32)
        W = np.concatenate(self.buf)
        Pi = self.P[i]
        return S.local_map([((W - Pi[:3, 3]) @ Pi[:3, :3], None)])


def seg_native(a, D, fr, part):
    """Segments of the authors' local map at the frames fr (one piece): stream from WARM_M before the first frame."""
    sen = S.sensor(a.data, step_of(a, a.data))
    nm = NativeMap(D, a.seq, a.side, sen, a.data)
    net = S.Network(threads=a.threads)
    want = set(int(i) for i in fr)
    out = dict(frames=[], n=[], err=[], secs=[], centroid=[], desc=[], npts=[], scale=[])
    t_all = time.perf_counter()
    j0 = nm.start(int(fr[0]))
    for j in range(j0, int(fr[-1]) + 1):
        t0 = time.perf_counter()
        nm.step(j)
        if j not in want:
            continue
        r = S.describe_window(nm.window(j), net)
        out['frames'].append(j); out['n'].append(len(r['desc'])); out['err'].append(False)  # noqa: E702
        out['secs'].append(time.perf_counter() - t0)
        for k in ('centroid', 'desc', 'npts', 'scale'):
            out[k].append(r[k])
    part.parent.mkdir(parents=True, exist_ok=True)
    cat = {k: (np.concatenate(out[k]) if out[k] else np.zeros((0,))) for k in ('centroid', 'desc', 'npts', 'scale')}
    np.savez(part, frames=np.asarray(out['frames'], np.int64), n=np.asarray(out['n'], np.int64),
             err=np.asarray(out['err'], bool), secs=np.asarray(out['secs']), resets=nm.resets, added=nm.added,
             streamed=int(fr[-1]) + 1 - j0, **cat)
    print(f'{part}: {len(fr)} windows, {int(np.sum(out["n"]))} segments, {nm.added} scans added, {nm.resets} resets, '
          f'{time.perf_counter() - t_all:.0f} s', flush=True)


def cmd_segmerge(a):
    f = seg_path(a, a.data, a.seq, a.side)
    if f.exists():
        print(f'{f} exists', flush=True)
        return
    d = f.parent / f'{f.stem}.parts'
    ps = sorted(d.glob('*.npz'))
    pn = int(ps[0].stem.split('of')[1]) if ps else -1
    if len(ps) != pn:
        raise SystemExit(f'{d}: {len(ps)} of {pn} pieces')
    z = [np.load(p) for p in ps]
    out = {k: np.concatenate([x[k] for x in z if len(x[k])]) if any(len(x[k]) for x in z) else np.zeros(0)
           for k in ('frames', 'n', 'err', 'secs', 'centroid', 'desc', 'npts', 'scale')}
    out['centroid'] = out['centroid'].reshape(-1, 3)
    out['desc'] = out['desc'].reshape(-1, 64)
    out['scale'] = out['scale'].reshape(-1, 3)
    np.savez(f, **out, step=step_of(a, a.data), form=a.form)
    for p in ps:
        p.unlink()
    d.rmdir()
    print(f'{f}: {len(out["frames"])} windows, {len(out["desc"])} segments', flush=True)


class Segs:
    """Segments of the windows of one file: get(frame) -> dict(centroid, desc, npts) or None (no odometry)."""

    def __init__(self, f: Path):
        z = np.load(f)
        self.z = {k: z[k] for k in ('frames', 'n', 'err', 'secs', 'centroid', 'desc', 'npts')}
        self.off = np.concatenate([[0], np.cumsum(self.z['n'])])
        self.row = {int(v): k for k, v in enumerate(self.z['frames'])}

    def get(self, frame: int):
        k = self.row[int(frame)]
        if self.z['err'][k]:
            return None
        s = slice(self.off[k], self.off[k + 1])
        return dict(centroid=self.z['centroid'][s], desc=self.z['desc'][s], npts=self.z['npts'][s],
                    secs=float(self.z['secs'][k]))


def target_path(a, data, seq) -> Path:
    return OWN / 'target' / f'{a.form}_s{step_of(a, data)}' / f'{data}_{seq}.npz'


def cmd_target(a):
    D = Dm.dataset(a.data)
    f = target_path(a, a.data, a.seq)
    if f.exists():
        print(f'{f} exists', flush=True)
        return
    sg = Segs(seg_path(a, a.data, a.seq, 'map'))
    ent = entries(D, a.seq, a.form)
    P = D.poses(a.seq)
    t0 = time.perf_counter()
    tg = S.Target()
    for k, i in enumerate(ent):
        r = sg.get(int(i))
        c = r['centroid'].astype(np.float64) @ P[i][:3, :3].T + P[i][:3, 3]
        tg.add(k, c, r['desc'], r['npts'])
    T = tg.freeze()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **T, entries=ent, build_s=time.perf_counter() - t0, seg_s=float(sg.z['secs'].sum()))
    print(f'{f}: {len(ent)} entries, {len(T["centroid"])} segments, {len(T["v_seg"])} descriptor versions', flush=True)


@functools.lru_cache(maxsize=4)
def load_target(path: str):
    z = np.load(path)
    return {k: z[k] for k in z.files}


# ---- query runs ------------------------------------------------------------------------------------------------------
def method(a) -> str:
    return METHOD[a.form]


def spec(a):
    """(output file, query data set, query frames, map data set, map sequence, frame limit rule (map entries of frames
    below the limit are allowed), row kind, query side)."""
    D = Dm.dataset('kitti' if a.task in ('kgl', 'klc') else 'mulran' if a.task == 'mlc' else a.data)
    if a.task == 'kgl':
        mseq = a.seq if a.kind == 'own' else K.CONTROL[a.seq] if a.kind == 'control' else K.NEG_MAP
        out = K.OUT / 'runs' / method(a) / f'{a.seq}_{a.kind}{a.tag}.jsonl'
        q = K.query_frames(a.seq)
        return out, D, q, 'kitti', mseq, (lambda i: int(K.split(mseq))), 'kgl', 'qlc'      # frame limits
    if a.task == 'klc':
        mseq = a.seq if a.kind == 'lc' else D.CONTROL[a.seq]
        out = L.out_root('kitti') / 'runs' / method(a) / f'{a.seq}_{a.kind}_main.jsonl'
        q = np.arange(D.n(a.seq)) if a.kind == 'lc' else np.arange(0, D.n(a.seq), 10)
        nm = D.n(mseq)
        rule = (lambda i: max(0, int(i) - L.EXCL['main'])) if a.kind == 'lc' else (lambda i: nm)
        return out, D, q, 'kitti', mseq, rule, 'lc', 'qlc'
    if a.task == 'mlc':
        out = L.out_root('mulran') / 'runs' / method(a) / f'{a.seq}_lc_main.jsonl'
        q = D.sampled(a.seq)
        t = D.times(a.seq)
        return out, D, q, 'mulran', a.seq, (lambda i: int(np.searchsorted(t, t[i] - L.EXCL_S, 'left'))), 'lc', 'qlc'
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
        return out, D, q, mdata, mseq, (lambda i: nm), 'xs', 'qxs'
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


def answer(o: dict, PM: np.ndarray, ent: np.ndarray, n: int, pose: str) -> dict:
    """Row fields of one SegMap answer: est (map <- query), cand = the map entry nearest to the mean target centroid of
    the cluster among the n allowed entries (as SegMatch::recognize picks the target pose of a loop closure)."""
    T = o['T'] if pose == 'ransac' else o['T_ls']
    cand = []
    if o['center'] is not None and n > 0:
        d = np.linalg.norm(PM[:n, :3, 3] - o['center'][None, :], axis=1)
        cand = [int(ent[int(np.argmin(d))])]
    est_other = o['T_ls'] if pose == 'ransac' else o['T']
    return dict(T=T, cand=cand, score=o['score'], second=o['second'], clusters=o['clusters'], n_q=o['n_q'],
                n_t=o['n_t'], n_corr=o['n_corr'], inliers=o['inliers'], ransac_failed=o['ransac_failed'],
                est_alt=None if est_other is None else [float(v) for v in np.asarray(est_other).ravel()])


def cmd_run(a):
    out, D, q, mdata, mseq, nrule, kindrow, side = spec(a)
    side = a.qside or side                    # --qside map: ORACLE query (joined with the ground truth; development)
    out = redirect(out, a)
    ci, cn = (int(v) for v in a.chunk.split('/')) if a.chunk else (0, 1)
    part = out.parent / 'parts' / f'{out.stem}.part{ci}of{cn}.jsonl' if cn > 1 else out
    if out.exists() or part.exists():
        print(f'{part} exists', flush=True)
        return
    q = np.array_split(np.asarray(q), cn)[ci]
    t0 = time.perf_counter()
    T = load_target(str(target_path(a, mdata, mseq)))
    ent = T['entries']
    PM = Dm.dataset(mdata).poses(mseq)[ent]
    M = S.Matcher(T)
    sg = Segs(seg_path(a, D.name, a.seq, side))
    t_load = time.perf_counter() - t0
    load0 = os.getloadavg()
    rows, t_run = [], time.perf_counter()
    pose = pose_field(a)
    for k, i in enumerate(q):
        n = int(np.searchsorted(ent, nrule(int(i)), 'left'))      # map entries with a frame below the limit
        t1 = time.perf_counter()
        try:
            qs = sg.get(int(i))
            if qs is None:
                raise KeyError('no odometry for the window')
            o = M(qs, n)
            r = answer(o, PM, ent, n, pose)
            r['status'] = 'ok'
            seg_s = qs['secs']
        except Exception as e:                                          # recorded per query
            r = dict(T=None, cand=[], score=None, status='error', error=f'{type(e).__name__}: {e}'[-300:])
            seg_s = None
        wall = time.perf_counter() - t1
        r['seg_s'] = seg_s
        rows.append(make_row(kindrow, a, D, mdata, mseq, i, r, wall + (seg_s or 0.0), n, t_load))
        if (k + 1) % 2000 == 0:
            print(f'{k + 1} / {len(q)} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
    meta = dict(load_start=load0, load_end=os.getloadavg(), queries=len(rows), run_s=time.perf_counter() - t_run,
                chunk=a.chunk, form=a.form, step={D.name: step_of(a, D.name), mdata: step_of(a, mdata)}, pose=pose,
                map=f'{mdata}/{mseq}', entries=int(len(ent)), target_segments=int(len(T['centroid'])),
                odometry=None if a.form == 'single' else str(odometry_file(D.name, side)(a.seq)))
    part.parent.mkdir(parents=True, exist_ok=True)
    with open(part, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, default=L._js) + '\n')
    part.with_suffix('.meta.json').write_text(json.dumps(meta))
    ans = sum(r['est'] is not None for r in rows)
    print(f'{part.name}: {len(rows)} queries, {ans} answers, median {1e3 * np.median([r["wall_s"] for r in rows]):.1f} ms',
          flush=True)


def cmd_merge(a):
    out = redirect(spec(a)[0], a)
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    parts = [out.parent / 'parts' / f'{out.stem}.part{i}of{a.chunks}.jsonl' for i in range(a.chunks)]
    miss = [p.name for p in parts if not p.exists()]
    if miss:
        raise SystemExit(f'missing parts: {miss}')
    metas = [json.loads(p.with_suffix('.meta.json').read_text()) for p in parts]
    with open(out, 'w') as f:
        for p in parts:
            f.write(p.read_text())
    meta = dict(metas[0], load_end=metas[-1]['load_end'], queries=sum(m['queries'] for m in metas),
                run_s=sum(m['run_s'] for m in metas), chunk=None, chunks=a.chunks)
    out.with_suffix('.meta.json').write_text(json.dumps(meta))
    for p in parts:
        p.unlink()
        p.with_suffix('.meta.json').unlink()
    print(f'{out}: {meta["queries"]} rows from {a.chunks} parts', flush=True)


# ---- job plans -------------------------------------------------------------------------------------------------------
CHUNK_Q = 6000


def run_list(phase: str) -> list[str]:
    """Run arguments of a phase (the task list of run_unilgl.plan_jobs)."""
    kit, mul, ncl = Dm.dataset('kitti'), Dm.dataset('mulran'), Dm.dataset('nclt')
    r = []
    if phase == 'choice':                      # step of the input filter (development, KITTI stage 1)
        return [f'--task kgl --seq {s} --kind own' for s in K.DEV]
    if phase == 'dev':
        for s in K.DEV:
            r += [f'--task kgl --seq {s} --kind own', f'--task kgl --seq {s} --kind control']
        r += [f'--task kgl --seq {s} --kind neg' for s in K.NEG]
        r += [f'--task klc --seq {s} --kind lc' for s in kit.DEV + kit.NEG]
        r += [f'--task klc --seq {s} --kind control' for s in kit.DEV]
        r += [f'--task mlc --seq {s}' for s in mul.LC_DEV]
        r += [f'--task xs --data mulran --map {m} --seq {s}' for m, s in mul.XS_DEV]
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


def plan_jobs(a) -> list[str]:
    """Stages: S seg pieces, M seg merges, T targets, R runs (chunks), G run merges. Only windows that a run of the
    phase needs: map sides of every map sequence; query sides with stride 1 if a run queries every entry, else 10."""
    runs = run_list(a.phase)
    windows = {}                                   # (data, seq, side) -> stride
    maps = []
    rjobs, gjobs = [], []
    for args in runs:
        b = parser().parse_args(['run'] + args.split() + ([f'--form={a.form}'] if a.form else []))
        if b.task == 'klc' and b.kind == 'own':
            b.kind = 'lc'
        _, D, q, mdata, mseq, _, _, side = spec(b)
        if (mdata, mseq) not in maps:
            maps.append((mdata, mseq))
        ent = qbase(D, b.seq)
        sub = 1 if len(q) > len(ent) // 10 + 1 or not np.array_equal(np.asarray(q), ent[::10]) else 10
        key = (D.name, b.seq, side)
        windows[key] = min(windows.get(key, 10), sub)
        n = max(1, -(-len(q) // CHUNK_Q))
        if n == 1:
            rjobs.append(f'R run {args}')
        else:
            rjobs += [f'R run {args} --chunk {i}/{n}' for i in range(n)]
            gjobs.append(f'G merge {args} --chunks {n}')
    for m in maps:
        windows[(m[0], m[1], 'map')] = 1
    sj, mj, tj = [], [], []
    for (data, seq, side), sub in windows.items():
        D = Dm.dataset(data)
        nw = len(entries(D, seq, a.form)) if side == 'map' else len(qbase(D, seq)[::sub])
        pn = max(1, -(-nw // PIECE))
        sj += [f'S seg --data {data} --seq {seq} --side {side} --sub {sub} --piece {i}/{pn}' for i in range(pn)]
        mj.append(f'M segmerge --data {data} --seq {seq} --side {side} --sub {sub}')
    tj += [f'T target --data {d} --seq {s}' for d, s in maps]
    return sj + mj + tj + rjobs + gjobs


def cmd_plan(a):
    for j in plan_jobs(a):
        print(j)


# ---- full chain per query (run time) ---------------------------------------------------------------------------------
TIME_SETS = {    # the development sets of docs/runtime_cuda.md section 10.5 (as scripts/unilgl/run_unilgl.py)
    'kitti': dict(data='kitti', qseq='13', mseq='13', side='qlc', task='kgl'),
    'nclt': dict(data='nclt', qseq='2012-05-26', mseq='2012-01-15', side='qxs', task='xs'),
    'mulran': dict(data='mulran', qseq='Riverside03', mseq='Riverside01', side='qxs', task='xs'),
}


def cmd_time(a):
    """Full chain per query from the raw scans in host memory (and the stored odometry steps) to the answer: input
    filter of the 10 scans, joining, voxel grid, segmentation, CNN input, network (processor, ``--threads``),
    retrieval, geometric consistency grouping and pose. One warm-up and ``reps`` timed runs per query, the median per
    query. The target is loaded before (the map). Reading the scans from disk is not timed."""
    s = TIME_SETS[a.set]
    D = Dm.dataset(s['data'])
    if s['data'] == 'kitti':
        q = K.query_frames(s['qseq'])
        nmap = int(K.split(s['mseq']))
    else:
        q = D.sampled(s['qseq'])
        nmap = None
    q = q[np.linspace(0, len(q) - 1, min(a.n, len(q))).astype(int)]
    T = load_target(str(target_path(a, s['data'], s['mseq'])))
    ent = T['entries']
    n = int(np.searchsorted(ent, nmap, 'left')) if nmap is not None else len(ent)
    PM = D.poses(s['mseq'])[ent]
    M = S.Matcher(T)
    M.mask(n)
    net = S.Network(threads=a.threads)
    sen = S.sensor(s['data'], step_of(a, s['data']))
    if a.form == 'native':
        return time_native(a, s, D, q, T, ent, n, PM, M, net, sen)
    tf = window_transforms(s['data'], s['qseq'], s['side'], a.form)
    rows = []
    for i in q:
        lst = tf(int(i))
        raw = [(D.scan(s['qseq'], j), Tj) for j, Tj in lst]                      # host memory (not timed)
        ts = []
        for rep in range(a.reps + 1):
            t0 = time.perf_counter()
            parts = [(S.prep_scan(p, sen), Tj) for p, Tj in raw]
            t1 = time.perf_counter()
            C = S.local_map(parts)
            t2 = time.perf_counter()
            tm = {}
            r = S.describe_window(C, net, tm)
            tm2 = {}
            o = M(r, n, times=tm2)
            t3 = time.perf_counter()
            if rep or not a.reps:
                ts.append(dict(filter=t1 - t0, local_map=t2 - t1, **tm, **tm2, total=t3 - t0))
        ans = answer(o, PM, ent, n, pose_field(a))
        rows.append(dict(frame=int(i), est=None if ans['T'] is None else [float(v) for v in np.asarray(ans['T']).ravel()],
                         score=ans['score'], n_points=int(sum(len(p) for p, _ in parts)), voxels=int(len(C)),
                         segments=int(len(r['desc'])), t={k: float(np.median([x[k] for x in ts])) for k in ts[0]}))
    write_time(a, s, rows, PM, n, T)


def time_native(a, s, D, q, T, ent, n, PM, M, net, sen):
    """Native local map: the drive is streamed (not timed) up to the scan before the query; the timed part is what
    one new scan costs: its input filter, placing it in the local map with the removal of far points (step), the
    voxel grid of the local map (window), segmentation, CNN input, network, retrieval, grouping and pose."""
    nm = NativeMap(D, s['qseq'], s['side'], sen, s['data'])
    rows, cur = [], -1
    for i in sorted(int(v) for v in q):
        j0 = nm.start(i)
        if cur < j0 - 1:
            nm.buf, nm.last, cur = [], None, j0 - 1
        for j in range(cur + 1, i):
            nm.step(j)
        D.scan(s['qseq'], i)                                                     # file cache (not timed)
        state = (list(nm.buf), nm.last, nm.added)
        ts = []
        for rep in range(a.reps + 1):
            nm.buf, nm.last, nm.added = list(state[0]), state[1], state[2]
            t0 = time.perf_counter()
            nm.step(i)
            t1 = time.perf_counter()
            C = nm.window(i)
            t2 = time.perf_counter()
            tm = {}
            r = S.describe_window(C, net, tm)
            tm2 = {}
            o = M(r, n, times=tm2)
            t3 = time.perf_counter()
            if rep or not a.reps:
                ts.append(dict(filter=t1 - t0, local_map=t2 - t1, **tm, **tm2, total=t3 - t0))
        cur = i
        ans = answer(o, PM, ent, n, pose_field(a))
        rows.append(dict(frame=i, est=None if ans['T'] is None else [float(v) for v in np.asarray(ans['T']).ravel()],
                         score=ans['score'], n_points=int(sum(len(w) for w in nm.buf)), voxels=int(len(C)),
                         segments=int(len(r['desc'])), t={k: float(np.median([x[k] for x in ts])) for k in ts[0]}))
    write_time(a, s, rows, PM, n, T)


def write_time(a, s, rows, PM, n, T):
    path = OWN / 'runtime' / f'{a.set}{a.tag}_{a.form}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    st = {k: (round(1e3 * float(np.median([r['t'][k] for r in rows])), 2),
              round(1e3 * float(np.quantile([r['t'][k] for r in rows], .9)), 2)) for k in rows[0]['t']}
    km = float(np.sum(np.linalg.norm(np.diff(PM[:n, :3, 3], axis=0), axis=1))) / 1e3
    meta = dict(set=a.set, form=a.form, queries=len(rows), reps=a.reps, threads=a.threads, entries=int(n), map_km=km,
                target_segments=int(len(T['centroid'])), load=os.getloadavg(), ms_median_p90=st,
                step=step_of(a, s['data']), segments_median=float(np.median([r['segments'] for r in rows])),
                voxels_median=float(np.median([r['voxels'] for r in rows])))
    path.with_suffix('.meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


def cmd_size(a):
    """Stored target per km of map path: per segment the centroid (3 float32) and the descriptor (64 float32), the
    segments of the final target (the last descriptor version of each); the same with the segment points (voxel
    centroids, 3 float32 each; SegMap keeps them in its target map for reconstruction, not needed to localise)."""
    out = {}
    for name, s in TIME_SETS.items():
        D = Dm.dataset(s['data'])
        T = load_target(str(target_path(a, s['data'], s['mseq'])))
        ent = T['entries']
        n = int(np.searchsorted(ent, int(K.split(s['mseq'])), 'left')) if s['data'] == 'kitti' else len(ent)
        P = D.poses(s['mseq'])[ent[:n]]
        km = float(np.sum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))) / 1e3
        m = S.valid_mask(T, n)
        nseg = int(m.sum())
        sg = Segs(seg_path(a, s['data'], s['mseq'], 'map'))
        pts_mean = float(np.mean(sg.z['npts'])) if len(sg.z['npts']) else 0.0
        per = 4 * (3 + 64)
        out[name] = dict(map=f"{s['data']}/{s['mseq']}", entries=n, map_km=round(km, 3), segments=nseg,
                         segments_per_km=round(nseg / km, 1), bytes_per_segment=per,
                         mb_per_km=round(per * nseg / km / 1e6, 3), points_per_segment_mean=round(pts_mean, 1),
                         mb_per_km_with_points=round((per + 12 * pts_mean) * nseg / km / 1e6, 2))
        print(name, out[name], flush=True)
    f = OWN / f'map_size_{a.form}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['seg', 'segmerge', 'target', 'run', 'merge', 'plan', 'time', 'size'])
    ap.add_argument('--task', default='')
    ap.add_argument('--odo', choices=['stored', 'A'], default=None, help='odometry of the window forms (explicit)')
    ap.add_argument('--data', default='kitti')
    ap.add_argument('--seq', default='')
    ap.add_argument('--side', default='map', choices=('map', 'qlc', 'qxs'))
    ap.add_argument('--sub', type=int, default=1)
    ap.add_argument('--piece', default='')
    ap.add_argument('--kind', default='own')
    ap.add_argument('--map', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--qstride', type=int, default=1)
    ap.add_argument('--chunk', default='')
    ap.add_argument('--chunks', type=int, default=1)
    ap.add_argument('--phase', default='dev')
    ap.add_argument('--set', default='kitti')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--threads', type=int, default=1, help='TensorFlow threads of the network')
    ap.add_argument('--step', default='', help="input filter step: one number or 'kitti=1,mulran=1,nclt=1'")
    ap.add_argument('--pose', default='', choices=('', 'ransac', 'ls'))
    ap.add_argument('--root', default='', help='outputs under data/work/demos/segmap/<root> (choice runs)')
    ap.add_argument('--qside', default='', choices=('', 'map'), help='ORACLE: query windows joined with the ground truth')
    ap.add_argument('--form', default='j10', choices=('j10', 'single', 'native', 'same'))
    return ap


def main():
    a = parser().parse_args()
    if a.odo:
        L.select_odo(a.odo)
    if a.cmd == 'run' and a.task == 'klc' and a.kind == 'own':
        a.kind = 'lc'
    {'seg': cmd_seg, 'segmerge': cmd_segmerge, 'target': cmd_target, 'run': cmd_run, 'merge': cmd_merge,
     'plan': cmd_plan, 'time': cmd_time, 'size': cmd_size}[a.cmd](a)


if __name__ == '__main__':
    main()
