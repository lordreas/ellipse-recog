"""Data sets of the stage-2 LiDAR benchmarks (docs/lidar_benchmarks.md): scans, poses, frame lists.

Every data set gives, per sequence: the number of scans, the scan i as (N, 3) float32 points in a z-up sensor frame,
the time of each scan (s) and the ground-truth poses T_world_sensor (N, 4, 4) of a z-up world frame. Ground truth is
read only by the map builders and the evaluators.

- ``kitti``: KITTI odometry, SemanticKITTI poses (primary since 2026-12-03), scripts/kitti_baselines/kitti.py.
"""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
sys.path.insert(0, str(REPO / 'scripts' / 'kitti_baselines'))
sys.path.insert(0, str(REPO / 'src'))          # the package of this branch, not the main checkout's editable install
OUT = MAIN / 'data' / 'work' / 'demos' / 'lidar_benchmarks'


class Kitti:
    name = 'kitti'
    TEST = ('00', '02', '05', '06', '08')
    DEV = ('07', '09', '13', '15', '16', '18')
    NEG = ('03', '04', '10')
    CONTROL = {'00': '02', '02': '05', '05': '06', '06': '08', '08': '00', '07': '09', '09': '07',
               '13': '15', '15': '16', '16': '18', '18': '13', '03': '04', '04': '10', '10': '03'}

    def __init__(self):
        import kitti as K
        self.K = K

    def n(self, seq: str) -> int:
        return self.K.n_frames(seq)

    def scan(self, seq: str, i: int) -> np.ndarray:
        return self.K.scan(seq, int(i))

    def uid(self, seq: str, i: int) -> str:
        return f'kitti{seq}_{int(i)}'                      # the uid of stage 1 (shared landmark cache)

    @functools.lru_cache(maxsize=None)
    def poses(self, seq: str) -> np.ndarray:
        return self.K.poses(seq, 'semantic')

    @functools.lru_cache(maxsize=None)
    def times(self, seq: str) -> np.ndarray:
        return np.loadtxt(self.K.ROOT / 'sequences' / seq / 'times.txt').reshape(-1)

    ref_times = times          # reference time of a scan for repair A (lc.ref_times): the scan time, points not moved


class Nclt:
    """NCLT (Carlevaris-Bianco et al., IJRR 2016). ``velodyne_sync/<utime>.bin``: 8 bytes per point (uint16 x, y, z as
    value * 0.005 - 100 m, uint8 intensity, uint8 laser), "motion compensated ... and then recorded in the Segway body
    frame" (paper section 7.3; the devkit's project_vel_to_cam.py treats them as body points). Body and world frames:
    x forward / north, y right / east, z down (paper section 3); poses ``groundtruth_<s>.csv``: utime, x, y, z, roll,
    pitch, yaw (rad; H = Rz Ry Rx, devkit ssc_to_homo), one local frame for all sessions.

    Input of every method: the scan levelled with the roll and pitch of the MicroStrain IMU (``ms25_euler.csv``, sensor
    data, no ground truth; the IMU axes are the body axes, paper Table 4) and turned to z up (x forward, y left);
    points of raw value (0, 0, 0) and within 1 m of the body origin removed. Ground truth: the pose of this levelled
    z-up frame in the z-up world (x north, y west, z up), from the nearest ground-truth row (at most 50 ms away)."""
    name = 'nclt'
    ROOT = Path(os.environ.get('NCLT_ROOT', '/mnt/ugnas/Datasets/nclt'))
    MAP = '2012-01-15'
    TEST = ('2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28', '2012-11-16', '2013-02-23')
    DEV = ('2012-05-26', '2012-08-20')
    CONTROL_MAP = ('kitti', '00')                  # control: another place (the part A map of KITTI 00)
    F = np.diag([1.0, -1.0, -1.0])
    DT = np.dtype([('x', '<u2'), ('y', '<u2'), ('z', '<u2'), ('i', 'u1'), ('l', 'u1')])

    @staticmethod
    def ssc(r, p, h):
        """Rz(h) Ry(p) Rx(r) (devkit ssc_to_homo), angles in rad; vectorised (N,) -> (N, 3, 3)."""
        cr, sr, cp, sp, ch, sh = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(h), np.sin(h)
        R = np.empty((len(r), 3, 3))
        R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = ch * cp, -sh * cr + ch * sp * sr, sh * sr + ch * sp * cr
        R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = sh * cp, ch * cr + sh * sp * sr, -ch * sr + sh * sp * cr
        R[:, 2, 0], R[:, 2, 1], R[:, 2, 2] = -sp, cp * sr, cp * cr
        return R

    @functools.lru_cache(maxsize=None)
    def frames(self, s: str) -> dict:
        """utime, levelling rotation R_l_b (body to levelled, down convention) and T_W_u (ground truth) of every scan
        with ground truth and IMU within 50 ms; cached under OUT/nclt/<s>/frames.npz."""
        f = OUT / 'nclt' / s / 'frames.npz'
        if f.exists():
            return dict(np.load(f))
        import pandas as pd
        ut = np.sort(np.array([int(x[:-4]) for x in os.listdir(self.ROOT / s / 'velodyne_sync') if x.endswith('.bin')]))
        g = pd.read_csv(self.ROOT / 'ground_truth' / f'groundtruth_{s}.csv', header=None, na_values=['-nan', 'nan'],
                        low_memory=False).apply(pd.to_numeric, errors='coerce').dropna().to_numpy()
        e = pd.read_csv(self.ROOT / s / 'ms25_euler.csv', header=None).to_numpy()

        def nearest(t, ts):
            k = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
            k = np.where(np.abs(ts[k - 1] - t) <= np.abs(ts[k] - t), k - 1, k)
            return k, np.abs(ts[k] - t)
        kg, dg = nearest(ut, g[:, 0])
        ke, de = nearest(ut, e[:, 0])
        ok = (dg <= 5e4) & (de <= 5e4)
        ut, kg, ke = ut[ok], kg[ok], ke[ok]
        R_w_b = self.ssc(g[kg, 4], g[kg, 5], g[kg, 6])
        R_l_b = self.ssc(e[ke, 1], e[ke, 2], np.zeros(len(ke)))
        T = np.tile(np.eye(4), (len(ut), 1, 1))
        T[:, :3, :3] = self.F @ R_w_b @ np.transpose(R_l_b, (0, 2, 1)) @ self.F      # T_W_u = F4 T_w_b T_b_l F4
        T[:, :3, 3] = g[kg, 1:4] @ self.F
        out = dict(utime=ut, R_l_b=R_l_b, T=T)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **out)
        return out

    def n(self, s: str) -> int:
        return len(self.frames(s)['utime'])

    def raw(self, s: str, i: int) -> np.ndarray:
        """Body-frame points (down convention), invalid and near points removed."""
        a = np.fromfile(self.ROOT / s / 'velodyne_sync' / f'{int(self.frames(s)["utime"][i])}.bin', self.DT)
        r = np.stack([a['x'], a['y'], a['z']], 1)
        p = r.astype(np.float64) * 0.005 - 100.0
        keep = ~(r == 0).all(1) & (np.linalg.norm(p, axis=1) > 1.0)
        return p[keep]

    def scan(self, s: str, i: int) -> np.ndarray:
        return (self.raw(s, i) @ (self.F @ self.frames(s)['R_l_b'][i]).T).astype(np.float32)

    def uid(self, s: str, i: int) -> str:
        return f'ncltL_{s}_{int(self.frames(s)["utime"][i])}'

    def poses(self, s: str) -> np.ndarray:
        return self.frames(s)['T']

    def times(self, s: str) -> np.ndarray:
        return self.frames(s)['utime'] / 1e6

    ref_times = times          # reference time of a scan for repair A (lc.ref_times): the scan time, points not moved

    @functools.lru_cache(maxsize=None)
    def sampled(self, s: str, step: float = 1.0) -> np.ndarray:
        """Frames every ``step`` metres of travel (queries and map entries of the baselines; selection only)."""
        return keyframes(self.poses(s), np.arange(self.n(s)), step)


class Mulran:
    """MulRan (Kim et al., ICRA 2020). ``Ouster/<stamp ns>.bin``: float32 x, y, z, intensity (OS1-64, 64 x 1024, no
    return = 0), sensor frame, upright; ``global_pose.csv``: stamp, T_world_base (3 x 4 row-major, UTM). Extrinsic
    T_base_ouster from the official calibration file ``calib/base2ouster/calib_base2outer.txt`` of the MulRan download
    page (https://sites.google.com/view/mulran-pr/download, link "Base to Ouster OS1-64"): x 1.7042 m, y -0.021 m,
    z 1.8047 m, roll 0.0001 deg, pitch 0.0003 deg, yaw 179.6654 deg (R = Rz Ry Rx). Input: the scan as recorded, points
    of no return and within 1 m removed. Ground truth: T_world_ouster at the scan stamp (translation interpolated
    linearly, rotation by slerp; scans more than 50 ms outside the pose stamps dropped), the world shifted by a fixed
    offset per place (first pose of <place>01, rounded to 1 m) so numbers stay small."""
    name = 'mulran'
    ROOT = Path(os.environ.get('MULRAN_ROOT', '/mnt/ugnas/Datasets/mulran'))
    CALIB = (1.7042, -0.021, 1.8047, 0.0001, 0.0003, 179.6654)
    LC_TEST = ('KAIST01', 'KAIST02', 'KAIST03', 'DCC03', 'Riverside02')
    LC_DEV = ('Riverside03',)
    XS_TEST = (('DCC01', 'DCC02'), ('Riverside01', 'Riverside02'))    # the across-sessions set of every stored table
    # Sejong is a test set of its own (docs/baseline_scale.md section 5, sejong_eval.py): its runs of ours and of
    # BEVPlace++ are stored in query chunks, so the readers of XS_TEST would take it for some methods only.
    XS_SEJONG = (('Sejong01', 'Sejong02'),)
    XS_DEV = (('Riverside01', 'Riverside03'),)
    SKIPPED = ()                  # Sejong01 / 02 on disk since 2026-12-09 (docs/benchmark_datasets.md)

    @staticmethod
    def place(s: str) -> str:
        return s.rstrip('0123456789')

    def control_map(self, s: str):
        return ('mulran', {'KAIST': 'DCC01', 'DCC': 'Riverside01', 'Riverside': 'DCC01', 'Sejong': 'DCC01'}[self.place(s)])

    @functools.cached_property
    def T_base_ouster(self) -> np.ndarray:
        x, y, z, r, p, h = self.CALIB
        T = np.eye(4)
        T[:3, :3] = Nclt.ssc(np.radians([r]), np.radians([p]), np.radians([h]))[0]
        T[:3, 3] = (x, y, z)
        return T

    @functools.lru_cache(maxsize=None)
    def origin(self, place: str) -> np.ndarray:
        with open(self.ROOT / f'{place}01' / 'global_pose.csv') as f:
            v = np.array(f.readline().split(','), float)
        return np.round(v[[4, 8, 12]])

    @functools.lru_cache(maxsize=None)
    def frames(self, s: str) -> dict:
        f = OUT / 'mulran' / s / 'frames.npz'
        if f.exists():
            return dict(np.load(f))
        from scipy.spatial.transform import Rotation, Slerp
        st = np.loadtxt(self.ROOT / s / 'ouster_front_stamp.csv', dtype=np.int64).reshape(-1)
        ok = np.array([(self.ROOT / s / 'Ouster' / f'{t}.bin').exists() and
                       (self.ROOT / s / 'Ouster' / f'{t}.bin').stat().st_size == 1048576 for t in st])
        st = st[ok]
        g = np.loadtxt(self.ROOT / s / 'global_pose.csv', delimiter=',')
        gt = g[:, 0].astype(np.int64)
        keep = (st >= gt[0] - 50_000_000) & (st <= gt[-1] + 50_000_000)
        st = st[keep]
        tt = np.clip((st - gt[0]) / 1e9, 0, (gt[-1] - gt[0]) / 1e9)
        tg = (gt - gt[0]) / 1e9
        M = g[:, 1:].reshape(-1, 3, 4)
        R = Rotation.from_matrix(M[:, :, :3])
        T = np.tile(np.eye(4), (len(st), 1, 1))
        T[:, :3, :3] = Slerp(tg, R)(tt).as_matrix()
        T[:, :3, 3] = np.stack([np.interp(tt, tg, M[:, k, 3]) for k in range(3)], 1) - self.origin(self.place(s))
        T = T @ self.T_base_ouster
        out = dict(stamp=st, T=T)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **out)
        return out

    def n(self, s: str) -> int:
        return len(self.frames(s)['stamp'])

    def scan(self, s: str, i: int) -> np.ndarray:
        p = np.fromfile(self.ROOT / s / 'Ouster' / f'{int(self.frames(s)["stamp"][i])}.bin', np.float32).reshape(-1, 4)
        p = p[:, :3]
        return p[np.linalg.norm(p, axis=1) > 1.0]

    def uid(self, s: str, i: int) -> str:
        return f'mulran_{s}_{int(self.frames(s)["stamp"][i])}'

    def poses(self, s: str) -> np.ndarray:
        return self.frames(s)['T']

    def times(self, s: str) -> np.ndarray:
        return self.frames(s)['stamp'] / 1e9

    ref_times = times          # reference time of a scan for repair A (lc.ref_times): the scan time, points not moved

    @functools.lru_cache(maxsize=None)
    def sampled(self, s: str, step: float = 1.0) -> np.ndarray:
        return keyframes(self.poses(s), np.arange(self.n(s)), step)


class Helipr:
    """HeLiPR (Jung et al., IJRR 2024), Ouster OS2-128 only; the held-out test (docs/proof/heldout_protocol.md, version
    1; loader checks: docs/proof/heldout_loader.md). ``<seq>/LiDAR/Ouster.tar.*`` unpacked beside the archive into
    ``<seq>/LiDAR/unpacked/Ouster/<stamp ns>.bin``: 26 bytes per point, x, y, z, intensity (float32), t (uint32, ns from
    the scan start), reflectivity, ring, ambient (uint16); measured on the sample Roundabout01: no point at (0, 0, 0)
    (points without return are left out of the file), 128 rings, ring 0 the highest beam, per-point t 0-100 ms (raw
    scan, not de-skewed). ``LiDAR_GT/Ouster_gt.txt``: stamp (ns), x, y, z, qx, qy, qz, qw; the pose of the Ouster frame
    in the local frame of the place (protocol section 5; frame check on the sample in heldout_loader.md).

    Input of every method: the scan as recorded in the Ouster frame (protocol section 4: no de-skew, no levelling),
    points at (0, 0, 0) and within 1 m removed (the MulRan rule). Ground truth: T_world_ouster at the scan stamp, the
    truth row with the same stamp, else translation interpolated linearly and rotation by slerp; scans more than 50 ms
    outside the truth stamps dropped (the MulRan rule). Reference time of repair A: the file stamp.

    ``FOREIGN``: query sessions of another data set run against a HeLiPR map (the other-place control queries of the
    protocol, section 3: every 10th MulRan DCC02 query against the Town01 map); every method call is passed to that
    data set unchanged (same scans, same uid, so the same landmark files)."""
    name = 'helipr'
    ROOT = Path(os.environ.get('HELIPR_ROOT', '/mnt/ugnas/Datasets/helipr'))
    MAP = 'Town01'
    TEST = ('Town02',)
    XS_TEST = (('Town01', 'Town02'),)
    XS_DEV = ()
    SCANS = Path('LiDAR') / 'unpacked' / 'Ouster'
    TRUTH = Path('LiDAR_GT') / 'Ouster_gt.txt'
    DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4'), ('t', '<u4'), ('refl', '<u2'), ('ring', '<u2'),
                   ('amb', '<u2')])
    MAX_DT_NS = 50_000_000
    FOREIGN = {'DCC02': 'mulran'}
    ORIENT_DIR = Path(os.environ.get('HELDOUT_ORIENT_DIR', REPO / 'docs' / 'proof' / 'heldout_orient'))

    def __init__(self, orient: bool | str | None = None):
        """``orient``: correction of the truth rotation (docs/proof/heldout_orient.md, red-team section 5, T2-T6);
        default from ``HELIPR_ORIENT``, default OFF. Values: 'off' (or False, '0'): the truth exactly as stored;
        'rule': per sequence exactly what ``scripts/proof/heldout_orient.py decide`` wrote to
        ``ORIENT_DIR/<seq>_mode.json`` (outcome 'flip': ZYX pitch of every truth rotation negated, then times C;
        'correct': times C; C = Rz(yaw) Ry(pitch) from the file's named fields, roll 0). Outcome 'stop' raises: the
        chain then runs with the option off (protocol version 1). Nothing else is changed; positions never."""
        v = os.environ.get('HELIPR_ORIENT', 'off') if orient is None else orient
        v = {False: 'off', '0': 'off'}.get(v, v)
        if v not in ('off', 'rule'):
            raise ValueError(f'HELIPR_ORIENT / orient must be off or rule, not {v!r}')
        self.orient = v

    def orient_mode(self, s: str) -> dict:
        """The decision of ``heldout_orient.py decide`` for sequence s: outcome and C (roll 0), checked against the
        named fields of the file."""
        import json
        f = Path(self.ORIENT_DIR) / f'{s}_mode.json'
        if not f.exists():
            raise FileNotFoundError(f'HELIPR_ORIENT is {self.orient} but {f} does not exist')
        m = json.loads(f.read_text())
        if m.get('outcome') not in ('flip', 'correct'):
            raise ValueError(f'{f}: outcome {m.get("outcome")!r}; only flip or correct change the truth (stop: run '
                             'with HELIPR_ORIENT=off)')
        C = orient_matrix(float(m['C_pitch_deg']), float(m['C_yaw_deg']))
        if not np.allclose(C, np.asarray(m['C'], np.float64), atol=1e-12, rtol=0):
            raise ValueError(f'{f}: C does not equal Rz(C_yaw_deg) Ry(C_pitch_deg)')
        return dict(outcome=m['outcome'], C=C)

    def control_map(self, s: str):
        return ('mulran', 'DCC01')         # protocol section 3: every 10th Town02 query against the MulRan DCC01 map

    def _other(self, s: str):
        return dataset(self.FOREIGN[s]) if s in self.FOREIGN else None

    @functools.lru_cache(maxsize=None)
    def frames(self, s: str) -> dict:
        """stamp (ns), T (T_world_ouster) of every scan with truth, and the count of scans dropped; cached under
        OUT/helipr/<s>/frames.npz."""
        f = OUT / 'helipr' / s / 'frames.npz'
        if f.exists():
            return dict(np.load(f))
        from scipy.spatial.transform import Rotation, Slerp
        d = self.ROOT / s / self.SCANS
        names = [x for x in os.listdir(d) if x.endswith('.bin') and x[:-4].isdigit()]
        st = np.sort(np.array([int(x[:-4]) for x in names], np.int64))
        ok = np.array([(d / f'{t}.bin').stat().st_size % self.DT.itemsize == 0 and
                       (d / f'{t}.bin').stat().st_size > 0 for t in st], bool)
        n_files, st = len(st), st[ok]
        gt = np.loadtxt(self.ROOT / s / self.TRUTH, usecols=0, dtype=np.int64, ndmin=1)   # stamps: int64 (> 2^53)
        g = np.loadtxt(self.ROOT / s / self.TRUTH, usecols=range(1, 8), dtype=np.float64, ndmin=2)
        o = np.argsort(gt, kind='stable')
        gt, g = gt[o], g[o]
        keep = (st >= gt[0] - self.MAX_DT_NS) & (st <= gt[-1] + self.MAX_DT_NS)
        st = st[keep]
        tt = np.clip((st - gt[0]) / 1e9, 0, (gt[-1] - gt[0]) / 1e9)
        tg = (gt - gt[0]) / 1e9
        R = Rotation.from_quat(g[:, 3:7])                  # scalar last: qx, qy, qz, qw
        T = np.tile(np.eye(4), (len(st), 1, 1))
        if len(gt) > 1:
            T[:, :3, :3] = Slerp(tg, R)(tt).as_matrix()
            T[:, :3, 3] = np.stack([np.interp(tt, tg, g[:, k]) for k in range(3)], 1)
        else:
            T[:, :3, :3], T[:, :3, 3] = R.as_matrix()[0], g[0, :3]
        k = np.searchsorted(gt, st)                        # the truth row with the same stamp, where there is one
        k = np.minimum(k, len(gt) - 1)
        same = gt[k] == st
        T[same, :3, :3] = R[k[same]].as_matrix()
        T[same, :3, 3] = g[k[same], :3]
        out = dict(stamp=st, T=T, same=same, n_files=np.int64(n_files), n_bad_size=np.int64((~ok).sum()),
                   n_outside=np.int64((~keep).sum()))
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **out)
        return out

    def n(self, s: str) -> int:
        o = self._other(s)
        return o.n(s) if o else len(self.frames(s)['stamp'])

    def raw(self, s: str, i: int) -> np.ndarray:
        """The records of scan i as stored (structured array, dtype DT)."""
        return np.fromfile(self.ROOT / s / self.SCANS / f'{int(self.frames(s)["stamp"][i])}.bin', self.DT)

    def _keep(self, a):
        p = np.stack([a['x'], a['y'], a['z']], 1)
        return p, ~(p == 0).all(1) & (np.linalg.norm(p, axis=1) > 1.0)

    def scan(self, s: str, i: int) -> np.ndarray:
        o = self._other(s)
        if o:
            return o.scan(s, i)
        p, k = self._keep(self.raw(s, i))
        return np.ascontiguousarray(p[k], np.float32)

    def scan4(self, s: str, i: int) -> np.ndarray:
        """(N, 4) float32: x, y, z as ``scan`` and the intensity column (UniLGL reader, scripts/unilgl/readers.py)."""
        o = self._other(s)
        if o:                                              # the MulRan branch of readers.scan4
            p = np.fromfile(o.ROOT / s / 'Ouster' / f'{int(o.frames(s)["stamp"][i])}.bin', np.float32).reshape(-1, 4)
            return np.ascontiguousarray(p[np.linalg.norm(p[:, :3], axis=1) > 1.0])
        a = self.raw(s, i)
        p, k = self._keep(a)
        return np.ascontiguousarray(np.column_stack([p[k], a['i'][k]]), np.float32)

    def scan_path(self, s: str, i: int) -> Path:
        return self.ROOT / s / self.SCANS / f'{int(self.frames(s)["stamp"][i])}.bin'

    def uid(self, s: str, i: int) -> str:
        o = self._other(s)
        return o.uid(s, i) if o else f'helipr_{s}_{int(self.frames(s)["stamp"][i])}'

    def poses(self, s: str) -> np.ndarray:
        o = self._other(s)
        if o:
            return o.poses(s)
        T = self.frames(s)['T']
        if self.orient == 'off':
            return T
        m = self.orient_mode(s)
        return apply_orient(T, m['outcome'], m['C'])

    def times(self, s: str) -> np.ndarray:
        o = self._other(s)
        return o.times(s) if o else self.frames(s)['stamp'] / 1e9

    def ref_times(self, s: str) -> np.ndarray:
        """Reference time of a scan for repair A (lc.ref_times): the file stamp (protocol section 4), points not moved."""
        o = self._other(s)
        return o.ref_times(s) if o else self.times(s)

    @functools.lru_cache(maxsize=None)
    def sampled(self, s: str, step: float = 1.0) -> np.ndarray:
        o = self._other(s)
        return o.sampled(s, step) if o else keyframes(self.poses(s), np.arange(self.n(s)), step)


def rot_zyx(yaw, pitch, roll):
    """R = Rz(yaw) Ry(pitch) Rx(roll), angles in radians (arrays broadcast); numpy only (every environment)."""
    yaw, pitch, roll = (np.asarray(v, np.float64) for v in (yaw, pitch, roll))
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    R = np.empty(np.broadcast(yaw, pitch, roll).shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -sp, cp * sr, cp * cr
    return R


def zyx_angles(R):
    """yaw, pitch, roll (radians) of R = Rz(yaw) Ry(pitch) Rx(roll)."""
    R = np.asarray(R, np.float64)
    return (np.arctan2(R[..., 1, 0], R[..., 0, 0]), np.arcsin(np.clip(-R[..., 2, 0], -1, 1)),
            np.arctan2(R[..., 2, 1], R[..., 2, 2]))


def negate_pitch(R):
    """The ZYX pitch of every rotation negated (yaw and roll kept)."""
    y, p, r = zyx_angles(R)
    return rot_zyx(y, -p, r)


def orient_matrix(pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """C = Rz(yaw) Ry(pitch), roll 0 (red-team section 5, T4)."""
    return rot_zyx(np.radians(yaw_deg), np.radians(pitch_deg), 0.0)


def apply_orient(T: np.ndarray, outcome: str, C: np.ndarray) -> np.ndarray:
    """The truth-rotation rule on poses T (N, 4, 4): 'flip' = pitch negated then times C; 'correct' = times C. Positions
    unchanged. The one implementation used by the loader and by heldout_orient.py (decide, check)."""
    if outcome not in ('flip', 'correct'):
        raise ValueError(outcome)
    T = np.array(T, np.float64, copy=True)
    R = negate_pitch(T[:, :3, :3]) if outcome == 'flip' else T[:, :3, :3]
    T[:, :3, :3] = R @ np.asarray(C, np.float64)
    return T


def keyframes(P: np.ndarray, frames: np.ndarray, step: float = 2.0) -> np.ndarray:
    """One frame per ``step`` metres of travel along ``frames`` (the Boreas rule of our maps; map builder only)."""
    p = P[frames, :3, 3]
    keep, acc = [0], 0.0
    for i in range(1, len(p)):
        acc += np.linalg.norm(p[i] - p[i - 1])
        if acc >= step:
            keep.append(i)
            acc = 0.0
    return np.asarray(frames)[keep]


DATA = {'kitti': Kitti, 'nclt': Nclt, 'mulran': Mulran, 'helipr': Helipr}


@functools.lru_cache(maxsize=None)
def dataset(name: str):
    return DATA[name]()
