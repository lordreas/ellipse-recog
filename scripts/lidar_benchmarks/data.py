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


DATA = {'kitti': Kitti, 'nclt': Nclt, 'mulran': Mulran}


@functools.lru_cache(maxsize=None)
def dataset(name: str):
    return DATA[name]()
