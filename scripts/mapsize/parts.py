"""Distractor sources of the map-size study (docs/lidar_benchmarks.md part D) besides KITTI, MulRan and NCLT
(scripts/lidar_benchmarks/data.py): Boreas, Wild-Places, Oxford Spires (development sites only). Same interface:
n, scan (float32, z up), poses (ground truth, map builder only), uid, times, sampled.

- ``boreas``: ``lidar/<stamp us>.bin`` (float32 x, y, z, i, r, t), poses of ``applanix/lidar_poses.csv`` (T_enu_lidar);
  the car LiDAR is upright, the scan is used as recorded (no de-skew; distractor maps only).
- ``wildplaces``: ``Clouds_downsampled/<t>.bin`` (float32 x, y, z, i; the submap in the frame of its pose),
  ``submap_poses.csv`` (t, x, y, z, qx, qy, qz, qw); hand-held, so the cloud is levelled with the roll and pitch of
  its pose (map builder: ground truth allowed).
- ``spires``: the sequences of the development sites Christ Church, Keble College and Observatory Quarter only (the
  locked sites Blenheim Palace, Bodleian Library, New College are never read); scans de-skewed by the IMU, levelled
  with the roll and pitch of the ground-truth pose.
"""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import data as Dm  # noqa: E402

T9 = Path('/media/leonard/T9/ellipse-recog')


def level(T: np.ndarray):
    """(R_rp, T_level): R_rp removes roll and pitch of T (p_level = R_rp p); T_level = [Rz(yaw) | t]."""
    R = T[..., :3, :3]
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.zeros(R.shape)
    Rz[..., 0, 0], Rz[..., 0, 1], Rz[..., 1, 0], Rz[..., 1, 1], Rz[..., 2, 2] = c, -s, s, c, 1.0
    R_rp = np.swapaxes(Rz, -1, -2) @ R
    Tl = T.copy()
    Tl[..., :3, :3] = Rz
    return R_rp, Tl


class Boreas:
    name = 'boreas'
    ROOT = Path(os.environ.get('BOREAS_ROOT', T9 / 'boreas'))
    SEQS = tuple(sorted(p.name for p in ROOT.glob('boreas-*') if (p / 'applanix' / 'lidar_poses.csv').exists()))

    @functools.lru_cache(maxsize=None)
    def frames(self, s):
        f = Dm.OUT / 'mapsize_src' / 'boreas' / s / 'frames.npz'
        if f.exists():
            return dict(np.load(f))
        from ellipse_recog.boreas.sequence import PoseTable
        pt = PoseTable.load(self.ROOT / s / 'applanix' / 'lidar_poses.csv')
        have = {int(p.stem) for p in (self.ROOT / s / 'lidar').glob('*.bin')}
        ok = np.array([int(t) in have for t in pt.stamps])
        out = dict(stamp=pt.stamps[ok], T=pt.T[ok])
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **out)
        return out

    def n(self, s):
        return len(self.frames(s)['stamp'])

    def scan(self, s, i):
        p = np.fromfile(self.ROOT / s / 'lidar' / f'{int(self.frames(s)["stamp"][i])}.bin', np.float32).reshape(-1, 6)
        p = p[:, :3]
        return p[np.linalg.norm(p, axis=1) > 2.0]

    def uid(self, s, i):
        return f'boreasD_{s}_{int(self.frames(s)["stamp"][i])}'

    def poses(self, s):
        return self.frames(s)['T']

    def times(self, s):
        return self.frames(s)['stamp'] / 1e6

    @functools.lru_cache(maxsize=None)
    def sampled(self, s, step=1.0):
        return Dm.keyframes(self.poses(s), np.arange(self.n(s)), step)


class WildPlaces:
    name = 'wildplaces'
    ROOT = T9 / 'datasets' / 'wild_places'
    if not ROOT.exists():                       # moved to the lab NAS (2026-12-20)
        ROOT = Path('/mnt/ugnas/Datasets/wild_places')
    SEQS = ('K-01', 'K-02', 'K-03', 'K-04', 'V-01', 'V-02', 'V-03', 'V-04')

    @functools.lru_cache(maxsize=None)
    def frames(self, s):
        from scipy.spatial.transform import Rotation
        m = np.loadtxt(self.ROOT / s / 'submap_poses.csv', delimiter=',', skiprows=1, dtype=str)
        names = m[:, 0]
        v = m[:, 1:].astype(np.float64)
        T = np.tile(np.eye(4), (len(v), 1, 1))
        T[:, :3, :3] = Rotation.from_quat(v[:, 3:7]).as_matrix()
        T[:, :3, 3] = v[:, :3]
        R_rp, Tl = level(T)
        return dict(names=names, R_rp=R_rp, T=Tl, t=names.astype(np.float64))

    def n(self, s):
        return len(self.frames(s)['names'])

    def scan(self, s, i):
        f = self.frames(s)
        p = np.fromfile(self.ROOT / s / 'Clouds_downsampled' / f'{f["names"][i]}.bin', np.float32).reshape(-1, 4)[:, :3]
        return (p.astype(np.float64) @ f['R_rp'][i].T).astype(np.float32)

    def uid(self, s, i):
        return f'wpD_{s}_{self.frames(s)["names"][i]}'

    def poses(self, s):
        return self.frames(s)['T']

    def times(self, s):
        return self.frames(s)['t']

    @functools.lru_cache(maxsize=None)
    def sampled(self, s, step=1.0):
        return Dm.keyframes(self.poses(s), np.arange(self.n(s)), step)


SPIRES_SITES = ('christ-church', 'keble-college', 'observatory-quarter')        # development sites only
SPIRES_SEQ = T9 / 'datasets' / 'oxford_spires' / 'sequences'
if not SPIRES_SEQ.exists():                    # moved to the lab NAS (2026-12-20)
    SPIRES_SEQ = Path('/mnt/ugnas/Datasets/oxford_spires/sequences')


class Spires:
    name = 'spires'
    SITES = SPIRES_SITES
    ROOT = SPIRES_SEQ
    SEQS = tuple(sorted(p.name for p in SPIRES_SEQ.iterdir()
                        if any(p.name.endswith(f'{x}-{k:02d}') for x in SPIRES_SITES for k in range(1, 10))
                        and (p / 'processed' / 'trajectory' / 'gt-tum.txt').exists()))     # with ground truth only

    @functools.lru_cache(maxsize=None)
    def seq(self, s):
        assert any(x in s for x in self.SITES), s                                   # never a locked site
        from ellipse_recog.spires import SpiresSequence
        return SpiresSequence(s, self.ROOT.parent)

    @functools.lru_cache(maxsize=None)
    def frames(self, s):
        q = self.seq(s)
        T = q.gt_T_world_lidar(q.times)
        ok = np.isfinite(T).all(axis=(1, 2))
        R_rp, Tl = level(T[ok])
        return dict(k=np.flatnonzero(ok), R_rp=R_rp, T=Tl, t=q.times[ok])

    def n(self, s):
        return len(self.frames(s)['k'])

    def scan(self, s, i):
        f = self.frames(s)
        p = self.seq(s).points(int(f['k'][i])).astype(np.float64)
        p = p[np.linalg.norm(p, axis=1) > 1.0]
        return (p @ f['R_rp'][i].T).astype(np.float32)

    def uid(self, s, i):
        return f'spiresD_{s}_{int(self.frames(s)["k"][i])}'

    def poses(self, s):
        return self.frames(s)['T']

    def times(self, s):
        return self.frames(s)['t']

    @functools.lru_cache(maxsize=None)
    def sampled(self, s, step=1.0):
        return Dm.keyframes(self.poses(s), np.arange(self.n(s)), step)


class DigiForests:
    """DigiForests ground scans (``<plot>/raw/<split>/<month>/<exp>/ground_clouds/*.pcd``, SLAM poses of
    ``poses.txt``; the sessions of one plot share one frame). Sequence name ``<plot>_<month>_<exp>``. Distractor maps
    and the forest bench (docs/baseline_scale.md): the cloud is levelled with the roll and pitch of its pose (map
    builder only); a query is levelled from its own ground (``scan_query``, no pose)."""
    name = 'digiforests'
    ROOT = Dm.MAIN / 'data' / 'datasets' / 'digiforests'
    PATHS = {f'{p.parent.parent.parent.parent.parent.name}_{p.parent.parent.name}_{p.parent.name}': p.parent
             for p in sorted(ROOT.glob('*/raw/*/*/*/poses.txt'))}
    SEQS = tuple(sorted(PATHS))

    @functools.lru_cache(maxsize=None)
    def frames(self, s):
        sys.path.insert(0, str(HERE.parent / 'forest'))
        from digiforests import read_poses
        d = self.PATHS[s]
        stamps, T = read_poses(d / 'poses.txt')
        files = sorted((d / 'ground_clouds').glob('*.pcd'))
        st = np.array([int(f.stem.split('_')[1]) + int(f.stem.split('_')[2]) * 1e-9 for f in files])
        m = np.array([int(np.argmin(np.abs(stamps - t))) for t in st])
        ok = np.abs(stamps[m] - st) <= 0.01
        R_rp, Tl = level(T[m][ok])
        return dict(files=[f for f, o in zip(files, ok) if o], R_rp=R_rp, T=Tl, T_raw=T[m][ok], t=st[ok])

    def n(self, s):
        return len(self.frames(s)['files'])

    def raw(self, s, i):
        sys.path.insert(0, str(HERE.parent / 'forest'))
        from digiforests import load_xyz
        p = load_xyz(self.frames(s)['files'][int(i)])
        return p[np.linalg.norm(p, axis=1) > 1.0]

    def scan(self, s, i):
        return (self.raw(s, i) @ self.frames(s)['R_rp'][int(i)].T).astype(np.float32)

    def uid(self, s, i):
        return f'dfD_{s}_{self.frames(s)["files"][int(i)].stem}'

    def poses(self, s):
        return self.frames(s)['T']

    def times(self, s):
        return self.frames(s)['t']

    @functools.lru_cache(maxsize=None)
    def sampled(self, s, step=1.0):
        return Dm.keyframes(self.poses(s), np.arange(self.n(s)), step)


class Av2:
    """Argoverse 2 LiDAR (docs/baseline_scale.md section 4; scripts/baseline_scale/av2.py): a sequence = a batch of
    selected logs of one city (av2/seq/<seq>.npz: log, stamp, pose city <- sensor, step, up-lidar shift). The scan is
    the sweep of both 32-beam scanners in the ego frame, shifted to the up-lidar origin (z up), points beyond 2 m;
    the raw sweeps exist only while the parts of the batch are written (av2/raw/<seq>)."""
    name = 'av2'
    ROOT = Dm.MAIN / 'data' / 'work' / 'demos' / 'baseline_scale' / 'av2'

    @property
    def SEQS(self):
        return tuple(sorted(p.stem for p in (self.ROOT / 'seq').glob('*.npz')))

    @functools.lru_cache(maxsize=None)
    def frames(self, s):
        return dict(np.load(self.ROOT / 'seq' / f'{s}.npz'))

    def n(self, s):
        return len(self.frames(s)['stamp'])

    def scan(self, s, i):
        import pyarrow.feather as pf
        f = self.frames(s)
        log = str(f['log'][i]).rstrip('/').split('/')[-1]
        t = pf.read_table(self.ROOT / 'raw' / s / f'{log}_{int(f["stamp"][i])}.feather', columns=['x', 'y', 'z'])
        p = np.c_[t['x'].to_numpy(), t['y'].to_numpy(), t['z'].to_numpy()].astype(np.float64) - f['shift'][i]
        return p[np.linalg.norm(p[:, :2], axis=1) > 2.0].astype(np.float32)

    def uid(self, s, i):
        f = self.frames(s)
        return f'av2_{str(f["log"][i]).rstrip("/").split("/")[-1]}_{int(f["stamp"][i])}'

    def poses(self, s):
        return self.frames(s)['T']

    def times(self, s):
        return self.frames(s)['stamp'] / 1e9

    def sampled(self, s, step=1.0):
        return np.arange(self.n(s))


SRC = {'boreas': Boreas, 'wildplaces': WildPlaces, 'spires': Spires, 'digiforests': DigiForests, 'av2': Av2}


@functools.lru_cache(maxsize=None)
def source(name: str):
    return SRC[name]() if name in SRC else Dm.dataset(name)


def sequences(name: str) -> tuple:
    if name == 'kitti':
        return tuple(f'{k:02d}' for k in range(22))
    if name == 'mulran':
        return ('DCC01', 'DCC02', 'DCC03', 'KAIST01', 'KAIST02', 'KAIST03', 'Riverside01', 'Riverside02', 'Riverside03')
    if name == 'nclt':
        return ('2012-01-15', '2012-02-04', '2012-03-17', '2012-05-26', '2012-06-15', '2012-08-20', '2012-09-28',
                '2012-11-16', '2013-02-23', '2013-04-05')
    return SRC[name]().SEQS if name == 'av2' else SRC[name].SEQS
