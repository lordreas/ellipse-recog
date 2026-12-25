"""Same data as ours: the point cloud of a query built from exactly the scans that our accumulation row (method
``ours_ua``, docs/unified_method.md section B, ``lc.Accum``) reads for that query, for point-cloud baselines
(docs/baseline_segmap.md section 12). Ours keeps only the landmarks of these scans; a baseline gets their raw points.

Query side (no ground truth): the query scan i and one earlier scan of the same drive at every 10 m of travel back to
60 m (``lc.Accum.views``: STEP 10 m, LMAX 60 m, travel measured along the odometry), each moved into the frame of
scan i by the scan-to-scan GICP odometry that ours uses for the same run:
  task 'kgl' (KITTI stage 1), 'klc' (KITTI loop closure): ``lc.odometry`` of kitti_lc (kf/<seq>/rel.npy);
  task 'mlc' (MulRan loop closure): ``lc.odometry`` of mulran_lc (kf/<seq>/rel.npy);
  task 'xs' (MulRan across sessions, Sejong, NCLT, every xs.py control run): ``xs.odometry_at`` of <data>_xs
  (kf/<seq>/rel.npz; read as stored: steps that the file does not hold are the identity, as in ours).
rel[j] = T_{j <- j-1}; the pose of scan j in the drive frame is T_{0 <- j} = T_{0 <- j-1} rel[j]^-1 (as lc.Accum).

Map side: the map entries of ours (``data.keyframes``: one scan per 2 m of the map drive, the single-scan map of U).
Ours matches against single-scan entries. A baseline that needs an accumulated map gets, with ``map_cloud``, the
entry scan and its earlier views by the same 10 m / 60 m rule along the map drive, placed with the map poses of the
protocol (the poses every method's map uses).

Not reproduced: ours drops the oldest views when a query would exceed 2,000 landmarks (``lc.Accum.MAXQ``); that
depends on our extractor, so every view of the rule is returned (``provenance['views']``).

  c = SameData('kitti', '00', 'kgl'); pts, prov = c.query_cloud(3500)
  m = SameData('kitti', '00', 'map'); pts, prov = m.map_cloud(1200); m.entries()
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402

KEYFRAME_STEP = 2.0                 # data.keyframes default: the map entries of U


def odometry_file(data: str, seq: str, task: str) -> Path:
    # the odometry chosen for the run (lc.select_odo, --odo stored|A; review finding 3)
    if data == 'kitti' and task in ('kgl', 'klc'):
        return L.odo_path(L.out_root('kitti'), seq, 'npy')
    if task == 'mlc':
        return L.odo_path(L.out_root(data), seq, 'npy')
    if task == 'xs':
        return L.odo_path(X.out_root(data), seq, 'npz')
    raise ValueError(f'{data} {task}')


@functools.lru_cache(maxsize=32)
def load_odometry(path: str):
    """(rel, done): rel[j] = T_{j <- j-1}; done[j] = the file holds step j (rel.npy: all)."""
    f = Path(path)
    if f.suffix == '.npy':
        rel = np.load(f)
        return rel, np.ones(len(rel), bool)
    z = np.load(f)
    done = np.zeros(len(z['rel']), bool)
    done[z['done']] = True
    done[0] = True
    return z['rel'], done


def chain(rel: np.ndarray) -> np.ndarray:
    """T_{0 <- j} for every j (lc.Accum.__init__)."""
    P = np.tile(np.eye(4), (len(rel), 1, 1))
    for j in range(1, len(rel)):
        P[j] = P[j - 1] @ np.linalg.inv(rel[j])
    return P


def path_length(P: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]


class SameData:
    """Clouds of one drive. side = 'kgl' | 'klc' | 'mlc' | 'xs' (query side of that task) or 'map'."""

    def __init__(self, data: str, seq: str, side: str):
        self.D = Dm.dataset(data)
        self.data, self.seq, self.side = data, seq, side
        if side == 'map':
            self.P = self.D.poses(seq)
            self.src = 'map poses of the protocol'
            self.done = np.ones(len(self.P), bool)
        else:
            f = odometry_file(data, seq, side)
            rel, self.done = load_odometry(str(f))
            self.P = chain(rel)
            self.src = str(f)
        self.acc = SimpleNamespace(path=path_length(self.P), STEP=L.Accum.STEP, LMAX=L.Accum.LMAX)

    def views(self, i: int) -> list[int]:
        """Earlier frames of the rule (lc.Accum.views, the same code)."""
        return L.Accum.views(self.acc, int(i))

    def entries(self) -> np.ndarray:
        """Map entries of ours on this drive: one per 2 m (data.keyframes over every frame; ours' maps take the prefix
        of this list that lies before their limit)."""
        return Dm.keyframes(self.D.poses(self.seq), np.arange(self.D.n(self.seq)), KEYFRAME_STEP)

    def _cloud(self, i: int, scan=None):
        i = int(i)
        vs = self.views(i)
        Pi = np.linalg.inv(self.P[i])
        parts = [np.asarray(self.D.scan(self.seq, i) if scan is None else scan, np.float32)]
        T = {}
        for j in vs:
            Tij = Pi @ self.P[j]
            T[j] = Tij
            p = np.asarray(self.D.scan(self.seq, j), np.float64)
            parts.append((p @ Tij[:3, :3].T + Tij[:3, 3]).astype(np.float32))
        lo = min(vs) if vs else i
        missing = int((~self.done[lo + 1:i + 1]).sum())
        prov = dict(data=self.data, seq=self.seq, side=self.side, frame=i, views=[int(j) for j in vs],
                    travel_m=[round(float(self.acc.path[i] - self.acc.path[j]), 2) for j in vs],
                    points=[int(len(p)) for p in parts], transforms={int(j): T[j].tolist() for j in vs},
                    poses=self.src, odometry_steps_missing=missing)
        return np.ascontiguousarray(np.concatenate(parts)), prov

    def query_cloud(self, i: int, scan=None):
        """(N, 3) float32 points of the query scan and its views in the frame of scan i, and the provenance."""
        assert self.side != 'map', 'query side: give the task (kgl, klc, mlc, xs)'
        return self._cloud(i, scan)

    def map_cloud(self, i: int):
        """(N, 3) float32 points of map entry i and its earlier views (map poses), in the frame of scan i."""
        assert self.side == 'map'
        return self._cloud(i)

    def scans(self, i: int):
        """[(frame, T_i_frame or None)] without reading points (for callers that filter each scan first)."""
        Pi = np.linalg.inv(self.P[int(i)])
        return [(int(i), None)] + [(j, Pi @ self.P[j]) for j in self.views(i)]
