"""Tree observations of TreeLoc++ (exported by ``export_frames``) and the TreeLoc++ evaluation sets.

A frame holds the trees TreeLoc++ uses for that frame, in the frame's levelled body frame
(``p_lev = A @ p_body``, A from the stem axes, no ground truth). The trajectory pose T (ground truth of
Wild-Places) maps the body frame to the world frame, so ``p_world = T @ inv(A) @ p_lev``.

Query sets follow ``src/eval.cpp`` of TreeLoc++:
- inter: query frames inside the Wild-Places test polygons; true map frames = map frames within 5 m (XY);
  queries without a true map frame are "not in map" (TreeLoc++ skips them);
- intra: candidates are frames with index < i - 50; true = within 5 m (XY).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
FOREST = REPO / 'data' / 'work' / 'demos' / 'forest'

# TreeLoc++ src/eval.cpp: WildVTestPolygons / WildKTestPolygons (world XY)
WILD_V_POLYGONS = [
    [(-468.0, -82.0), (-468.0, 44.0), (-314.0, 44.0), (-305.0, 12.0), (-192.0, 44.0), (-192.0, -82.0)],
    [(-78.0, -171.0), (-78.0, -215.0), (-305.0, -215.0), (-305.0, -171.0)],
    [(-62.0, 70.0), (95.0, 70.0), (142.0, 0.0), (140.0, -142.0), (-62.0, -142.0)],
]
WILD_K_POLYGONS = [
    [(-150.0, 8.0), (300.0, 8.0), (300.0, -210.0), (-150.0, -210.0)],
    [(-215.0, 618.0), (-74.0, 618.0), (-74.0, 423.0), (-215.0, 423.0)],
    [(-513.0, 300.0), (-513.0, 37.0), (-321.0, 37.0), (-321.0, 300.0)],
]


def point_in_polygon(p, poly) -> bool:
    """Same crossing rule as TreeLoc++ ``PointInPolygon``."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        pi, pj = poly[i], poly[j]
        if (pi[1] > p[1]) != (pj[1] > p[1]):
            if p[0] < (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1] + 1e-12) + pi[0]:
                inside = not inside
        j = i
    return inside


def in_test_polygons(xy, polygons=WILD_V_POLYGONS) -> np.ndarray:
    return np.array([any(point_in_polygon(p, poly) for poly in polygons) for p in np.asarray(xy)])


@dataclass
class Session:
    name: str
    index: np.ndarray        # (F,) frame index
    T: np.ndarray            # (F, 4, 4) trajectory pose (body -> world), ground truth
    A: np.ndarray            # (F, 4, 4) levelling transform (body -> levelled), from the stem axes
    trees: list              # per frame: (n, 3) tree positions in the levelled frame
    dbh: list                # per frame: (n,)
    rec: list                # per frame: (n,) reconstructed flag

    @property
    def xy(self) -> np.ndarray:
        return self.T[:, :2, 3]

    def pose_lev(self, k: int) -> np.ndarray:
        """Levelled frame -> world (the true pose of a query made of the levelled trees)."""
        return self.T[k] @ np.linalg.inv(self.A[k])

    def world(self, k: int) -> np.ndarray:
        P = self.pose_lev(k)
        return self.trees[k] @ P[:3, :3].T + P[:3, 3]


def load_session(variant: str, seq: str) -> Session:
    d = FOREST / 'frames' / variant / seq
    f = pd.read_csv(d / 'frames.csv')
    t = pd.read_csv(d / 'trees.csv')
    F = len(f)
    T = np.tile(np.eye(4), (F, 1, 1))
    T[:, :3, :3] = Rotation.from_quat(f[['qx', 'qy', 'qz', 'qw']].to_numpy()).as_matrix()
    T[:, :3, 3] = f[['x', 'y', 'z']].to_numpy()
    A = f[[f'a{r}{c}' for r in range(4) for c in range(4)]].to_numpy().reshape(F, 4, 4)
    groups = dict(tuple(t.groupby('frame')))
    trees, dbh, rec = [], [], []
    for i in f['index'].to_numpy():
        g = groups.get(i)
        if g is None:
            trees.append(np.zeros((0, 3)))
            dbh.append(np.zeros(0))
            rec.append(np.zeros(0, int))
        else:
            trees.append(g[['x', 'y', 'z']].to_numpy())
            dbh.append(g['dbh'].to_numpy())
            rec.append(g['reconstructed'].to_numpy())
    return Session(seq, f['index'].to_numpy(), T, A, trees, dbh, rec)


def relative_error(P_est: np.ndarray, P_true: np.ndarray) -> dict:
    """Errors of TreeLoc++ (``AccumulateLocalization``): XY and XYZ translation, yaw and the norm of the
    (roll, pitch, yaw) differences of ZYX Euler angles, of the estimated against the true pose. Both map
    the query frame to the world; the relative pose to any map frame differs by the same map pose."""
    def euler(R):
        return Rotation.from_matrix(R).as_euler('ZYX')       # yaw, pitch, roll
    ye, pe, re_ = euler(P_est[:3, :3])
    yt, pt, rt = euler(P_true[:3, :3])
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    d = P_est[:3, 3] - P_true[:3, 3]
    yaw, pitch, roll = abs(wrap(ye - yt)), abs(wrap(pe - pt)), abs(wrap(re_ - rt))
    Rd = P_est[:3, :3].T @ P_true[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1)))
    return dict(txy=float(np.linalg.norm(d[:2])), txyz=float(np.linalg.norm(d)), dz=float(abs(d[2])),
                yaw_deg=float(np.degrees(yaw)), rot_norm_deg=float(np.degrees(np.sqrt(yaw ** 2 + pitch ** 2 + roll ** 2))),
                angle_deg=float(angle))
