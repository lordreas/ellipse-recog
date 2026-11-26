"""Shared parts of the SegMatch baseline scripts (sg_run.py, sg_train.py, sg_table.py).

Query clouds: one scan (the runner's frame) or a local cloud of the scans of the 40 m before the query, at least
4 m apart, placed with the oracle odometry (``submap.motion.OracleMotion``: the relative poses of the pose file;
the motion inside the window only, never the place). This is the window and the motion of the reference's
"query submap" variant (docs/scale_submap.md). The answer is the pose of the newest scan in the runner's query
frame, so the evaluation is the runner's.

ORACLE numbers (evaluator only; they read the truth after ``localize`` returned): the query segments with a map
segment within ``TRUE_M`` of their centroid at the true pose, how many of them have that map segment among their
k nearest in feature space, and how many of those pass the forest.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas import splits as splits_mod  # noqa: E402
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence, deskew, frame_uid  # noqa: E402
from ellipse_recog.geometry import pose_errors  # noqa: E402
from ellipse_recog.submap.build import select_scans  # noqa: E402
from ellipse_recog.submap.motion import OracleMotion, rate_transform  # noqa: E402

SEG_ROOT = work_root() / 'demos' / 'boreas' / 'baselines' / 'seg'
TABLES = work_root() / 'demos' / 'limits' / 'tables'
TRUE_M = 1.0            # a query segment and a map segment are the same if their centroids are this close (truth)
FOUND_M, FOUND_DEG, PLACE_M = 2.0, 5.0, 15.0


class Seqs:
    def __init__(self):
        self.s: dict[str, Sequence] = {}
        self.motion: dict[str, OracleMotion] = {}

    def __call__(self, name: str) -> Sequence:
        if name not in self.s:
            self.s[name] = Sequence(name, require_complete=False)
        return self.s[name]

    def oracle(self, name: str) -> OracleMotion:
        if name not in self.motion:
            self.motion[name] = OracleMotion(self(name))
        return self.motion[name]


def submap_scans(seqs: Seqs, name: str, stamp: int, length: float, spacing: float):
    """Raw scans of the window de-skewed to their sweep middle and their transforms into the query frame (the
    runner's frame of the query scan: sweep middle -> paired image time). Same rule as
    ``submap.build.QuerySubmap.scans`` with the oracle motion and the scans on disk."""
    seq = seqs(name)
    motion = seqs.oracle(name)
    iq = seq.lidar_index(int(stamp))
    idx = select_scans(motion.travelled, iq, length, spacing,
                       lambda i: seq.scan_path(int(seq.lidar.stamps[i])).exists())
    j = seq.pairing[iq]
    tref = (int(seq.camera.stamps[j]) - int(stamp)) * 1e-6
    E = rate_transform(motion.rate(iq), -tref)
    Tq_inv = np.linalg.inv(motion.pose(iq))
    scans, Ms = [], []
    for i in idx:
        raw = seq.load_scan_raw(int(seq.lidar.stamps[i]))
        scans.append(deskew(raw[:, :3].astype(np.float64), raw[:, 5].astype(np.float64), motion.rate(int(i)), 0.0))
        Ms.append(E @ Tq_inv @ motion.pose(int(i)))
    span = float(motion.travelled[idx[-1]] - motion.travelled[idx[0]])
    return scans, Ms, span


def query_cloud(method, seqs: Seqs, name: str, stamp: int, form: str, length: float = 40.0,
                spacing: float = 4.0):
    """(voxelised local cloud in the query frame, frame record, info). ``form``: 'scan' | 'submap'."""
    from ellipse_recog.methods.segmatch import local_cloud
    seq = seqs(name)
    t0 = time.perf_counter()
    rec = seq.record(int(stamp), with_image=False)
    if form == 'scan':
        load = time.perf_counter() - t0
        t1 = time.perf_counter()
        V = local_cloud([rec.frame.points], [np.eye(4)], method.p)
        return V, rec, dict(load_s=load, cloud_s=time.perf_counter() - t1, scans=1, span_m=0.0)
    scans, Ms, span = submap_scans(seqs, name, stamp, length, spacing)
    load = time.perf_counter() - t0
    t1 = time.perf_counter()
    V = local_cloud(scans, Ms, method.p)
    return V, rec, dict(load_s=load, cloud_s=time.perf_counter() - t1, scans=len(scans), span_m=span)


def classify(te: float | None, re: float | None, answered: bool) -> str:
    if not answered:
        return 'none'
    if te <= FOUND_M and re <= FOUND_DEG:
        return 'found'
    return 'near' if te <= PLACE_M else 'wrong'


def oracle(seg, cand, smap, T_gt: np.ndarray, threshold: float, members=None) -> dict:
    """ORACLE numbers of one query (truth read here only)."""
    from scipy.spatial import cKDTree
    out = dict(o_seg_true=0, o_knn_true=0, o_rf_true=0, o_cand_true=0, o_members_true=0)
    if len(seg) == 0:
        return out
    cw = seg.centroids @ T_gt[:3, :3].T + T_gt[:3, 3]
    tree = cKDTree(smap.centroids)
    d, j = tree.query(cw, 1)
    has = d <= TRUE_M
    out['o_seg_true'] = int(has.sum())
    if len(cand['q']):
        dq = np.linalg.norm(cw[cand['q']] - smap.centroids[cand['m']], axis=1)
        tp = dq <= TRUE_M
        out['o_knn_true'] = int(len(np.unique(cand['q'][tp])))
        passed = tp & (cand['prob'] > threshold)
        out['o_rf_true'] = int(len(np.unique(cand['q'][passed])))
        out['o_cand_true'] = int(passed.sum())
        out['o_cand_pass'] = int((cand['prob'] > threshold).sum())
        if members is not None and len(members):
            out['o_members_true'] = int(tp[members].sum())
    return out


def load_query_table(map_split: str, sets: list[str] | None, split: str | None = None,
                     uids_file: str | None = None, every: int = 1, from_split: str | None = None) -> pd.DataFrame:
    """Queries of ``from_split`` (default ``map_split``) restricted to ``sets``, ``split``, the uids of a file, every
    n-th in (sequence, stamp) order."""
    q = splits_mod.load_queries(from_split or map_split)
    if sets:
        q = q[q['set'].isin(sets)]
    if split:
        q = q[q['split'] == split]
    q = q.sort_values(['sequence', 'lidar_stamp']).reset_index(drop=True)
    q['uid'] = [frame_uid(s, t) for s, t in zip(q['sequence'], q['lidar_stamp'])]
    if uids_file:
        keep = set(Path(uids_file).read_text().split())
        q = q[q['uid'].isin(keep)]
    if every > 1:
        q = q.iloc[::every]
    return q.reset_index(drop=True)


def errors(T_est, T_gt):
    te, re = pose_errors(T_est, T_gt)
    return (te if np.isfinite(te) else None), (re if np.isfinite(re) else None)
