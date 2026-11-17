"""Map keyframes, query candidates, labels and query sets, from pose files only (plan section 9).

Written to ``configs/splits/<map_split>/{map.csv,queries.csv}`` and committed.

- Trajectories are resampled by distance travelled (map keyframes every 2 m,
  query candidates every 10 m), keeping only scans with a paired image.
- A map-sequence frame is on the **return leg** if an earlier pass (at least
  60 s older) lies within 15 m with heading difference above 150 degrees.
- Map ``outbound`` = outbound keyframes of the map sequence; ``both`` = all.
- Labels against the map split: ``same`` (keyframe within 5 m, heading
  difference < 30 deg), ``opposite`` (keyframe within 15 m with difference
  > 150 deg and no same-direction keyframe within 15 m), ``absent`` (no
  keyframe within 50 m), ``other``.
- Validation region: the nearest outbound keyframe lies in the first 15% of
  the outbound arc length (for ``absent`` queries: the first 15% of a
  sequence's candidates in time).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..geometry import angle_diff, yaw_of
from .paths import CONDITIONS, HOLDOUT, MAP_SEQUENCE, OFF_ROUTE, PLANNED, REPO, SAME_SEASON
from .sequence import Sequence

KEYFRAME_STEP_M = 2.0
QUERY_STEP_M = 10.0
SPLITS_DIR = REPO / 'configs' / 'splits'

# set name -> (sequences, label); defined per map split
SETS = {
    'outbound': {
        'A': ((SAME_SEASON,), 'same'),
        'B': ((MAP_SEQUENCE,), 'opposite'),
        'B2': ((SAME_SEASON,), 'opposite'),
        'C': (CONDITIONS, 'same'),
        'D': (CONDITIONS, 'opposite'),
        'E': ((OFF_ROUTE,), 'absent'),
        'H': (HOLDOUT, 'same'),          # hold-out sessions, same view
        'HD': (HOLDOUT, 'opposite'),     # hold-out sessions, opposite view
    },
    'both': {
        'A': ((SAME_SEASON,), 'same'),
        'C': (CONDITIONS, 'same'),
        'E': ((OFF_ROUTE,), 'absent'),
        'H': (HOLDOUT, 'same'),
    },
}


@dataclass
class Track:
    sequence: str
    lidar_stamp: np.ndarray   # (N,) int64, scans with a paired image
    camera_stamp: np.ndarray
    xyz: np.ndarray           # (N, 3) ground-truth position of the frame
    yaw: np.ndarray
    t: np.ndarray             # seconds since start
    s: np.ndarray             # metres travelled

    def take(self, idx) -> 'Track':
        return Track(self.sequence, *(a[idx] for a in (self.lidar_stamp, self.camera_stamp, self.xyz,
                                                         self.yaw, self.t, self.s)))


def track(seq: Sequence) -> Track:
    ok = np.flatnonzero(seq.pairing >= 0)
    j = seq.pairing[ok]
    T = seq.camera.T[j] @ seq.T_cam_lidar
    xyz = T[:, :3, 3]
    step = np.r_[0, np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)]
    stamps = seq.lidar.stamps[ok]
    return Track(seq.name, stamps, seq.camera.stamps[j], xyz, yaw_of(T),
                 (stamps - stamps[0]) * 1e-6, np.cumsum(step))


def resample(tr: Track, step_m: float) -> Track:
    keep = np.unique(np.searchsorted(tr.s, np.arange(0, tr.s[-1], step_m)))
    return tr.take(keep[keep < len(tr.s)])


def return_leg(tr: Track, radius=15.0, min_dt=60.0, min_angle_deg=150.0) -> np.ndarray:
    tree = cKDTree(tr.xyz[:, :2])
    out = np.zeros(len(tr.s), bool)
    for i, nb in enumerate(tree.query_ball_point(tr.xyz[:, :2], radius)):
        nb = np.asarray(nb, int)
        nb = nb[tr.t[i] - tr.t[nb] >= min_dt]
        if len(nb) and (angle_diff(tr.yaw[i], tr.yaw[nb]) > np.radians(min_angle_deg)).any():
            out[i] = True
    return out


def label_queries(q: Track, m: Track) -> tuple[np.ndarray, np.ndarray]:
    """Return labels and the distance to the nearest map keyframe."""
    tree = cKDTree(m.xyz[:, :2])
    near_d, _ = tree.query(q.xyz[:, :2])
    labels = np.full(len(q.s), 'other', dtype=object)
    for i, nb in enumerate(tree.query_ball_point(q.xyz[:, :2], 15.0)):
        nb = np.asarray(nb, int)
        if near_d[i] > 50:
            labels[i] = 'absent'
            continue
        if not len(nb):
            continue
        d = np.linalg.norm(m.xyz[nb, :2] - q.xyz[i, :2], axis=1)
        a = angle_diff(q.yaw[i], m.yaw[nb])
        same = a < np.radians(30)
        if (same & (d <= 5)).any():
            labels[i] = 'same'
        elif (a > np.radians(150)).any() and not same.any():
            labels[i] = 'opposite'
    return labels, near_d


def build(root: Path | None = None, out: Path = SPLITS_DIR, sequences=PLANNED + HOLDOUT) -> dict[str, pd.DataFrame]:
    mseq = Sequence(MAP_SEQUENCE, root, require_complete=False)
    mtrack = track(mseq)
    kf = resample(mtrack, KEYFRAME_STEP_M)
    ret = return_leg(kf)
    outbound = kf.take(np.flatnonzero(~ret))
    # outbound arc position (0..1) of every outbound keyframe
    arc = np.r_[0, np.cumsum(np.minimum(np.linalg.norm(np.diff(outbound.xyz[:, :2], axis=0), axis=1),
                                        2 * KEYFRAME_STEP_M))]
    arc = arc / arc[-1]
    otree = cKDTree(outbound.xyz[:, :2])
    maps = {'outbound': outbound, 'both': kf}
    tracks = {}
    for name in sequences:
        try:
            tracks[name] = track(Sequence(name, root, require_complete=False))
        except FileNotFoundError:
            print(f'skip {name}: no pose file')
    result = {}
    for split, m in maps.items():
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        mdf = pd.DataFrame({'sequence': m.sequence, 'lidar_stamp': m.lidar_stamp, 'camera_stamp': m.camera_stamp,
                            'x': m.xyz[:, 0], 'y': m.xyz[:, 1], 'z': m.xyz[:, 2], 'yaw': m.yaw, 's': m.s,
                            'return_leg': ret if split == 'both' else False})
        mdf.to_csv(d / 'map.csv', index=False, float_format='%.4f')
        rows = []
        for name, tr in tracks.items():
            q = resample(tr, QUERY_STEP_M)
            labels, near_d = label_queries(q, m)
            _, oi = otree.query(q.xyz[:, :2])
            val = arc[oi] < 0.15
            absent = labels == 'absent'
            if absent.any():
                ai = np.flatnonzero(absent)
                val[ai] = np.arange(len(ai)) < 0.15 * len(ai)
            sets = np.full(len(q.s), '', dtype=object)
            for set_name, (seqs, label) in SETS[split].items():
                if name in seqs:
                    sel = labels == label
                    if name == MAP_SEQUENCE:
                        # the map sequence only provides opposite-view queries from its return leg
                        sel &= label == 'opposite'
                    sets[sel] = set_name
            rows.append(pd.DataFrame({
                'sequence': name, 'lidar_stamp': q.lidar_stamp, 'camera_stamp': q.camera_stamp,
                'x': q.xyz[:, 0], 'y': q.xyz[:, 1], 'z': q.xyz[:, 2], 'yaw': q.yaw, 's': q.s,
                'label': labels, 'near_map_m': near_d, 'set': sets,
                'split': np.where(val, 'validation', 'test')}))
        qdf = pd.concat(rows, ignore_index=True)
        qdf.to_csv(d / 'queries.csv', index=False, float_format='%.4f')
        result[split] = qdf
    return result


def _same_frames(tr: Track, stamps) -> Track:
    idx = np.searchsorted(tr.lidar_stamp, np.asarray(stamps, np.int64))
    assert (tr.lidar_stamp[idx] == np.asarray(stamps, np.int64)).all(), f'{tr.sequence}: frames missing'
    return tr.take(idx)


def build_freeway(root: Path | None = None, out: Path = SPLITS_DIR, keep_frames: bool = False) -> pd.DataFrame:
    """Map split ``freeway`` (Boreas Road Trip, added 2026-11-16): a larger map for the frozen methods.

    Map: every keyframe (2 m) of the first southbound drive ``FREEWAY_MAP`` (57 km, one way, so no
    return-leg cut). Query candidates every 10 m, labelled with the rule of ``label_queries``. Everything
    is ``test``: nothing is chosen on this data. Sets:
    - ``FA``: the second southbound drive, label ``same``;
    - ``FB``: the northbound drive, label ``opposite`` (the carriageways are 15-50 m apart for most of
      the route, so only 10% of it gets this label);
    - ``FC`` (added 2026-11-17, user's request): the northbound drive between 15 and 50 m from the map, where
      the nearest map keyframe has the opposite heading (difference > 150 deg). The label stays ``other``;
      85% of the northbound drive is here (4,955 of 5,804 frames), because a wide median separates the two
      directions. Reported per distance band (``near_map_m``, ``scripts/boreas/freeway_bands.py``);
    - ``FE``: the northbound drive, label ``absent`` (more than 50 m from every map keyframe);
    - ``FN``: query frames of the Glen Shields split (``outbound/queries.csv``, already on disk) that are
      more than 50 m from every freeway keyframe: not in this map.

    ``keep_frames``: keep the frames of the existing split and recompute positions and labels with the current
    ground truth (used after the ``T_camera_lidar`` correction of 2026-11-16: resampling with the corrected
    truth picks 4% other keyframes, and only the frames of the first split were downloaded).
    """
    from .paths import FREEWAY_MAP, FREEWAY_OPPOSITE, FREEWAY_SAME
    d = out / 'freeway'
    old_m = load_map('freeway', out) if keep_frames else None
    old_q = load_queries('freeway', out) if keep_frames else None
    m = track(Sequence(FREEWAY_MAP, root, require_complete=False))
    m = _same_frames(m, old_m['lidar_stamp']) if keep_frames else resample(m, KEYFRAME_STEP_M)
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'sequence': m.sequence, 'lidar_stamp': m.lidar_stamp, 'camera_stamp': m.camera_stamp,
                  'x': m.xyz[:, 0], 'y': m.xyz[:, 1], 'z': m.xyz[:, 2], 'yaw': m.yaw, 's': m.s,
                  'return_leg': False}).to_csv(d / 'map.csv', index=False, float_format='%.4f')
    rows = []
    for name, wanted in ((FREEWAY_SAME, {'same': 'FA'}), (FREEWAY_OPPOSITE, {'opposite': 'FB', 'absent': 'FE'})):
        q = track(Sequence(name, root, require_complete=False))
        q = (_same_frames(q, old_q.loc[old_q['sequence'] == name, 'lidar_stamp']) if keep_frames
             else resample(q, QUERY_STEP_M))
        labels, near_d = label_queries(q, m)
        sets = np.array([wanted.get(lb, '') for lb in labels], dtype=object)
        if name == FREEWAY_OPPOSITE:
            _, near_i = cKDTree(m.xyz[:, :2]).query(q.xyz[:, :2])
            far = (labels == 'other') & (near_d > 15) & (angle_diff(q.yaw, m.yaw[near_i]) > np.radians(150))
            sets[far] = 'FC'
        rows.append(pd.DataFrame({
            'sequence': name, 'lidar_stamp': q.lidar_stamp, 'camera_stamp': q.camera_stamp,
            'x': q.xyz[:, 0], 'y': q.xyz[:, 1], 'z': q.xyz[:, 2], 'yaw': q.yaw, 's': q.s,
            'label': labels, 'near_map_m': near_d, 'set': sets, 'split': 'test'}))
    gs = load_queries('outbound', out)
    gs = gs[gs['set'] != ''].drop_duplicates(['sequence', 'lidar_stamp'])
    near_d, _ = cKDTree(m.xyz[:, :2]).query(gs[['x', 'y']].to_numpy())
    gs = gs[near_d > 50].assign(label='absent', near_map_m=near_d[near_d > 50], set='FN', split='test')
    rows.append(gs[rows[0].columns])
    qdf = pd.concat(rows, ignore_index=True)
    qdf.to_csv(d / 'queries.csv', index=False, float_format='%.4f')
    return qdf


def smoke(queries: pd.DataFrame, n: int = 10, seed: int = 0) -> pd.DataFrame:
    """Fixed small query sample: n each from A (same), B (opposite), E (absent) where available."""
    rng = np.random.default_rng(seed)
    parts = []
    for s in ('A', 'B', 'E'):
        sub = queries[queries['set'] == s]
        if len(sub):
            parts.append(sub.iloc[np.sort(rng.choice(len(sub), min(n, len(sub)), replace=False))])
    return pd.concat(parts, ignore_index=True)


def load_queries(map_split: str = 'outbound', root: Path = SPLITS_DIR) -> pd.DataFrame:
    return pd.read_csv(root / map_split / 'queries.csv')


def load_map(map_split: str = 'outbound', root: Path = SPLITS_DIR) -> pd.DataFrame:
    return pd.read_csv(root / map_split / 'map.csv')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Generate map keyframes and query sets from pose files.')
    ap.add_argument('--root', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=SPLITS_DIR)
    ap.add_argument('--freeway', action='store_true', help='only the Boreas Road Trip freeway split')
    ap.add_argument('--keep-frames', action='store_true',
                    help='freeway: keep the frames of the existing split, recompute positions and labels')
    args = ap.parse_args(argv)
    res = {'freeway': build_freeway(args.root, args.out, args.keep_frames)} if args.freeway else build(args.root, args.out)
    for split, q in res.items():
        m = load_map(split, args.out)
        print(f'== map {split}: {len(m)} keyframes')
        tab = q.groupby(['sequence', 'label']).size().unstack(fill_value=0)
        print(tab.to_string())
        sets = q[q['set'] != ''].groupby(['set', 'split']).size().unstack(fill_value=0)
        print(sets.to_string())


if __name__ == '__main__':
    main()
