"""The LiDAR datasets on disk for the joint map (docs/cross_dataset.md, step A).

Every dataset is a map (a workdir with ``landmarks.npz``, the map builder of ``landmarks.map``) and a query pack: the
query landmarks as the method gets them, and the truth for the evaluation. One extractor with one set of values for
every dataset: today's ``objects`` (``landmarks/objects.py``) with the frozen Boreas values (``FROZEN``); the forests
also have their own values ("trunks", ``configs/forest/d2.toml``), kept as labelled rows.

Query pack (``<work>/demos/cross/queries/<name>.npz``):
  uid (N,) str, set (N,) str, off (N + 1,) int64, x (sum, 3) float32 = the query landmarks in the frame the method
  gets (the sensor frame, levelled where the dataset needs it), R_in (N, 3, 3) with x_in = R_in x_sensor (identity on
  Boreas), T_gt (N, 4, 4) the true pose sensor -> own map frame (evaluation only), view_m (N,) distance of the true
  position to the nearest map keyframe (evaluation only).
An answer T (input frame -> map) is turned back to the sensor frame: T_sensor = T [R_in 0; 0 1].

Ground truth: read by the map builder (keyframe poses) and the evaluation only (``T_gt``, ``view_m``); a method's
``localize`` gets an empty frame and the landmarks ``x``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..boreas.paths import REPO, work_root

FROZEN = dict(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0)   # vote3d_gs.toml, kernels_gs.toml
CROSS = work_root() / 'demos' / 'cross'
QUERIES = CROSS / 'queries'
OWN_MAPS = CROSS / 'maps' / 'cross_own'        # forests (the Boreas and Spires maps are the stored ones)
JOINT_MAPS = CROSS / 'maps' / 'cross_joint'
RUNS = work_root() / 'runs'


@dataclass(frozen=True)
class Dataset:
    name: str                   # query pack name
    map: str                    # map name (MAPS)
    extractor: str              # 'common' (FROZEN objects) or the dataset-specific values
    ref_run: str | None = None  # stored run id of the reference methods (reproduction check), method -> run id
    note: str = ''


# map name -> workdir (landmarks.npz and the method caches derived from its name)
MAPS = {
    'gs': work_root() / 'maps' / 'outbound' / 'ours-681279b46ff1',
    'fw': work_root() / 'maps' / 'freeway' / 'ours-681279b46ff1',
    'cc': work_root() / 'maps' / 'spires_cc' / 'obj1',
    'venman': OWN_MAPS / 'venman',
    'd2': OWN_MAPS / 'd2',
    'venman_trunks': OWN_MAPS / 'venman_trunks',
    'd2_trunks': OWN_MAPS / 'd2_trunks',
    # Glen Shields and the freeway in their common Boreas frame (both splits use one ENU origin; 717 of the 2,237 Glen
    # Shields map keyframes lie within 20 m of a freeway map keyframe): one part of the joint map (build_combined)
    'boreas': OWN_MAPS / 'boreas',
}
COMBINED = {'boreas': ('gs', 'fw')}
# stored reference runs (method -> run id) of the queries of a pack
REFS = {
    'gs-val': {'v3_quat_nb_q': 'scale-v-gs-val-D2', 'ours_gpu_tri_comb': 'scale-k-gs-validation-tri_comb-nr'},
    'gs-test': {'v3_quat_nb_q': 'scale-v-gs-test-nbq', 'ours_gpu_tri_comb': 'scale-k-gs-test-tri_comb-nr'},
    'fw': {'v3_quat_nb_q': 'scale-v-fw-nbq', 'ours_gpu_tri_comb': 'scale-k-fw-tri-comb'},
    'cc': {'v3_quat_nb_q': 'scale-x-spires-obj1', 'ours_gpu_tri_comb': 'scale-x-spires-obj1'},
}
DATASETS = {
    'gs-val': Dataset('gs-val', 'gs', 'common', note='Boreas Glen Shields, validation split, sets A B B2 C D E'),
    'gs-test': Dataset('gs-test', 'gs', 'common', note='Boreas Glen Shields, test split, sets A B B2 C D E'),
    'fw': Dataset('fw', 'fw', 'common', note='Boreas Road Trip freeway, sets FA FB FC FE FN'),
    'cc': Dataset('cc', 'cc', 'common', note='Oxford Spires Christ Church, map 02, queries 03, IMU-levelled'),
    'venman': Dataset('venman', 'venman', 'common', note='Wild-Places Venman (WildScenes clouds), map V-01, '
                                                         'queries V-02, levelled from the scan'),
    'd2': Dataset('d2', 'd2', 'common', note='DigiForests plot D2, map 2023-03, queries 2023-10 and 2024-07, '
                                             'levelled from the scan'),
    'venman_trunks': Dataset('venman_trunks', 'venman_trunks', 'trunks', note='as venman, forest values "trunks"'),
    'd2_trunks': Dataset('d2_trunks', 'd2_trunks', 'trunks', note='as d2, forest values "trunks"'),
}
# the datasets of the joint map (common extractor values only), in placement order
JOINT_ORDER = ('gs', 'fw', 'cc', 'venman', 'd2')
PACKS_OF_MAP = {'gs': ('gs-val', 'gs-test'), 'fw': ('fw',), 'cc': ('cc',), 'venman': ('venman',), 'd2': ('d2',),
                'venman_trunks': ('venman_trunks',), 'd2_trunks': ('d2_trunks',)}


def frozen_cache_dir() -> Path:
    """Landmark cache of today's objects with the frozen values (``CachedExtractor`` of the reference methods)."""
    from ..landmarks.base import make_extractor
    ex = make_extractor('objects', **FROZEN)
    return work_root() / 'landmarks' / f'{ex.kind}-{ex.config_hash()}'


# ---- query packs --------------------------------------------------------------------------------------------------
@dataclass
class Pack:
    name: str
    uid: np.ndarray
    set: np.ndarray
    off: np.ndarray
    x: np.ndarray
    R_in: np.ndarray
    T_gt: np.ndarray
    view_m: np.ndarray

    def __len__(self):
        return len(self.uid)

    def landmarks(self, i: int) -> np.ndarray:
        return self.x[self.off[i]:self.off[i + 1]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, uid=self.uid, set=self.set, off=self.off, x=self.x, R_in=self.R_in, T_gt=self.T_gt,
                 view_m=self.view_m)

    @classmethod
    def load(cls, name: str) -> 'Pack':
        z = np.load(QUERIES / f'{name}.npz')
        return cls(name, z['uid'], z['set'], z['off'], z['x'], z['R_in'], z['T_gt'], z['view_m'])

    def take(self, idx) -> 'Pack':
        idx = np.asarray(idx, np.int64)
        parts = [self.landmarks(i) for i in idx]
        n = np.array([len(p) for p in parts], np.int64)
        return Pack(self.name, self.uid[idx], self.set[idx], np.r_[0, np.cumsum(n)],
                    np.concatenate(parts) if parts else np.zeros((0, 3), np.float32), self.R_in[idx], self.T_gt[idx],
                    self.view_m[idx])


def _pack(name, uids, sets, xs, R_in, T_gt, kf_pos) -> Pack:
    from scipy.spatial import cKDTree
    n = np.array([len(x) for x in xs], np.int64)
    T_gt = np.asarray(T_gt, np.float64)
    view = cKDTree(np.asarray(kf_pos)[:, :3]).query(T_gt[:, :3, 3])[0]
    return Pack(name, np.asarray(uids).astype(str), np.asarray(sets).astype(str), np.r_[0, np.cumsum(n)],
                np.concatenate(xs).astype(np.float32), np.asarray(R_in, np.float64), T_gt, view)


def _stored_rows(run_id: str, method: str) -> list[dict]:
    p = RUNS / run_id / 'results' / f'{method}.jsonl'
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def boreas_pack(name: str) -> Pack:
    """Boreas queries in the order of the stored reference run; landmarks from the frozen cache, truth from the run's
    rows (the runner's ``T_map_lidar``)."""
    from ..landmarks.base import Landmarks
    from ..landmarks.map import LandmarkMap
    ref = REFS[name]['v3_quat_nb_q']
    rows = _stored_rows(ref, 'v3_quat_nb_q')
    cache = frozen_cache_dir()
    xs = []
    for r in rows:
        lm = Landmarks.load(cache / r['uid'][:2] / f"{r['uid']}.npz")
        xs.append(np.asarray(lm.xyz, np.float32))
    kf = LandmarkMap.load(MAPS[DATASETS[name].map] / 'landmarks.npz').keyframes[:, :3, 3]
    T = [np.asarray(r['gt'], np.float64).reshape(4, 4) for r in rows]
    return _pack(name, [r['uid'] for r in rows], [r['set'] for r in rows], xs, np.tile(np.eye(3), (len(rows), 1, 1)),
                 T, kf)


def _spires_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('spires_e2e', REPO / 'scripts' / 'study' / 'spires_e2e.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spires_pack() -> Pack:
    """Christ Church 03 against 02, landmark set ``obj1`` of docs/spires_e2e.md (today's objects, frozen values, on the
    cloud levelled with the IMU), the query input levelled with the IMU as in ``spires_e2e.cmd_run``."""
    from ..spires import SpiresSequence
    S = _spires_module()
    M, Q = S.items()
    lms, truth, _ = S.landmarks('obj1', list(M['uid']) + list(Q['uid']))
    seq = SpiresSequence(S.SPIRES_QUERY)
    xs, Rs, T, sets = [], [], [], []
    for r in Q.itertuples():
        lm = lms[r.uid]
        R = S.level_rotation(seq.up_lidar(seq.times[int(r.scan)]))
        xs.append((np.asarray(lm.xyz, np.float64) @ R.T).astype(np.float32))
        Rs.append(R)
        T.append(truth[r.uid])
        sets.append('staircase' if truth[r.uid][2, 3] < S.STAIRCASE_Z else 'hall')
    kf = np.array([truth[u][:3, 3] for u in M['uid']])
    return _pack('cc', list(Q['uid']), sets, xs, Rs, T, kf)


# ---- forests: per-scan objects in the levelled frame (scripts/cross/forest_extract.py writes the caches) ------------
FOREST = {
    # name -> (cache stem pattern, map session, query sessions)
    'venman': ('venman_{s}', 'V-01', ('V-02',)),
    'd2': ('d2_{s}', '2023-03_exp20-d2', ('2023-10_exp20-d2', '2024-07_exp20-d2')),
}


def forest_session(forest: str, session: str, values: str) -> dict:
    """Objects per scan of one session in the levelled frame (levelling of the forest pipeline, from the scan only:
    ground plane L, then the axis levelling L2): {'files', 'T' (truth, scan -> world), 'Lc' (= L2 L), 'sets' (list of
    (n, 3) in the Lc frame)}. ``values``: 'common' (FROZEN, scripts/cross/forest_extract.py) or 'trunks' (the forest
    pipeline's caches, data/work/demos/forest/d2)."""
    stem = FOREST[forest][0].format(s=session)
    fd = work_root() / 'demos' / 'forest' / 'd2'
    if values == 'common':
        z = np.load(CROSS / 'forest' / f'{stem}_common.npz')
        obj, o = z['obj'], z['obj_off']
        return dict(files=z['files'], T=z['T'], Lc=z['Lc'], sets=[obj[o[k]:o[k + 1]] for k in range(len(o) - 1)],
                    n=z['n_obj'], extract_s=z['extract_s'])
    z = np.load(fd / f'{stem}_trunks.npz')
    l2 = np.load(fd / f'{stem}_level2.npz')
    assert (l2['files'] == z['files']).all()
    obj, o = z['obj'], z['obj_off']
    sets = [obj[o[k]:o[k + 1]] @ R[:3, :3].T for k, R in zip(range(len(o) - 1), l2['L2'])]
    Lc = np.einsum('kij,kjl->kil', l2['L2'], z['L'])
    return dict(files=z['files'], T=z['T'], Lc=Lc, sets=sets, n=z['n_obj'], extract_s=z['extract_s'])


def _empty_frame(uid: str):
    from ..api import Frame
    e = np.zeros((0, 3), np.float32)
    return Frame(uid, e, np.zeros(0, np.float32), np.zeros(0, np.uint8), np.zeros((1, 1, 3), np.uint8), np.eye(3),
                 np.eye(4))


def build_forest_map(forest: str, values: str, log=print) -> Path:
    """Map of the forest's map session: the levelled objects of every scan moved with the true pose T Lc^-1 and merged
    by the map builder of Boreas (0.6 m, seen in at least 2 scans)."""
    from ..api import MapFrame
    from ..landmarks.base import Landmarks
    from ..landmarks.map import build_landmark_map
    name = forest if values == 'common' else f'{forest}_{values}'
    wd = MAPS[name]
    if (wd / 'landmarks.npz').exists():
        return wd
    wd.mkdir(parents=True, exist_ok=True)
    S = forest_session(forest, FOREST[forest][1], values)
    lms = {f'{forest}/{f}': Landmarks(np.asarray(x, np.float32), np.ones(len(x), np.float32),
                                     np.zeros(len(x), np.float32), {}, 'objects')
           for f, x in zip(S['files'], S['sets'])}
    frames = (MapFrame(_empty_frame(f'{forest}/{f}'), S['T'][k] @ np.linalg.inv(S['Lc'][k]))
              for k, f in enumerate(S['files']))
    lm = build_landmark_map(frames, lambda fr: lms[fr.uid], merge_radius=0.6, min_obs=2, log=log)
    lm.save(wd / 'landmarks.npz')
    (wd / '.built').write_text(json.dumps(dict(forest=forest, values=values, session=FOREST[forest][1],
                                               keyframes=len(S['files']), landmarks=len(lm)), indent=1))
    return wd


def forest_pack(forest: str, values: str) -> Pack:
    from ..landmarks.map import LandmarkMap
    name = forest if values == 'common' else f'{forest}_{values}'
    kf = LandmarkMap.load(build_forest_map(forest, values) / 'landmarks.npz').keyframes[:, :3, 3]
    uids, sets, xs, Rs, T = [], [], [], [], []
    for s in FOREST[forest][2]:
        S = forest_session(forest, s, values)
        for k, f in enumerate(S['files']):
            uids.append(f'{s}/{f}')
            sets.append(s)
            xs.append(np.asarray(S['sets'][k], np.float32))
            Rs.append(S['Lc'][k][:3, :3])
            T.append(S['T'][k])
    return _pack(name, uids, sets, xs, Rs, T, kf)


def build_pack(name: str) -> Pack:
    if name in ('gs-val', 'gs-test', 'fw'):
        p = boreas_pack(name)
    elif name == 'cc':
        p = spires_pack()
    elif name in ('venman', 'd2'):
        p = forest_pack(name, 'common')
    elif name in ('venman_trunks', 'd2_trunks'):
        p = forest_pack(name.split('_')[0], 'trunks')
    else:
        raise KeyError(name)
    p.save(QUERIES / f'{name}.npz')
    return p


def build_combined(name: str) -> Path:
    """Maps that share one frame (``COMBINED``) as one landmark map: the objects, observation records and keyframes of
    every member map one after the other, positions unchanged (no merge across the members: a place in both maps holds
    both maps' objects). ``.built`` lists the members with their keyframe and object ranges."""
    from ..landmarks.map import LandmarkMap
    wd = MAPS[name]
    if (wd / 'landmarks.npz').exists():
        return wd
    parts, members, n_obj, n_kf = [], [], 0, 0
    for m in COMBINED[name]:
        lm = LandmarkMap.load(MAPS[m] / 'landmarks.npz')
        parts.append((lm, n_obj, n_kf))
        members.append(dict(name=m, objects=[n_obj, n_obj + len(lm.xyz)], keyframes=[n_kf, n_kf + len(lm.keyframes)],
                            km=map_length_km(lm.keyframes)))
        n_obj += len(lm.xyz)
        n_kf += len(lm.keyframes)
    cat = lambda f: np.concatenate([f(lm, o, k) for lm, o, k in parts])          # noqa: E731
    jm = LandmarkMap(cat(lambda lm, o, k: lm.xyz), cat(lambda lm, o, k: lm.saliency), cat(lambda lm, o, k: lm.size),
                     cat(lambda lm, o, k: lm.n_obs), {}, cat(lambda lm, o, k: lm.keyframes), 'objects',
                     cat(lambda lm, o, k: lm.obs_kf.astype(np.int64) + k).astype(np.int32),
                     cat(lambda lm, o, k: np.where(lm.obs_owner >= 0, lm.obs_owner.astype(np.int64) + o, -1))
                     .astype(np.int32))
    wd.mkdir(parents=True, exist_ok=True)
    jm.save(wd / 'landmarks.npz')
    (wd / '.built').write_text(json.dumps(dict(members=members, objects=n_obj, keyframes=n_kf,
                                               km=sum(m['km'] for m in members)), indent=1))
    return wd


def members(name: str) -> list[dict]:
    """Member maps of a map (one member, the map itself, unless it is a ``COMBINED`` map)."""
    if name in COMBINED:
        return json.loads((build_combined(name) / '.built').read_text())['members']
    return [dict(name=name)]


def map_length_km(keyframes: np.ndarray, gap: float = 50.0) -> float:
    """Length of the map drive: the sum of the steps between consecutive map keyframes; a step above ``gap`` (a jump
    between two parts of the route) is not counted."""
    d = np.linalg.norm(np.diff(np.asarray(keyframes)[:, :3, 3], axis=0), axis=1)
    return float(d[d <= gap].sum() / 1000.0)
