"""Scale plan S5: object features of the scans of the feature study (CPU, 4 processes).

Reads the scans again and writes, per frame, the objects of the frozen extractor with the features of
``landmarks/object_features.py`` to ``data/work/demos/scale/features/frames/<uid[:2]>/<uid>.npz`` (``xyz``
float32 centroids in the scan frame, ``geom`` un-normalised, ``F`` features). Every frame's centroids are
compared with the stored landmark cache of the frozen methods (``objects-ec9a8b6d43``, read only); a
difference is an error. The landmark caches and maps are not written.

Frame lists (``--region``):
- ``gs``: Glen Shields map (all 2,237 keyframes of ``outbound``) and the query sets A, B, B2, C, D, E
  (``--split validation`` or ``test``);
- ``freeway``: three stretches of 2 km of the map drive (route km ``STRETCHES``; map keyframes with 150 m on
  both sides) and the FA, FB, FC queries whose nearest map keyframe (true position) lies in a stretch.
  The stretches were fixed before any feature was computed: km 0-2 holds FB (0-15 m), km 30-32 FC at
  30-50 m, km 47-49 FC at 15-30 m; FA covers all three.

  env -u PYTHONPATH uv run python scripts/study/feature_extract.py --region gs --split validation
  env -u PYTHONPATH uv run python scripts/study/feature_extract.py --region freeway
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.boreas.sequence import Sequence, frame_uid  # noqa: E402

OUT = work_root() / 'demos' / 'scale' / 'features'
CACHE = work_root() / 'landmarks' / 'objects-ec9a8b6d43'
STRETCHES = ((0.0, 2.0), (30.0, 32.0), (47.0, 49.0))     # route km of the map drive
MARGIN_KM = 0.15
GS_SETS = ('A', 'B', 'B2', 'C', 'D', 'E')


def frame_path(uid: str) -> Path:
    return OUT / 'frames' / uid[:2] / f'{uid}.npz'


def route_km(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(REPO / 'configs' / 'splits' / split / 'map.csv')
    q = pd.read_csv(REPO / 'configs' / 'splits' / split / 'queries.csv')
    m['km'] = m['s'] / 1000
    m['kf'] = np.arange(len(m))
    _, i = cKDTree(m[['x', 'y']].to_numpy()).query(q[['x', 'y']].to_numpy())
    q['km'] = m['km'].to_numpy()[i]          # true position: evaluator side only (choice of the subsample)
    return m, q


def frame_list(region: str, split: str) -> pd.DataFrame:
    if region == 'gs':
        m, q = route_km('outbound')
        q = q[q['set'].isin(GS_SETS) & (q['split'] == split)]
        rows = [m.assign(role='map', stretch=-1)[['sequence', 'lidar_stamp', 'role', 'kf', 'stretch']],
                q.assign(role='query', kf=-1, stretch=-1)[['sequence', 'lidar_stamp', 'role', 'kf', 'stretch', 'set']]]
    else:
        m, q = route_km('freeway')
        rows = []
        for j, (a, b) in enumerate(STRETCHES):
            mm = m[(m['km'] >= a - MARGIN_KM) & (m['km'] <= b + MARGIN_KM)]
            qq = q[q['set'].isin(('FA', 'FB', 'FC')) & (q['km'] >= a) & (q['km'] < b)]
            rows += [mm.assign(role='map', stretch=j)[['sequence', 'lidar_stamp', 'role', 'kf', 'stretch']],
                     qq.assign(role='query', kf=-1, stretch=j)[['sequence', 'lidar_stamp', 'role', 'kf', 'stretch', 'set',
                                                                'near_map_m']]]
    d = pd.concat(rows, ignore_index=True)
    d['uid'] = [frame_uid(s, t) for s, t in zip(d['sequence'], d['lidar_stamp'])]
    return d


_SEQ: dict = {}


def work(item) -> tuple[str, int, str]:
    seq, stamp, uid = item
    out = frame_path(uid)
    if out.exists():
        return uid, -1, ''
    from ellipse_recog.landmarks.base import Landmarks
    from ellipse_recog.landmarks.object_features import scan_objects
    if seq not in _SEQ:
        _SEQ[seq] = Sequence(seq, require_complete=False)
    s = _SEQ[seq]
    scan = s.deskewed_scan(int(stamp))
    pts = np.ascontiguousarray(scan[:, :3], dtype=np.float32)
    xyz, geom, F = scan_objects(pts, scan[:, 3])
    err = ''
    ref = CACHE / uid[:2] / f'{uid}.npz'
    if ref.exists():
        c = Landmarks.load(ref)
        if len(c) != len(xyz) or (len(xyz) and np.abs(c.xyz - xyz).max() > 0):
            err = f'objects differ from the cache: {len(c)} vs {len(xyz)}'
    else:
        err = 'no cache entry'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'{uid}.{os.getpid()}.tmp.npz')
    np.savez(tmp, xyz=xyz, geom=geom.astype(np.float32), F=F.astype(np.float32))
    tmp.replace(out)
    return uid, len(xyz), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', choices=('gs', 'freeway'), required=True)
    ap.add_argument('--split', default='validation')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    d = frame_list(a.region, a.split)
    name = f'{a.region}_{a.split}' if a.region == 'gs' else a.region
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f'frames_{name}.csv', index=False)
    items = list(dict.fromkeys(zip(d['sequence'], d['lidar_stamp'], d['uid'])))
    print(f'{name}: {len(items)} frames ({(d.role == "map").sum()} map, {(d.role == "query").sum()} query)', flush=True)
    t0, done, errs = time.time(), 0, []
    with ProcessPoolExecutor(a.workers) as ex:
        for uid, n, err in ex.map(work, items, chunksize=8):
            done += 1
            if err:
                errs.append((uid, err))
            if done % 500 == 0:
                print(f'  {done} / {len(items)}  {time.time() - t0:.0f} s, errors {len(errs)}', flush=True)
    print(f'done {done} in {time.time() - t0:.0f} s; errors {len(errs)}')
    for e in errs[:20]:
        print('  ', e)


if __name__ == '__main__':
    main()
