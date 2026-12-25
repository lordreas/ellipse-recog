"""Shared parts of the front-end run-time study (docs/runtime_frontend.md).

Profile sets (development data only, no ground truth read): 200 scans evenly spread over the query frames of
KITTI 13 (the k13 query frames), NCLT 2012-05-26 (frames every 1 m) and MulRan Riverside03 (frames every 1 m).
The scans are read once from the NAS and kept on the T9 (``scans_<set>.npz``), so that reading does not disturb
the timing; the read time of the first load is stored with them.
"""
from __future__ import annotations

import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in ('scripts/kitti_baselines', 'scripts/lidar_benchmarks'):
    sys.path.insert(0, str(REPO / p))
import data as _Dm  # noqa: E402,F401  (puts this branch's src first on the path; RTF_SRC goes before it)
sys.path.insert(0, os.environ.get('RTF_SRC', str(REPO / 'src')))    # the package to measure (default: this branch)
T9 = Path(os.environ.get('RTF_ROOT', '/media/leonard/T9/ellipse-recog/runtime_frontend'))
SETS = dict(kitti=('kitti', '13'), nclt=('nclt', '2012-05-26'), mulran=('mulran', 'Riverside03'))
N = 200


def landmark_params(name: str) -> tuple[str, dict]:
    """(extractor kind, landmark_params) of the final design row of the set."""
    row = 'ours_uf_nclt' if name == 'nclt' else 'ours_uf_car'
    cfg = tomllib.loads((REPO / 'configs' / 'lidar_benchmarks' / 'unified.toml').read_text())['methods'][row]
    return cfg['landmarks'], cfg['landmark_params']


def frames_of(name: str) -> np.ndarray:
    import data as Dm
    data, seq = SETS[name]
    D = Dm.dataset(data)
    if data == 'kitti':
        import kitti as K
        q = K.query_frames(seq)
    else:
        q = D.sampled(seq)
    return q[np.linspace(0, len(q) - 1, N).astype(int)]


def scans(name: str):
    """[(uid, points float32 (n, 3))] of the profile set; read once from the data set, then from the T9 copy."""
    f = T9 / f'scans_{name}.npz'
    if f.exists():
        z = np.load(f)
        n, P = z['n'], z['p']
        o = np.r_[0, np.cumsum(n)]
        return [(str(u), P[o[k]:o[k + 1]].copy()) for k, u in enumerate(z['uid'])]
    import data as Dm
    data, seq = SETS[name]
    D = Dm.dataset(data)
    out, tr = [], []
    for i in frames_of(name):
        t0 = time.perf_counter()
        p = np.asarray(D.scan(seq, int(i)), np.float32)
        tr.append(time.perf_counter() - t0)
        out.append((D.uid(seq, i), p))
    T9.mkdir(parents=True, exist_ok=True)
    np.savez(f, uid=np.array([u for u, _ in out]), n=np.array([len(p) for _, p in out]),
             p=np.concatenate([p for _, p in out]), read_s=np.array(tr))
    return out


def frame(uid: str, p: np.ndarray):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame(uid, np.asarray(p, np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))
