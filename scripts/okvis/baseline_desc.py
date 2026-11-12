"""BRISK descriptor of every observation of the OKVIS2-X export (input of the feature-only baselines).

``raw/final_map.g2o`` lists, per state and camera, all keypoints in keypoint-index order
(``FRAME:KEYPOINT state cam u v size BRISK2 <48 bytes hex>``); ``observations.csv`` gives the keypoint index
(``kpt``) of every observation. Output ``obs_brisk.npz`` in the sequence folder: ``desc`` (O, 48) uint8 in the
row order of ``observations.csv`` (= the ``obs_*`` arrays of ``load_okvis``), ``kp_uv`` (O, 2) the keypoint
position from the g2o file (checked against the observation's u, v) and ``kp_size`` (O,).

Usage: env -u PYTHONPATH uv run python scripts/okvis/baseline_desc.py [SEQ ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / 'data' / 'work' / 'demos' / 'euroc' / 'okvis'
SEQS = ['MH_01_easy', 'MH_02_easy', 'MH_03_medium', 'MH_04_difficult', 'MH_05_difficult',
        'V1_01_easy', 'V1_02_medium', 'V1_03_difficult', 'V2_01_easy', 'V2_02_medium', 'V2_03_difficult']


def keypoints(g2o: Path) -> dict:
    """(state, cam) -> (uv (n, 2), size (n,), desc (n, 48) uint8) in keypoint-index order."""
    acc: dict = {}
    with open(g2o) as f:
        for line in f:
            if not line.startswith('FRAME:KEYPOINT'):
                continue
            v = line.split()
            acc.setdefault((int(v[1]), int(v[2])), []).append((float(v[3]), float(v[4]), float(v[5]), v[7]))
    out = {}
    for k, rows in acc.items():
        uv = np.array([[r[0], r[1]] for r in rows])
        size = np.array([r[2] for r in rows])
        desc = np.frombuffer(bytes.fromhex(''.join(r[3] for r in rows)), dtype=np.uint8).reshape(len(rows), 48)
        out[k] = (uv, size, desc)
    return out


def extract(seq: str) -> dict:
    d = WORK / seq
    kp = keypoints(d / 'raw' / 'final_map.g2o')
    ob = pd.read_csv(d / 'observations.csv')
    desc = np.zeros((len(ob), 48), np.uint8)
    uv = np.zeros((len(ob), 2))
    size = np.zeros(len(ob))
    for (s, c), g in ob.groupby(['state_id', 'cam']):
        kuv, ksz, kd = kp[(int(s), int(c))]
        i = g.index.to_numpy()
        k = g.kpt.to_numpy()
        desc[i], uv[i], size[i] = kd[k], kuv[k], ksz[k]
    err = np.abs(uv - ob[['u', 'v']].to_numpy()).max()
    np.savez_compressed(d / 'obs_brisk.npz', desc=desc, kp_uv=uv, kp_size=size,
                        note=np.array('BRISK2 descriptor (48 bytes) of each row of observations.csv, from final_map.g2o'))
    return dict(seq=seq, n_obs=len(ob), max_uv_diff_px=float(err))


if __name__ == '__main__':
    for s in (sys.argv[1:] or SEQS):
        print(extract(s), flush=True)
