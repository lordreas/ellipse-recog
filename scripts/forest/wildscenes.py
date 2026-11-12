"""Wild-Places / WildScenes forests with the generic object extractor (no tree feature, no TreeLoc++ input).

Data: the labelled 3D clouds of WildScenes (CSIRO, doi 10.25919/aetq-q420) under data/datasets/wildscenes:
WildScenes3d/<SEQ>/Clouds/<stamp>.bin (float32 x, y, z, sensor frame, one accumulated submap per stamp) and
poses3d.csv (stamp, x, y, z, qw, qx, qy, qz in the frame shared by the sequences of one forest).
Sequences: Venman V-01, V-02, V-03; Karawatha K-01, K-03 (V-04, K-02, K-04 are not in the public lists).

The pipeline is the frozen DigiForests one (scripts/forest/d2_digiforests.py, configs/forest/d2.toml):
ground levelling and the second levelling from thin vertical clusters (scan only), the "trunks" values of
the generic extractor, map = merged landmarks of one whole sequence, query = each submap of another
sequence; engine with votes in (x, y, z, heading) and the 4-DoF fit; every top group is stored, decisions are
applied afterwards (line 6.5 + 0.5 N frozen on DigiForests M1; ratio rule count >= 3 x best other group).

    wildscenes.py extract --forest venman      # objects of every submap
    wildscenes.py level2 --forest venman
    wildscenes.py eval --forest venman --map-session V-01 [--qstride 2]
"""
from __future__ import annotations

import argparse, sys, time, json, tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2_digiforests as D  # noqa: E402
from digiforests import REPO, extract_objects, level_transform, axis_level  # noqa: E402

DATA = REPO / 'data' / 'datasets' / 'wildscenes' / 'WildScenes3d'
FORESTS = {'venman': ['V-01', 'V-02', 'V-03'], 'karawatha': ['K-01', 'K-03']}


def poses(seq):
    d = pd.read_csv(DATA / seq / 'poses3d.csv', sep=r'\s+', engine='python', header=0,
                    names=['date', 'time', 'stamp', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']) if False else None
    rows = []
    for line in (DATA / seq / 'poses3d.csv').read_text().splitlines()[1:]:
        parts = line.replace('"', '').split()
        v = [float(t) for t in parts[-8:]]
        rows.append(v)
    a = np.array(rows)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(a[:, [5, 6, 7, 4]]).as_matrix()
    T[:, :3, 3] = a[:, 1:4]
    return a[:, 0], T


def files(seq):
    return sorted((DATA / seq / 'Clouds').glob('*.bin'))


def extract(a):
    params = tomllib.loads(D.CFG.read_text())['extract'][a.variant]
    D.OUT.mkdir(parents=True, exist_ok=True)
    for seq in FORESTS[a.forest]:
        dst = D.OUT / f'{a.forest}_{seq}_{a.variant}.npz'
        if dst.exists():
            print('exists', dst); continue
        st, T = poses(seq)
        fl = files(seq)
        fs = np.array([float(f.stem) for f in fl])
        match = np.array([int(np.argmin(np.abs(st - t))) for t in fs])
        assert np.abs(st[match] - fs).max() < 0.01, 'cloud without pose'
        objs, Ls, tilt, times = [], [], [], []
        for f in fl:
            p = np.fromfile(f, np.float32).reshape(-1, 3).astype(np.float64)
            t0 = time.perf_counter()
            L, li = level_transform(p)
            x, _ = extract_objects(p @ L[:3, :3].T, params)
            times.append(time.perf_counter() - t0); objs.append(x); Ls.append(L); tilt.append(li.get('tilt_deg', np.nan))
        n = np.array([len(o) for o in objs])
        np.savez_compressed(dst, files=np.array([f.name for f in fl]), T=T[match], L=np.array(Ls), tilt=np.array(tilt), n_obj=n,
                            obj=np.concatenate(objs), obj_off=np.r_[0, np.cumsum(n)], stem=np.zeros((0, 3)), stem_off=np.zeros(1, int),
                            stem_fine=-1, extract_s=np.array(times), params=json.dumps(params))
        print(seq, 'submaps', len(fl), 'objects q10/50/90', np.percentile(n, [10, 50, 90]), 'extract s median %.2f' % np.median(times), flush=True)


def level2(a):
    for seq in FORESTS[a.forest]:
        z = np.load(D.OUT / f'{a.forest}_{seq}_{a.variant}.npz')
        L2s, nax, t1, t2 = [], [], [], []
        for k, f in enumerate(z['files']):
            p = np.fromfile(DATA / seq / 'Clouds' / str(f), np.float32).reshape(-1, 3).astype(np.float64)
            L = z['L'][k]
            L2, n = axis_level(p @ L[:3, :3].T)
            L2s.append(L2); nax.append(n); T = z['T'][k]
            t1.append(np.degrees(np.arccos(np.clip((T @ np.linalg.inv(L))[2, 2], -1, 1))))
            t2.append(np.degrees(np.arccos(np.clip((T @ np.linalg.inv(L2 @ L))[2, 2], -1, 1))))
        np.savez_compressed(D.OUT / f'{a.forest}_{seq}_level2.npz', files=z['files'], L2=np.array(L2s), n_axes=np.array(nax),
                            tilt_ground=np.array(t1), tilt_axes=np.array(t2))
        print(seq, 'axes median', np.median(nax), 'tilt vs pose vertical: ground q50 %.2f q90 %.2f, axes q50 %.2f q90 %.2f' % (
            *np.percentile(t1, [50, 90]), *np.percentile(t2, [50, 90])), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['extract', 'level2', 'eval'])
    ap.add_argument('--forest', default='venman')
    ap.add_argument('--variant', default='trunks')
    ap.add_argument('--map-session', default='')
    ap.add_argument('--qstride', type=int, default=1)
    ap.add_argument('--name', default='')
    ap.add_argument('--debug', type=int, default=0)
    a = ap.parse_args()
    if a.stage == 'extract':
        extract(a)
    elif a.stage == 'level2':
        level2(a)
    else:                                   # reuse the DigiForests evaluation with the sequences as sessions
        D.sessions = lambda plot: [Path(s) for s in FORESTS[plot]]
        D.session_name = lambda s: s.name
        G = '"vote_dof": "gravity", "accept_count": 0.0, "accept_slope": 0.0, "extra": {"fit": "gravity", "lookup_chunk": 128}'
        ns = argparse.Namespace(plot=a.forest, variant=a.variant, kind='objects', part='report', name=a.name or f'ws_{a.forest}_m{a.map_session}',
                                stride=1, qstride=a.qstride, engine_json='{' + G + '}', chance=False, debug=a.debug, force=False,
                                level2=True, map_session=a.map_session)
        D.evaluate(ns)
