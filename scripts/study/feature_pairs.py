"""Scale plan S5, step 2a: object pairs for the repeatability and selectivity study (evaluation side).

Reads the per-frame features of ``feature_extract.py`` and the frozen landmark maps (read only) and writes
``data/work/demos/scale/features/pairs_<region>.npz``:

- map objects: the features of every observation (the objects of one map keyframe, in the order of
  ``LandmarkMap.obs_kf`` / ``obs_owner``; the count per keyframe is checked) and per map object the median over
  its observations (``Fm``; NaN when not every observation was extracted, i.e. outside the stretches);
- true pairs: every query object moved with the true pose (from the stored runs) whose nearest map object lies
  within 0.8 m (the hash radius), if that map object has all observations extracted;
- random pairs: every query object with one map object drawn at random from the map objects of the region
  (Glen Shields: map objects within 100 m of a query of the split; freeway: the stretches).

Per pair: query, set, sequence, query object range, horizontal viewing angle at the object between the query
sensor and each map observation's sensor (median and smallest over the observations), the distance.
Ground truth is read here only (evaluation).

  env -u PYTHONPATH uv run python scripts/study/feature_pairs.py --region gs_validation
  env -u PYTHONPATH uv run python scripts/study/feature_pairs.py --region freeway
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_lookup import REPO, W, map_landmarks  # noqa: E402

sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.eval.runner import load_results  # noqa: E402
from ellipse_recog.landmarks.object_features import NAMES  # noqa: E402

FEAT = W / 'demos' / 'scale' / 'features'
RADIUS = 0.8
REGION = {'gs_validation': ('outbound', ['engine-tri-val'], 100.0),
          'gs_test': ('outbound', ['engine-tri-test-ab', 'engine-tri-test-c', 'engine-tri-test-de'], 100.0),
          'freeway': ('freeway', ['freeway-tri', 'freeway-tri-fc'], None)}


def frame_file(uid: str):
    z = np.load(FEAT / 'frames' / uid[:2] / f'{uid}.npz')
    return z['xyz'].astype(np.float64), z['F'].astype(np.float64), z['geom'].astype(np.float64)


def map_features(lm, fr: pd.DataFrame):
    """Observation features in the order of ``lm.obs_kf`` and the median per map object."""
    kf = lm.obs_kf
    assert np.all(np.diff(kf) >= 0), 'observations are not in keyframe order'
    nobs = len(kf)
    Fo = np.full((nobs, len(NAMES)), np.nan)
    Go = np.full((nobs, 7), np.nan)
    have = np.zeros(nobs, bool)
    pos_err = []
    for k in fr.loc[fr['role'] == 'map', 'kf'].astype(int).unique():
        a, b = np.searchsorted(kf, k, 'left'), np.searchsorted(kf, k, 'right')
        uid = fr.loc[(fr['role'] == 'map') & (fr['kf'] == k), 'uid'].iloc[0]
        xyz, F, G = frame_file(uid)
        if len(xyz) != b - a:
            raise RuntimeError(f'keyframe {k}: {len(xyz)} objects, map has {b - a} observations')
        Fo[a:b], Go[a:b], have[a:b] = F, G, True
        T = lm.keyframes[k]
        own = lm.obs_owner[a:b]
        ok = own >= 0
        if ok.any():
            p = xyz[ok] @ T[:3, :3].T + T[:3, 3]
            pos_err.append(np.linalg.norm(p - lm.xyz[own[ok]], axis=1))
    own = lm.obs_owner
    n = len(lm)
    total = np.bincount(own[own >= 0], minlength=n)
    got = np.bincount(own[(own >= 0) & have], minlength=n)
    complete = (total > 0) & (got == total)
    Fm = np.full((n, len(NAMES)), np.nan)
    sel = (own >= 0) & have
    order = np.argsort(own[sel], kind='stable')
    o, f = own[sel][order], Fo[sel][order]
    starts = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], len(o)]):
        if complete[o[s]]:
            Fm[o[s]] = np.nanmedian(f[s:e], axis=0) if e - s > 1 else f[s]
    pe = np.concatenate(pos_err) if pos_err else np.zeros(0)
    return Fo, Go, have, Fm, complete, pe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', choices=list(REGION), required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    split, runs, near = REGION[a.region]
    fr = pd.read_csv(FEAT / f'frames_{a.region}.csv')
    if a.region == 'gs_test':                     # the map keyframes are those of the validation list
        fr = pd.concat([pd.read_csv(FEAT / 'frames_gs_validation.csv').query("role == 'map'"), fr[fr['role'] == 'query']])
    lm = map_landmarks(split)
    Fo, Go, have, Fm, complete, pe = map_features(lm, fr)
    print(f'{a.region}: {len(lm)} map objects, complete {complete.sum()}; observations extracted {have.sum()}; '
          f'observation to merged object distance median {np.median(pe):.3f} m, p99 {np.quantile(pe, .99):.3f} m')
    gt = pd.concat([load_results(W / 'runs' / r)[['uid', 'gt']] for r in runs]).drop_duplicates('uid')
    q = fr[fr['role'] == 'query'].merge(gt, on='uid', how='left', validate='many_to_one')
    q = q[q['set'].isin(['A', 'B', 'B2', 'C', 'D', 'FA', 'FB', 'FC'])].reset_index(drop=True)
    assert q['gt'].notna().all()
    qmeta = pd.read_csv(REPO / 'configs' / 'splits' / split / 'queries.csv')[['sequence', 'lidar_stamp', 'near_map_m']]
    q = q.drop(columns=[c for c in ('near_map_m',) if c in q]).merge(qmeta, on=['sequence', 'lidar_stamp'], how='left')
    tree = cKDTree(lm.xyz)
    # region of the random pairs
    if near is not None:
        qxy = np.stack([np.asarray(g, float).reshape(4, 4)[:2, 3] for g in q['gt']])
        dq, _ = cKDTree(qxy).query(lm.xyz[:, :2])
        region = complete & (dq <= near)
    else:
        region = complete.copy()
    reg_ids = np.flatnonzero(region)
    print(f'  region of the random pairs: {len(reg_ids)} map objects')
    # observation sensor positions per map object
    own = lm.obs_owner
    obs_sensor = lm.keyframes[lm.obs_kf][:, :2, 3]
    rng = np.random.default_rng(a.seed)
    T_rows, R_rows, QF, QG, QX = [], [], [], [], []
    nq_obj = 0
    for i, r in enumerate(q.itertuples()):
        xyz, F, G = frame_file(r.uid)
        if not len(xyz):
            continue
        T = np.asarray(r.gt, float).reshape(4, 4)
        p = xyz @ T[:3, :3].T + T[:3, 3]
        d, m = tree.query(p)
        base = nq_obj
        nq_obj += len(xyz)
        QF.append(F)
        QG.append(G)
        QX.append(p)
        hit = (d <= RADIUS) & complete[m]
        for j in np.flatnonzero(hit):
            T_rows.append((i, base + j, m[j], d[j]))
        rand = reg_ids[rng.integers(0, len(reg_ids), len(xyz))]
        for j in range(len(xyz)):
            R_rows.append((i, base + j, rand[j], np.linalg.norm(p[j] - lm.xyz[rand[j]])))
    QF, QG, QX = np.concatenate(QF), np.concatenate(QG), np.concatenate(QX)
    Tr, Rr = np.array(T_rows), np.array(R_rows)
    # viewing angle at the object: query sensor against every map observation's sensor (horizontal)
    by_owner = pd.Series(np.arange(len(own))[own >= 0]).groupby(own[own >= 0]).apply(np.asarray).to_dict()
    qpos = np.stack([np.asarray(g, float).reshape(4, 4)[:2, 3] for g in q['gt']])
    ang_med, ang_min, nob = [], [], []
    for qi, qo, mo, _ in Tr:
        qi, qo, mo = int(qi), int(qo), int(mo)
        c = lm.xyz[mo, :2]
        vq = qpos[qi] - c
        vo = obs_sensor[by_owner[mo]] - c
        cosang = (vo @ vq) / np.maximum(np.linalg.norm(vo, axis=1) * np.linalg.norm(vq), 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        ang_med.append(np.median(ang))
        ang_min.append(ang.min())
        nob.append(len(ang))
    np.savez_compressed(
        FEAT / f'pairs_{a.region}.npz', names=np.array(NAMES), Fm=Fm, complete=complete, region=region, Fo=Fo, Go=Go,
        obs_have=have, obs_owner=own, obs_kf=lm.obs_kf, QF=QF, QG=QG, QX=QX,
        t_query=Tr[:, 0].astype(np.int32), t_qobj=Tr[:, 1].astype(np.int64), t_mobj=Tr[:, 2].astype(np.int64),
        t_dist=Tr[:, 3], t_ang_med=np.array(ang_med), t_ang_min=np.array(ang_min), t_nobs=np.array(nob),
        r_query=Rr[:, 0].astype(np.int32), r_qobj=Rr[:, 1].astype(np.int64), r_mobj=Rr[:, 2].astype(np.int64),
        q_uid=q['uid'].to_numpy().astype(str), q_set=q['set'].to_numpy().astype(str),
        q_seq=q['sequence'].to_numpy().astype(str), q_near=q['near_map_m'].to_numpy(float),
        q_stretch=q['stretch'].to_numpy(int) if 'stretch' in q else np.full(len(q), -1))
    print(f'  queries {len(q)}, query objects {len(QF)}, true pairs {len(Tr)} '
          f'({len(Tr) / len(QF) * 100:.0f}% of the query objects), random pairs {len(Rr)}')


if __name__ == '__main__':
    main()
