"""Maps built from keyframe poses with errors (docs/proof/pose_error_map.md; review item E6, HeLiPR mirrored pitch).

The map of a query set is built from keyframe scans placed with poses. Here the map keyframe poses carry a known
error (pose-error model, fixed seed), the map and both map-only steps (single-scan views, mode f3; accumulated raw
window views, mode f3_accr) are built again by the code of the stored maps, and the frozen final design runs on it:
single scan (ours_uf) and accumulated query (ours_ufa), two tests and the third test F. Queries, their odometry and
their truth stay as they are; answers are scored against the true query poses (and, apart, through the nearest map
keyframe: the error relative to the map). Model 'none' rebuilds the stored maps; it is the equality check.

Development data, the sample of the tilt test (docs/proof/tilt_test.md; seed 20261226): NCLT 2012-05-26 against the
map 2012-01-15 (lm_test2), control queries against the KITTI 00 map; MulRan Riverside03 against Riverside01, control
queries against DCC01. The control maps carry the same error model (own draw).

  pose_error_map.py poses                       perturbed keyframe poses of every model and map -> BIG/poses (map
                                                builder: map poses only), model table -> BIG/models.json
  pose_error_map.py do --cfg M --key K          map K under model M: build, map-only steps (single, acc), map change
                                                statistics, the queries of K (single, acc) -> BIG/rows
  pose_error_map.py clean --cfg M               delete the map folders and engine caches of model M
  pose_error_map.py table                       decision, labels, checks, tables -> BIG/summary.json, figure

The truth of the queries is read only by `table`. The map builder reads the map poses (perturbed); the map change
statistics read the true map poses (evaluation). Nothing under src/ changes; no threshold moves.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tilt_test as TT  # noqa: E402  (sample, sets, loaders; puts scripts/lidar_benchmarks on the path)

ROOT = Path(__file__).resolve().parents[2]
BIG = Path('/media/leonard/T9/ellipse-recog/pose_error_map')
FIG = ROOT / 'docs' / 'figures' / 'proof' / 'pose_error_map.png'
SEED = 20261227
SETS = TT.SETS
# map key -> (method data, query set, query kind)
KEYS = {'lm_test2': ('nclt', 'nclt', 'own'), 'control_kitti00_lm_test2': ('nclt', 'nclt', 'ctl'),
        'ours_u_Riverside01': ('mulran', 'mulran', 'own'), 'ours_u_DCC01': ('mulran', 'mulran', 'ctl')}
KEY_LIST = list(KEYS)
DRIFT_SPLIT = (1e-3, 1e-2)       # unit process: heading walk 1 mrad/sqrt(m), horizontal position walk 1 cm/sqrt(m)
SEG_LENGTHS = np.arange(100.0, 801.0, 100.0)   # drift rate: KITTI odometry metric over these segment lengths
MERGE_R = 0.6                    # merge radius of the map build (src/ellipse_recog/landmarks/map.py; unified.toml)

# model name -> (family, parameters); the index in this list enters the seed
MODELS = [
    ('none', 'none', {}),
    ('pitch1', 'const', dict(axis='pitch', deg=1.0)), ('pitch2', 'const', dict(axis='pitch', deg=2.0)),
    ('pitch4', 'const', dict(axis='pitch', deg=4.0)),
    ('roll1', 'const', dict(axis='roll', deg=1.0)), ('roll2', 'const', dict(axis='roll', deg=2.0)),
    ('mirror', 'mirror', dict(c=0.0)), ('mirror_c3', 'mirror', dict(c=3.0)),
    ('drift05', 'drift', dict(rate=0.5, lc=False)), ('drift10', 'drift', dict(rate=1.0, lc=False)),
    ('drift05_lc', 'drift', dict(rate=0.5, lc=True, draw='drift05')),
    ('drift10_lc', 'drift', dict(rate=1.0, lc=True, draw='drift10')),
    ('zdrift05', 'zdrift', dict(rate=0.5)), ('zdrift10', 'zdrift', dict(rate=1.0)),
    ('noise_t01', 'noise', dict(t=0.1, r=0.0)), ('noise_t03', 'noise', dict(t=0.3, r=0.0)),
    ('noise_r05', 'noise', dict(t=0.0, r=0.5)), ('noise_r10', 'noise', dict(t=0.0, r=1.0)),
]
MODEL = {m: (f, p) for m, f, p in MODELS}
MIDX = {m: k for k, (m, _, _) in enumerate(MODELS)}


# ---- rotations ------------------------------------------------------------------------------------------------------
def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def expso3(w):
    th = np.linalg.norm(w)
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def zyx(R):
    """yaw, pitch, roll of R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return np.arctan2(R[1, 0], R[0, 0]), np.arcsin(np.clip(-R[2, 0], -1, 1)), np.arctan2(R[2, 1], R[2, 2])


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# ---- pose-error models (map builder: map poses only) ---------------------------------------------------------------
def path_of(P):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]


def seg_rate(P, Q, s):
    """KITTI odometry metric of Q against P: mean over segment starts (every 5th keyframe) and lengths 100-800 m of
    |translation error| / length (%) and rotation error / length (deg per 100 m)."""
    et, er = [], []
    for i in range(0, len(P), 5):
        for L in SEG_LENGTHS:
            j = int(np.searchsorted(s, s[i] + L))
            if j >= len(P):
                break
            A = np.linalg.inv(P[i]) @ P[j]
            B = np.linalg.inv(Q[i]) @ Q[j]
            E = np.linalg.inv(A) @ B
            et.append(np.linalg.norm(E[:3, 3]) / L)
            er.append(rot_deg(E[:3, :3]) / L)
    return 100 * float(np.mean(et)) if et else np.nan, 100 * float(np.mean(er)) if er else np.nan


def drift_walk(P, s, a, b, x, lc=False):
    """Heading random walk psi (sigma x * 1 mrad / sqrt(m)) and horizontal position walk (x * 1 cm / sqrt(m)) along
    the path; the displacement of each step is turned by the heading error. lc (loop-closure-like correction): the
    heading walk becomes a bridge (psi - (s / S) psi_end), the positions are integrated with it, and the remaining
    position error loses a ramp to zero at the end ((s / S) e_end). Returns the poses."""
    ds = np.r_[0.0, np.diff(s)]
    psi = np.cumsum(x * DRIFT_SPLIT[0] * np.sqrt(ds) * a)
    if lc:
        psi = psi - s / s[-1] * psi[-1]
    Q = P.copy()
    for k in range(len(P)):
        Q[k, :3, :3] = Rz(psi[k]) @ P[k, :3, :3]
        if k:
            d = P[k, :3, 3] - P[k - 1, :3, 3]
            n = np.r_[x * DRIFT_SPLIT[1] * np.sqrt(ds[k]) * b[k], 0.0]
            Q[k, :3, 3] = Q[k - 1, :3, 3] + Rz(psi[k]) @ d + n
    if lc:
        e = Q[:, :3, 3] - P[:, :3, 3]
        Q[:, :3, 3] = P[:, :3, 3] + e - (s / s[-1])[:, None] * e[-1]
    return Q


def zwalk(P, s, c, x):
    ds = np.r_[0.0, np.diff(s)]
    Q = P.copy()
    Q[:, 2, 3] += np.cumsum(x * DRIFT_SPLIT[1] * np.sqrt(ds) * c)
    return Q


def scale_to(f, rate):
    """Scale x of a unit process f(x) -> poses such that the KITTI metric equals rate (bisection)."""
    lo, hi = 0.0, 1.0
    while f(hi) < rate:
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if f(mid) < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def perturb(P, model, key):
    """Poses of the map keyframes under a model; info with the seed and the parameters found."""
    fam, prm = MODEL[model]
    s = path_of(P)
    info = dict(model=model, family=fam, **prm)
    if fam == 'none':
        return P.copy(), info
    if fam == 'const':                         # constant body-frame offset: P' = P [R_off 0; 0 1]
        R = (Ry if prm['axis'] == 'pitch' else Rx)(np.radians(prm['deg']))
        Q = P.copy()
        Q[:, :3, :3] = P[:, :3, :3] @ R
        return Q, info
    if fam == 'mirror':                        # ZYX pitch negated, then the constant body pitch c
        Q = P.copy()
        for k in range(len(P)):
            y, p, r = zyx(P[k, :3, :3])
            Q[k, :3, :3] = Rz(y) @ Ry(-p) @ Rx(r) @ Ry(np.radians(prm['c']))
        return Q, info
    seed = [SEED, MIDX[prm.get('draw', model)], KEY_LIST.index(key)]
    rng = np.random.default_rng(seed)
    info['seed'] = seed
    if fam == 'drift':
        a, b = rng.standard_normal(len(P)), rng.standard_normal((len(P), 2))
        x = scale_to(lambda x: seg_rate(P, drift_walk(P, s, a, b, x), s)[0], prm['rate'])
        info['scale'] = x                      # lc: the scale of the open walk of the same draw
        return drift_walk(P, s, a, b, x, prm['lc']), info
    if fam == 'zdrift':
        c = rng.standard_normal(len(P))
        x = scale_to(lambda x: seg_rate(P, zwalk(P, s, c, x), s)[0], prm['rate'])
        info['scale'] = x
        return zwalk(P, s, c, x), info
    if fam == 'noise':                         # independent per keyframe: p + t n, R Exp(r m), n, m ~ N(0, I3)
        n, m = rng.standard_normal((len(P), 3)), rng.standard_normal((len(P), 3))
        Q = P.copy()
        Q[:, :3, 3] += prm['t'] * n
        for k in range(len(P)):
            Q[k, :3, :3] = P[k, :3, :3] @ expso3(np.radians(prm['r']) * m[k])
        return Q, info
    raise ValueError(model)


def map_source(key):
    import data as Dm
    import map_null as MN
    data = KEYS[key][0]
    dn, seq = MN.FIXED_SRC[(data, key)]
    D = Dm.dataset(dn)
    P = D.poses(seq)
    kf = Dm.keyframes(P, np.arange(D.n(seq)), 2.0)
    return D, seq, kf, P[kf]


def pose_file(model, key):
    return BIG / 'poses' / f'{model}__{key}.npz'


def pose_error(P, Q, s):
    ang = np.array([rot_deg(p[:3, :3].T @ q[:3, :3]) for p, q in zip(P, Q)])
    tilt = np.degrees(np.arccos(np.clip(np.einsum('ki,ki->k', P[:, :3, 2], Q[:, :3, 2]), -1, 1)))
    dh = np.hypot(*(Q[:, :2, 3] - P[:, :2, 3]).T)
    dz = np.abs(Q[:, 2, 3] - P[:, 2, 3])
    t, r = seg_rate(P, Q, s)
    q = lambda v, x: float(np.percentile(v, x))   # noqa: E731
    return dict(rot_med=q(ang, 50), rot_p95=q(ang, 95), rot_max=float(ang.max()), tilt_med=q(tilt, 50),
                tilt_p95=q(tilt, 95), dh_med=q(dh, 50), dh_p95=q(dh, 95), dh_max=float(dh.max()), dz_med=q(dz, 50),
                dz_p95=q(dz, 95), dz_max=float(dz.max()), dh_end=float(dh[-1]), seg_t_pct=t, seg_r_deg100m=r,
                path_km=float(s[-1] / 1e3))


def cmd_poses(a):
    out = {}
    for key in KEYS:
        D, seq, kf, P = map_source(key)
        s = path_of(P)
        tp = np.array([zyx(R)[1] for R in P[:, :3, :3]])
        out[f'_true_pitch/{key}'] = dict(med_abs=float(np.degrees(np.median(np.abs(tp)))),
                                         p95_abs=float(np.degrees(np.percentile(np.abs(tp), 95))),
                                         mean=float(np.degrees(tp.mean())), keyframes=len(kf), path_km=float(s[-1] / 1e3))
        for m, _, _ in MODELS:
            Q, info = perturb(P, m, key)
            f = pose_file(m, key)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, Q=Q, kf=kf)
            out[f'{m}/{key}'] = dict(info=info, **pose_error(P, Q, s))
            print(m, key, json.dumps(out[f'{m}/{key}']), flush=True)
    (BIG / 'models.json').write_text(json.dumps(out, indent=1, default=float))


# ---- build, map-only steps, queries ---------------------------------------------------------------------------------
def cfg_wd(model, key):
    # engine cache: wd.parents[2] / demos / boreas / engine = BIG / w / <model> / demos / boreas / engine
    return BIG / 'w' / model / 'm' / key / 'map'


def stats_file(model, key, mode):
    return BIG / 'stats' / f'{model}__{key}__{mode}.npz'


def rows_file(model, key, row):
    return BIG / 'rows' / f'{model}__{key}__{row}.jsonl'


def info_file(model, key):
    return BIG / 'info' / f'{model}__{key}.json'


def raw_of(ex, D, seq, kf):
    from ellipse_recog.landmarks.base import Landmarks

    def raw(j):
        return Landmarks.load(ex.path(D.uid(seq, int(kf[j]))))
    return raw


def map_change(wd, ex, D, seq, kf, Ptrue):
    """Map change statistics (evaluation; reads the true map poses): landmark count, observations kept, near
    duplicates (share of landmarks with a landmark of the same type within 0.3 m, the merge radius, 2 x the merge
    radius), spread of the observations joined into one landmark placed with the true poses, and the offset of the
    landmark from the mean of its true observations."""
    from scipy.spatial import cKDTree
    from ellipse_recog.landmarks.base import Landmarks
    z = np.load(wd / 'landmarks.npz')
    obs = []
    for k, i in enumerate(kf):
        lm = Landmarks.load(ex.path(D.uid(seq, int(i))))
        if len(lm):
            obs.append(np.asarray(lm.xyz, np.float64) @ Ptrue[k, :3, :3].T + Ptrue[k, :3, 3])
    X = np.concatenate(obs)
    own = z['obs_owner']
    if len(X) != len(own):
        raise ValueError('observations do not match the map record')
    ok = own >= 0
    n = len(z['xyz'])
    cnt = np.bincount(own[ok], minlength=n).astype(float)
    mu = np.stack([np.bincount(own[ok], X[ok, c], minlength=n) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    r2 = np.sum((X[ok] - mu[own[ok]]) ** 2, 1)
    rms = np.sqrt(np.bincount(own[ok], r2, minlength=n) / np.maximum(cnt, 1))
    off = z['xyz'] - mu
    dup = {r: np.zeros(n, bool) for r in (0.3, MERGE_R, 2 * MERGE_R)}
    for t in np.unique(z['tag']):
        ii = np.flatnonzero(z['tag'] == t)
        tr = cKDTree(z['xyz'][ii])
        for r in dup:
            dup[r][ii[tr.query_pairs(r, output_type='ndarray').ravel()]] = True
    q = lambda v, x: float(np.percentile(v, x))   # noqa: E731
    return dict(landmarks=int(n), objects=int((z['tag'] == 0).sum()), corners=int((z['tag'] == 1).sum()),
                observations=int(len(own)), obs_kept_share=float(ok.mean()),
                **{f'dup_share_{r:.1f}': float(v.mean()) for r, v in dup.items()},
                spread_med=q(rms, 50), spread_p90=q(rms, 90), off_h_med=q(np.hypot(off[:, 0], off[:, 1]), 50),
                off_h_p90=q(np.hypot(off[:, 0], off[:, 1]), 90), off_z_med=q(np.abs(off[:, 2]), 50),
                off_z_p90=q(np.abs(off[:, 2]), 90))


def check_none(key, wd):
    """Model none: the rebuilt map against the stored map (every array, index) and the map-only files against the
    stored ones (modes f3, f3_accr)."""
    import map_null as MN
    data = KEYS[key][0]
    stored = MN.FIXED_MAPS[(data, key)]
    s, z = np.load(stored / 'landmarks.npz'), np.load(wd / 'landmarks.npz')
    eq = {f: (str(s[f]) == str(z[f]) if f == 'kind' else bool(f in z.files and np.array_equal(s[f], z[f])))
          for f in s.files}
    si, zi = np.load(stored / 'index.npz'), np.load(wd / 'index.npz')
    eq['index'] = all(np.array_equal(si[f], zi[f]) for f in si.files)
    out = dict(map=eq)
    for mode, src in (('single', 'src_f3'), ('acc', 'src_f3_accr')):
        ref = MN.OUT / src / data / f'{key}.npz'
        if not ref.exists():
            out[mode] = 'no stored file'
            continue
        r, m = np.load(ref), np.load(stats_file('none', key, mode))
        out[mode] = {c: bool(c in m.files and np.array_equal(r[c], m[c], equal_nan=True)) for c in r.files}
        out[f'{mode}_ref'] = str(ref.relative_to(ROOT))
    return out


def cmd_do(a):
    import lc as L
    from ellipse_recog.api import MapFrame
    model, key = a.cfg, a.key
    data, sname, kind = KEYS[key]
    D, seq, kf, Ptrue = map_source(key)
    z = np.load(pose_file(model, key))
    if not np.array_equal(z['kf'], kf):
        raise ValueError('keyframes differ from the pose file')
    Q = z['Q']                                   # the map builder gets these poses only
    lcm = L.unified('ours_uf', data)
    ex = lcm.m.extract
    miss = [int(i) for i in kf if not ex.path(D.uid(seq, int(i))).exists()]
    if miss:
        raise RuntimeError(f'{len(miss)} map keyframes without landmark cache')
    wd = cfg_wd(model, key)
    info = json.loads(info_file(model, key).read_text()) if info_file(model, key).exists() else dict(model=model, key=key)
    t0 = time.perf_counter()
    if not (wd / '.built').exists():
        wd.mkdir(parents=True, exist_ok=True)
        lcm.m.build_map((MapFrame(L._frame(D.uid(seq, int(i)), TT.EMPTY), Q[k]) for k, i in enumerate(kf)), wd)
        (wd / '.built').write_text('ok')
        info['build_s'] = time.perf_counter() - t0
    lcm.load(wd)
    if 'change' not in info:
        info['change'] = map_change(wd, ex, D, seq, kf, Ptrue)
    import map_null as MN
    for mode, accum in (('single', False), ('acc', 'raw')):
        f = stats_file(model, key, mode)
        if f.exists():
            continue
        lcm.m.lmrule['top'] = 50
        try:
            tmp = f.with_name(f.stem + '.tmp.npz')
            nrun, dt = MN.run_views(lcm.m, wd, tmp, tag='f3' if mode == 'single' else 'f3_accr', accum=accum,
                                    raw=raw_of(ex, D, seq, kf) if accum else None)
            tmp.replace(f)
        finally:
            lcm.m.lmrule['top'] = 5
        info[f'{mode}_views'], info[f'{mode}_s'] = nrun, dt
        print(model, key, mode, nrun, 'views', f'{dt:.0f} s', flush=True)
    if model == 'none':
        info['check'] = check_none(key, wd)
    info_file(model, key).parent.mkdir(parents=True, exist_ok=True)
    info_file(model, key).write_text(json.dumps(info, indent=1, default=float))
    # queries of this map (method side: uid, landmark cache, odometry of the query drive)
    S = SETS[sname]
    qseq = S['seq']
    Dq = TT.dataset(sname)
    sm = TT.sample()[sname]
    qs = sm['own'] if kind == 'own' else sm['ctl']
    exq = lcm.m.extract
    for row in ('single', 'acc'):
        out = rows_file(model, key, row)
        if out.exists():
            continue
        accum = None
        if row == 'acc':
            allq = [f for f, _ in sm['own'] + sm['ctl']]
            accum = L.Accum(lcm, Dq, qseq, TT.odometry(Dq, sname, allq))
        rows = []
        t1 = time.perf_counter()
        for i, _ in qs:
            i = int(i)
            uid = Dq.uid(qseq, i)
            if row == 'single':
                lm, views = TT.landmarks(exq, Dq, qseq, i, np.eye(3), 'lm'), None
            else:
                lm, views = TT.acc_landmarks(accum, exq, Dq, qseq, i, np.eye(3), 'lm')
            r = dict(T=None) if lm is None else TT.query_with(lcm, lm, uid, views)
            T = r.get('T')
            rows.append(dict(key=key, set=sname, kind=kind, row=row, frame=i, lm_score=r.get('lm_score'),
                             lm_pick=r.get('lm_pick'), lm_margin=r.get('lm_margin'), lm_obj=r.get('lm_obj'),
                             est=None if T is None else [float(v) for v in np.asarray(T).ravel()]))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        tmp.replace(out)
        print(model, key, row, len(rows), 'queries', f'{time.perf_counter() - t1:.0f} s', flush=True)


def cmd_clean(a):
    shutil.rmtree(BIG / 'w' / a.cfg, ignore_errors=True)
    print('cleaned', a.cfg, flush=True)


# ---- evaluation (reads the truth) -----------------------------------------------------------------------------------
def tails(model, key, mode):
    from ellipse_recog.core import map_statistics as MS
    z = dict(np.load(stats_file(model, key, mode)))
    v = MS.view_statistics(z, window=(mode == 'acc'))
    ok = np.isfinite(v['best'])
    tb, tl = MS.tail_model(v['best'][ok]), MS.tail_model(v['lead'][ok])
    return dict(V=int(ok.sum()), tb=tb, tl=tl, to=MS.object_tail(v), level_s=float(MS.level(tb)),
                level_g=float(MS.level(tl)))


def evaluate(model, key, row, truth, mapP):
    """Rows of one model, map and row with S, G, O, F, decisions and both labels (against the true query pose; and
    relative to the map: the answer moved through the true pose of the nearest map keyframe)."""
    import pandas as pd
    from scipy.spatial import cKDTree
    from ellipse_recog.core import map_statistics as MS
    f = rows_file(model, key, row)
    if not f.exists():
        return None, None
    d = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines() if x.strip()])
    st = tails(model, key, row)
    minv = MS.MIN_VIEWS_ACC if row == 'acc' else MS.MIN_VIEWS
    est = d['est'].apply(lambda e: isinstance(e, list)).to_numpy()
    s = np.array([MS.pick_value(v, p) if e else -np.inf for v, p, e in zip(d['lm_score'], d['lm_pick'], est)])
    s = np.where(np.isfinite(s), s, -np.inf)
    g = np.array([float(x) if e and x is not None and np.isfinite(x) else -np.inf for x, e in zip(d['lm_margin'], est)])
    o = np.array([MS.pick_value(v, p) if e else 0.0 for v, p, e in zip(d['lm_obj'], d['lm_pick'], est)])
    has = est & (st['V'] >= minv)
    S, G, O, F, _, ok3 = MS.decide_f(np.where(has, s, -np.inf), np.where(has, g, -np.inf), np.where(has, o, 0.0),
                                  st['tb'], st['tl'], st['to'])
    two = has & (S >= 3) & (G >= 3)
    three = has & ok3
    Ptrue, Q = mapP
    tree = cKDTree(Q[:, :3, 3])
    te, re, tm, rm = (np.full(len(d), np.nan) for _ in range(4))
    for k, (e, fr) in enumerate(zip(d['est'], d['frame'])):
        if not isinstance(e, list):
            continue
        E = np.asarray(e).reshape(4, 4)
        Tg = truth[int(fr)]
        te[k] = np.linalg.norm(E[:3, 3] - Tg[:3, 3])
        re[k] = rot_deg(E[:3, :3].T @ Tg[:3, :3])
        j = tree.query(E[:3, 3])[1]
        E2 = Ptrue[j] @ np.linalg.inv(Q[j]) @ E
        tm[k] = np.linalg.norm(E2[:3, 3] - Tg[:3, 3])
        rm[k] = rot_deg(E2[:3, :3].T @ Tg[:3, :3])

    def lab(ok, t, r):
        x = np.where((t <= 2) & (r <= 5), 'found', np.where(t <= 15, 'near', 'wrong'))
        return np.where(ok, x, 'none')
    d = d.assign(s=s, g=g, o=o, S=S, G=G, O=O, F=F, two=two, three=three, te=te, re=re, tm=tm, rm=rm,
                 lab2=lab(two, te, re), lab3=lab(three, te, re), labm3=lab(three, tm, rm))
    return d, st


def counts(x):
    return [int((x == k).sum()) for k in ('found', 'near', 'wrong', 'none')]


def cmd_table(a):
    import pandas as pd
    models = json.loads((BIG / 'models.json').read_text())
    truth = {s: TT.dataset(s).poses(SETS[s]['seq']) for s in SETS}
    mapP = {}
    for key in KEYS:
        _, _, kf, P = map_source(key)
        mapP[key] = P
    res = dict(models=models, checks={}, rows=[], maps={}, wrong=[], control=[])
    tilt = pd.read_pickle(TT.OUT / 'rows.pkl')
    tilt = tilt[(tilt['form'] == 'lm') & (tilt['tilt'] == 0)].drop_duplicates(['set', 'row', 'kind', 'frame'])
    allrows = []
    for m, _, _ in MODELS:
        for key, (data, sname, kind) in KEYS.items():
            if info_file(m, key).exists():
                res['maps'][f'{m}/{key}'] = json.loads(info_file(m, key).read_text())
            if not pose_file(m, key).exists():
                continue
            Q = np.load(pose_file(m, key))['Q']
            for row in ('single', 'acc'):
                d, st = evaluate(m, key, row, truth[sname], (mapP[key], Q))
                if d is None:
                    continue
                d['model'] = m
                allrows.append(d)
                fo = d[d['lab3'] == 'found']
                rec = dict(model=m, key=key, set=sname, kind=kind, row=row, n=len(d), level_s=st['level_s'],
                           level_g=st['level_g'], views=st['V'], two=counts(d['lab2']), three=counts(d['lab3']),
                           three_map=counts(d['labm3']), answers2=int(d['two'].sum()), answers3=int(d['three'].sum()),
                           found_te_med=float(fo['te'].median()) if len(fo) else None,
                           found_re_med=float(fo['re'].median()) if len(fo) else None,
                           found_te_p90=float(fo['te'].quantile(0.9)) if len(fo) else None,
                           ans_tm_med=float(d.loc[d['three'], 'tm'].median()) if d['three'].any() else None,
                           ans_te_med=float(d.loc[d['three'], 'te'].median()) if d['three'].any() else None)
                res['rows'].append(rec)
                for r in d[(d['two']) & ((kind == 'ctl') | (d['te'] > 15))].itertuples():
                    res['control' if kind == 'ctl' else 'wrong'].append(dict(
                        model=m, key=key, row=row, frame=int(r.frame), te=float(r.te), re=float(r.re), tm=float(r.tm),
                        S=float(r.S), G=float(r.G), F=float(r.F), three=bool(r.three)))
                if m == 'none':            # rows against the tilt test's 0 deg rows (stored rows, lm form)
                    t = tilt[(tilt['set'] == sname) & (tilt['row'] == row) & (tilt['kind'] == kind)].set_index('frame')
                    dd = d.set_index('frame')
                    com = dd.index.intersection(t.index)
                    ds = np.abs(np.where(np.isfinite(dd.loc[com, 's']), dd.loc[com, 's'], 0)
                                - np.where(np.isfinite(t.loc[com, 's']), t.loc[com, 's'], 0))
                    dg = np.abs(np.where(np.isfinite(dd.loc[com, 'g']), dd.loc[com, 'g'], 0)
                                - np.where(np.isfinite(t.loc[com, 'g']), t.loc[com, 'g'], 0))
                    pe = [(a_ is None) == (not isinstance(b_, list)) and (a_ is None or np.array_equal(a_, b_))
                          for a_, b_ in zip(t.loc[com, 'est'], dd.loc[com, 'est'])]
                    two_only = bool(t['two_only'].any())
                    acc = (dd.loc[com, 'two'] if two_only else dd.loc[com, 'three']).to_numpy(bool)
                    res['checks'][f'rows/{key}/{row}'] = dict(
                        queries=len(com), max_ds=float(ds.max()), max_dg=float(dg.max()), same_pose=int(sum(pe)),
                        same_decision=int((acc == t.loc[com, 'acc'].to_numpy(bool)).sum()),
                        tilt_rows_two_tests_only=two_only)
    for k, v in res['maps'].items():
        if k.startswith('none/') and 'check' in v:
            res['checks'][f'build/{k}'] = v['check']
    d = pd.concat(allrows, ignore_index=True)
    d.drop(columns=['lm_score', 'lm_obj']).to_pickle(BIG / 'rows.pkl')
    # query by query against model none (own queries, three tests)
    base = d[d['model'] == 'none'].set_index(['key', 'row', 'frame'])['lab3']
    res['transitions'] = {}
    for (m, key, row), g in d[d['kind'] == 'own'].groupby(['model', 'key', 'row']):
        b = base.loc[[(key, row, f) for f in g['frame']]].to_numpy()
        res['transitions'][f'{m}/{key}/{row}'] = dict(
            lost=int(((b == 'found') & (g['lab3'].to_numpy() != 'found')).sum()),
            gained=int(((b != 'found') & (g['lab3'].to_numpy() == 'found')).sum()))
    (BIG / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    tab = pd.DataFrame([dict(model=r['model'], set=r['set'], kind=r['kind'], row=r['row'],
                             two='/'.join(map(str, r['two'])), three='/'.join(map(str, r['three'])),
                             map3='/'.join(map(str, r['three_map'])), te=r['found_te_med'], re=r['found_re_med'],
                             lev=f"{r['level_s']:.1f}/{r['level_g']:.1f}") for r in res['rows']])
    print(tab.to_string(index=False))
    print(json.dumps(res['checks'], indent=1, default=float))
    figure(res)


def figure(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in res['rows'] if r['kind'] == 'own']
    order = [m for m, _, _ in MODELS]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(order))
    for (sname, row), col, mk, dx in ((('nclt', 'single'), 'C0', 'o', -0.24), (('nclt', 'acc'), 'C0', 's', -0.08),
                                      (('mulran', 'single'), 'C1', 'o', 0.08), (('mulran', 'acc'), 'C1', 's', 0.24)):
        name = f"{'NCLT' if sname == 'nclt' else 'MulRan'}, {'single scan' if row == 'single' else 'accumulated'}"
        for lab, fill in (('three', True), ('three_map', False)):
            y = [next((r[lab][0] / r['n'] for r in rows if r['model'] == m and r['set'] == sname and r['row'] == row),
                      np.nan) for m in order]
            ax.plot(x + dx, y, mk, ls='none', ms=5, color=col, mfc=col if fill else 'none',
                    label=f"{name}, {'true poses' if fill else 'relative to the map'}")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=60, ha='right')
    ax.set_ylim(0, 1)
    ax.set_xlabel('pose-error model of the map keyframes')
    ax.set_ylabel('found share of the own queries')
    ax.set_title('Found answers on maps built from poses with errors')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print(FIG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['poses', 'do', 'clean', 'table'])
    ap.add_argument('--cfg', default='none')
    ap.add_argument('--key', default='lm_test2', choices=KEY_LIST)
    a = ap.parse_args()
    {'poses': cmd_poses, 'do': cmd_do, 'clean': cmd_clean, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
