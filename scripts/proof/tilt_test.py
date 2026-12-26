"""Open item M12 (docs/proof/tilt_test.md): how the final design behaves when the vertical of the query is wrong.

The method assumes a levelled query (z up): the triple key holds height differences and the vote is over x, y, z and
heading. Here the query is tilted by a known angle about a horizontal axis, on development data only, and the
unchanged pipeline runs (same engine, same map, same map statistics, decision with three tests). Two forms:

  scan  the query point cloud (as the front-end receives it) is rotated before the front-end; the landmarks are
        extracted again from the tilted cloud (no landmark cache read or written).
  lm    the landmarks of the untilted scan (landmark cache) are rotated; key, vote, pose and decision run on them.
        This separates the effect on the extraction from the effect on the matching.

Accumulated query (ours_ufa): the sensor is tilted rigidly on the vehicle. Form lm: the joined window (query frame)
is rotated as one. Form scan: every scan of the window is rotated, extracted again, and moved into the query frame by
R T R^T (T = the stored odometry step of the untilted run; a tilted mount sees the same motion in its own frame).

Tilt R = rotation by angle t about axis a: roll a = x (forward), pitch a = y (left), rand a = (cos phi, sin phi, 0)
with phi drawn per query (fixed seed). Points and landmarks: q = R p. Truth of the tilted query: T_gt R^T (the same
place; the 6-DoF answer can hold the tilt). Found: answer within 2 m and 5 deg of T_gt R^T (rotation angle of the
full 3-D rotation difference).

  tilt_test.py sample                      fixed sample (seed 20261226) -> OUT/sample.json
  tilt_test.py cache --set S               query scans (and window scans of the accumulated scan-tilt subsample) from
                                           the NAS to OUT/scans (float32 points as the front-end receives them)
  tilt_test.py run --set S --row single|acc --form scan|lm --kind own|ctl [--part k --nparts n]
                                           OUT/res/<set>_<row>_<form>_<kind>_p<k>of<n>.jsonl (one line per query
                                           and tilt; resumes per file)
  tilt_test.py table                       decision, labels, check, tables -> OUT/summary.json, figure

The ground truth is read only by `table` (labels) and by `sample` (none: the sample is drawn from the frame list).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'paper_tables', 'fp_audit'):
    sys.path.insert(0, str(ROOT / 'scripts' / p))
OUT = Path('/media/leonard/T9/ellipse-recog/tilt_test')
FIG = ROOT / 'docs' / 'figures' / 'proof' / 'tilt_test.png'
LB = ROOT / 'data' / 'work' / 'demos' / 'lidar_benchmarks'
SEED = 20261226
N_OWN = 1000
N_ACC_SCAN = (300, 100)          # accumulated scan tilt: first 300 own and first 100 control queries of the sample
TILTS = (1.0, 2.0, 3.0, 5.0, 7.5, 10.0)
AXES = ('roll', 'pitch', 'rand')
CONFIGS = [('none', 0.0)] + [(a, t) for a in AXES for t in TILTS]
SETS = {   # development sets with fixed maps (docs/final_design_f.md section 1; docs/map_null.md section 1)
    'nclt': dict(data='nclt', seq='2012-05-26', run='nclt_xs', own='lm_test2', ctl='control_kitti00_lm_test2'),
    'mulran': dict(data='mulran', seq='Riverside03', run='mulran_xs', own='ours_u_Riverside01', ctl='ours_u_DCC01'),
}
METHOD = {'single': 'ours_uf', 'acc': 'ours_ufa'}
EMPTY = np.zeros((0, 3), np.float32)


def rot(axis, t, phi):
    if axis == 'none' or t == 0:
        return np.eye(3)
    a = {'roll': np.array([1.0, 0, 0]), 'pitch': np.array([0, 1.0, 0]),
         'rand': np.array([np.cos(phi), np.sin(phi), 0.0])}[axis]
    th = np.radians(t)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def stored(sname, row, kind):
    S = SETS[sname]
    f = LB / S['run'] / 'runs' / METHOD[row] / f'{S["seq"]}_{"own" if kind == "own" else "control"}.jsonl'
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def cmd_sample(a):
    out = {}
    rng = np.random.default_rng(SEED)
    for sname in SETS:
        own = [r['frame'] for r in stored(sname, 'single', 'own')]
        ctl = [r['frame'] for r in stored(sname, 'single', 'ctl')]
        for row in ('acc',):               # the accumulated row holds the same frames
            if [r['frame'] for r in stored(sname, row, 'own')] != own or \
                    [r['frame'] for r in stored(sname, row, 'ctl')] != ctl:
                raise ValueError(f'{sname}: frames of the accumulated row differ')
        so = [int(own[k]) for k in rng.choice(len(own), N_OWN, replace=False)]
        sc = [int(ctl[k]) for k in rng.permutation(len(ctl))]
        out[sname] = dict(own=[[f, float(rng.uniform(0, 2 * np.pi))] for f in so],
                          ctl=[[f, float(rng.uniform(0, 2 * np.pi))] for f in sc])
        print(sname, 'own', len(so), 'of', len(own), 'control', len(sc), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'sample.json').write_text(json.dumps(out))


def sample():
    return json.loads((OUT / 'sample.json').read_text())


def dataset(sname):
    import data as Dm
    return Dm.dataset(SETS[sname]['data'])


def odometry(D, sname, frames):
    import lc as L
    import xs as X
    S = SETS[sname]
    need = L.Accum.need(D, S['seq'], np.asarray(frames, int), D.n(S['seq']))
    return X.odometry_at(D, X.out_root(S['data']), S['seq'], need, repair=False)   # odometry of the stored dev rows


def acc_scan_frames(sm):
    return sm['own'][:N_ACC_SCAN[0]], sm['ctl'][:N_ACC_SCAN[1]]


def window_frames(D, sname, sm):
    """Window scans of the accumulated scan-tilt subsample (all scans the windows may read)."""
    import lc as L
    o, c = acc_scan_frames(sm)
    fr = [f for f, _ in o + c]
    allq = [f for f, _ in sm['own'] + sm['ctl']]
    acc = L.Accum(None, D, SETS[sname]['seq'], odometry(D, sname, allq))
    out = set()
    for f in fr:
        out.update(acc.views(int(f)))
    return sorted(out)


def scan_path(uid):
    return OUT / 'scans' / uid[:12] / f'{uid}.npy'


def get_scan(D, seq, i):
    p = scan_path(D.uid(seq, i))
    if p.exists():
        return np.load(p)
    return D.scan(seq, i)


def cmd_cache(a):
    D = dataset(a.set)
    seq = SETS[a.set]['seq']
    sm = sample()[a.set]
    fr = [f for f, _ in sm['own'] + sm['ctl']]
    fr = fr + [f for f in window_frames(D, a.set, sm) if f not in set(fr)]
    t0 = time.perf_counter()
    n = 0
    for k, i in enumerate(fr):
        p = scan_path(D.uid(seq, int(i)))
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        x = D.scan(seq, int(i)).astype(np.float32)
        tmp = p.with_name(p.stem + '.tmp.npy')
        np.save(tmp, x)
        tmp.replace(p)
        n += 1
        if k % 200 == 0:
            print(a.set, k, 'of', len(fr), f'{time.perf_counter() - t0:.0f} s', flush=True)
    print(a.set, 'cache done', len(fr), 'scans,', n, 'new', f'{time.perf_counter() - t0:.0f} s', flush=True)


def tilt_lm(lm, R):
    from ellipse_recog.landmarks.base import Landmarks
    if np.allclose(R, np.eye(3)):
        return lm
    return Landmarks((np.asarray(lm.xyz, float) @ R.T).astype(np.float32), lm.saliency, lm.size, lm.features,
                     lm.kind, lm.extract_s, lm.tag)


def query_with(lcm, lm, uid, views=None):
    """The unchanged query of the method on the given landmarks (as lc.Accum feeds its joined window)."""
    mm = lcm.m
    ex = mm.extract
    mm.extract = lambda frame: lm
    mm.query_views = views
    try:
        return lcm.query(EMPTY, uid)
    finally:
        mm.extract, mm.query_views = ex, None


def landmarks(ex, D, seq, i, R, form):
    """Landmarks of scan i under tilt R: form lm = cached landmarks rotated; form scan = extracted from the rotated
    points (extractor called directly: the landmark cache is neither read nor written)."""
    from ellipse_recog.api import Frame  # noqa: F401
    import lc as L
    uid = D.uid(seq, i)
    if form == 'lm':
        return tilt_lm(ex(L._frame(uid, EMPTY if ex.path(uid).exists() else D.scan(seq, i))), R)
    p = get_scan(D, seq, i)
    q = (p.astype(np.float64) @ R.T).astype(np.float32)
    return ex.extractor.extract(L._frame(uid, q))


def acc_landmarks(accum, ex, D, seq, i, R, form):
    """lc.Accum.query with the tilt: the same window, caps and order (code copied from lc.Accum.query)."""
    from ellipse_recog.landmarks.base import Landmarks
    parts = [landmarks(ex, D, seq, i, R if form == 'scan' else np.eye(3), form)]
    for j in accum.views(i):
        lj = landmarks(ex, D, seq, int(j), R if form == 'scan' else np.eye(3), form)
        T = np.linalg.inv(accum.P[i]) @ accum.P[j]
        if form == 'scan':                       # the step seen by the tilted mount: R T R^T
            Rt = np.eye(4)
            Rt[:3, :3] = R
            T = Rt @ T @ Rt.T
        k = np.arange(len(lj))
        if lj.tag is not None:
            c = k[lj.tag == 1]
            c = c[np.argsort(-np.asarray(lj.saliency)[c], kind='stable')[:accum.CAP]]
            k = np.sort(np.r_[k[lj.tag != 1], c])
        if sum(len(q) for q in parts) + len(k) > accum.MAXQ:
            break
        parts.append(Landmarks((np.asarray(lj.xyz, float)[k] @ T[:3, :3].T + T[:3, 3]).astype(np.float32),
                               np.asarray(lj.saliency)[k], np.asarray(lj.size)[k], {}, lj.kind, 0.0,
                               None if lj.tag is None else np.asarray(lj.tag)[k]))
    parts = [q for q in parts if len(q)]
    if not parts:
        return None, None
    tag = None if parts[0].tag is None else np.concatenate([q.tag for q in parts])
    lm = Landmarks(np.concatenate([q.xyz for q in parts]), np.concatenate([q.saliency for q in parts]),
                   np.concatenate([q.size for q in parts]), {}, parts[0].kind, 0.0, tag)
    ends = np.cumsum([len(q) for q in parts])
    views = [(int(e - len(q)), int(e)) for q, e in zip(parts, ends)]
    if form == 'lm':
        lm = tilt_lm(lm, R)
    return lm, (views if len(views) > 1 else None)


def cmd_run(a):
    import lc as L
    import map_null as MN
    S = SETS[a.set]
    seq, data = S['seq'], S['data']
    sm = sample()[a.set]
    qs = sm['own'] if a.kind == 'own' else sm['ctl']
    if a.row == 'acc' and a.form == 'scan':
        qs = acc_scan_frames(sm)[0 if a.kind == 'own' else 1]
    qs = qs[a.part::a.nparts]
    out = OUT / 'res' / f'{a.set}_{a.row}_{a.form}_{a.kind}_p{a.part}of{a.nparts}.jsonl'
    if out.exists():
        print(out, 'exists')
        return
    D = dataset(a.set)
    lcm = L.unified(METHOD[a.row], data)
    lcm.load(MN.FIXED_MAPS[(data, S['own'] if a.kind == 'own' else S['ctl'])])
    ex = lcm.m.extract
    accum = None
    if a.row == 'acc':
        allq = [f for f, _ in sm['own'] + sm['ctl']]
        accum = L.Accum(lcm, D, seq, odometry(D, a.set, allq))
    rows = []
    t0 = time.perf_counter()
    for n, (i, phi) in enumerate(qs):
        i = int(i)
        uid = D.uid(seq, i)
        for axis, t in CONFIGS:
            R = rot(axis, t, phi)
            t1 = time.perf_counter()
            if a.row == 'single':
                lm, views = landmarks(ex, D, seq, i, R, a.form), None
            else:
                lm, views = acc_landmarks(accum, ex, D, seq, i, R, a.form)
            if lm is None:
                r = dict(T=None, lm_score=None, lm_pick=None, lm_margin=None, lm_obj=None)
                nlm = 0
            else:
                r = query_with(lcm, lm, uid, views)
                nlm = len(lm)
            T = r.get('T')
            rows.append(dict(set=a.set, row=a.row, form=a.form, kind=a.kind, seq=seq, frame=i, axis=axis, tilt=t,
                             phi=phi, n_lm=nlm, lm_score=r.get('lm_score'), lm_pick=r.get('lm_pick'),
                             lm_margin=r.get('lm_margin'), lm_obj=r.get('lm_obj'),
                             est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                             s_wall=time.perf_counter() - t1))
        if n % 50 == 0:
            print(out.name, n, 'of', len(qs), f'{time.perf_counter() - t0:.0f} s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    tmp.replace(out)
    print(out.name, 'done', len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)


# ---- tables (evaluation: reads the ground truth) ----------------------------------------------------------------------
def load_res():
    import pandas as pd
    rows = []
    for f in sorted((OUT / 'res').glob('*.jsonl')):
        rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows)
    d['s'] = [(-np.inf if not isinstance(sc, list) or p is None or (isinstance(p, float) and np.isnan(p))
               else float(sc[int(p)])) for sc, p in zip(d['lm_score'], d['lm_pick'])]
    d['g'] = pd.to_numeric(d['lm_margin'], errors='coerce').fillna(-np.inf).to_numpy()
    d['est'] = [None if e is None or (isinstance(e, float) and np.isnan(e)) else e for e in d['est']]
    return d


def decide(d):
    """Decision of the methods with the map's stored statistics: three tests (modes f3 / f3_accrw); a map without a
    map-only file of the third test (NCLT control map KITTI 00) is decided by the two tests (modes final /
    final_accrw): F only removes answers, so an answer there is counted as an answer (column two_only)."""
    import pandas as pd
    import map_null as MN
    parts = []
    for (sname, row, kind), g in d.groupby(['set', 'row', 'kind']):
        S = SETS[sname]
        data, key = S['data'], S['own'] if kind == 'own' else S['ctl']
        g = g.reset_index(drop=True).copy()
        g['mkey'] = key
        third = 'f3' if row == 'single' else 'f3_accrw'
        mv = MN.MIN_VIEWS if row == 'single' else MN.MIN_VIEWS_ACC
        MN.set_mode(third)
        if MN.src(data, key) is not None:
            g = MN.decide_rows(g, data, mv, True)
            g['two_only'] = False
        else:
            MN.set_mode('final' if row == 'single' else 'final_accrw')
            g = MN.decide_rows(g, data, mv, False)
            g['O'], g['F'], g['two_only'] = np.nan, np.nan, True
        parts.append(g)
    MN.set_mode('')
    return pd.concat(parts, ignore_index=True)


def label(d):
    from lc_eval import rot_deg
    te, re, re0, lab = [], [], [], []
    P = {s: dataset(s).poses(SETS[s]['seq']) for s in SETS}
    for r in d.itertuples():
        if r.est is None:
            te.append(np.inf), re.append(np.inf), re0.append(np.inf)
        else:
            E = np.asarray(r.est).reshape(4, 4)
            Tg = P[r.set][int(r.frame)]
            Rt = rot(r.axis, r.tilt, r.phi)
            te.append(float(np.linalg.norm(E[:3, 3] - Tg[:3, 3])))
            re.append(rot_deg(E[:3, :3].T @ (Tg[:3, :3] @ Rt.T)))      # truth of the tilted query: T_gt R^T
            re0.append(rot_deg(E[:3, :3].T @ Tg[:3, :3]))               # against the untilted truth
        if not r.acc:
            lab.append('refused')
        elif r.kind == 'ctl':
            lab.append('control')
        elif te[-1] <= 2.0 and re[-1] <= 5.0:
            lab.append('found')
        elif te[-1] <= 15.0:
            lab.append('near')
        else:
            lab.append('wrong')
    d['te'], d['re'], d['re0'], d['lab'] = te, re, re0, lab
    return d


def check(d):
    """0 deg rows against the stored rows of the same queries: pick, count s, lead g, answer pose; S, G against the
    stored development decision (fp_audit dev.pkl); single-scan object count against the audit's (fp_audit/obj)."""
    import pandas as pd
    out = {}
    dev = pd.read_pickle(LB.parents[0] / 'fp_audit' / 'dev.pkl')
    devset = {'nclt': 'dev_nclt', 'mulran': 'dev_mulran_xs'}
    for (sname, row, form, kind), g in d[d['tilt'] == 0].groupby(['set', 'row', 'form', 'kind']):
        st = {int(r['frame']): r for r in stored(sname, row, kind)}
        n, same_pick, ds, dg, dT = 0, 0, 0.0, 0.0, 0.0
        for r in g.itertuples():
            q = st[int(r.frame)]
            n += 1
            same_pick += int(q.get('lm_pick') == (None if r.lm_pick is None or (isinstance(r.lm_pick, float) and np.isnan(r.lm_pick)) else int(r.lm_pick)))
            s0 = -np.inf if not isinstance(q.get('lm_score'), list) else float(q['lm_score'][int(q['lm_pick'])])
            g0 = -np.inf if q.get('lm_margin') is None else float(q['lm_margin'])
            ds = max(ds, 0.0 if s0 == r.s else abs(s0 - r.s))
            dg = max(dg, 0.0 if g0 == r.g else abs(g0 - r.g))
            e0, e1 = q.get('est'), r.est
            if (e0 is None) != (e1 is None):
                dT = np.inf
            elif e0 is not None:
                dT = max(dT, float(np.max(np.abs(np.asarray(e0) - np.asarray(e1)))))
        v = dev[(dev['set'] == devset[sname]) & (dev['row'] == METHOD[row]) & (dev['seq'] == SETS[sname]['seq'])
                & (dev['own'] == (kind == 'own'))].set_index('frame')
        gg = g.set_index('frame')
        com = gg.index.intersection(v.index)
        dS = float(np.nanmax(np.abs(np.where(np.isfinite(v.loc[com, 'S']), v.loc[com, 'S'], 0)
                                    - np.where(np.isfinite(gg.loc[com, 'S']), gg.loc[com, 'S'], 0)))) if len(com) else None
        dG = float(np.nanmax(np.abs(np.where(np.isfinite(v.loc[com, 'G']), v.loc[com, 'G'], 0)
                                    - np.where(np.isfinite(gg.loc[com, 'G']), gg.loc[com, 'G'], 0)))) if len(com) else None
        acc_eq = int((v.loc[com, 'acc'].to_numpy(bool) == (gg.loc[com, 'S'].to_numpy() >= 3) & (gg.loc[com, 'G'].to_numpy() >= 3)
                      & np.isfinite(gg.loc[com, 's'].to_numpy())).sum()) if len(com) else None
        rec = dict(queries=n, same_pick=same_pick, max_ds=ds, max_dg=dg, max_dpose=dT, dev_rows=len(com), max_dS=dS,
                   max_dG=dG, two_test_decision_equal=acc_eq)
        if row == 'single':
            f = LB.parents[0] / 'fp_audit' / 'obj' / f'dev__{SETS[sname]["run"]}__runs__ours_uf__{SETS[sname]["seq"]}_{"own" if kind == "own" else "control"}.npy'
            if f.exists():
                z = np.load(f)
                aud = {int(x[0]): x[6] for x in z}
                o = [(MS_pick(r.lm_obj, r.lm_pick), aud.get(int(r.frame), np.nan)) for r in g.itertuples()]
                o = np.array(o, float)
                ok = np.isfinite(o).all(1)
                rec['obj_compared'] = int(ok.sum())
                rec['max_dobj'] = float(np.max(np.abs(o[ok, 0] - o[ok, 1]))) if ok.any() else None
        out[f'{sname}/{row}/{form}/{kind}'] = rec
    return out


def MS_pick(v, p):
    from ellipse_recog.core.map_statistics import pick_value
    return pick_value(v, p)


def cmd_table(a):
    import pandas as pd
    d = label(decide(load_res()))
    d.to_pickle(OUT / 'rows.pkl')
    res = dict(check=check(d), tables={})
    for (sname, row, form), g in d.groupby(['set', 'row', 'form']):
        tab = []
        for (axis, t), h in g.groupby(['axis', 'tilt'], sort=False):
            o, c = h[h['kind'] == 'own'], h[h['kind'] == 'ctl']
            fo = o[o['lab'] == 'found']
            tab.append(dict(axis=axis, tilt=t, own=len(o), found=int((o['lab'] == 'found').sum()),
                            near=int((o['lab'] == 'near').sum()), wrong=int((o['lab'] == 'wrong').sum()),
                            refused=int((o['lab'] == 'refused').sum()), controls=len(c),
                            control_answers=int((c['lab'] == 'control').sum()),
                            control_two_only=bool(c['two_only'].any()) if len(c) else None,
                            median_lm=float(o['n_lm'].median()),
                            median_S_found=float(fo['S'].median()) if len(fo) else None,
                            median_G_found=float(fo['G'].median()) if len(fo) else None,
                            found_re0_median=float(fo['re0'].median()) if len(fo) else None,
                            found_re_median=float(fo['re'].median()) if len(fo) else None,
                            wall_ms_median=1e3 * float(h['s_wall'].median())))
        tab.sort(key=lambda x: (AXES.index(x['axis']) if x['axis'] in AXES else -1, x['tilt']))
        res['tables'][f'{sname}/{row}/{form}'] = tab
        print(f'== {sname} {row} {form}')
        print(pd.DataFrame(tab).to_string(index=False), flush=True)
    res['half'] = half_tilt(res['tables'])
    res['natural_tilt'] = natural_tilt()
    print(json.dumps(res['natural_tilt'], indent=1))
    print(json.dumps(res['check'], indent=1, default=float))
    print(json.dumps(res['half'], indent=1, default=float))
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    figure(res['tables'])


def natural_tilt():
    """Tilt the untilted queries already have: angle between the z axis of the query frame (truth pose) and the
    world z axis, over the sampled own queries; and the same for the map keyframes is 0 by construction (map
    landmarks are stored in the world frame)."""
    out = {}
    for sname, sm in sample().items():
        P = dataset(sname).poses(SETS[sname]['seq'])
        z = np.array([P[int(f)][:3, 2] for f, _ in sm['own']])
        a = np.degrees(np.arccos(np.clip(z[:, 2], -1, 1)))
        out[sname] = dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()))
    return out


def half_tilt(tables):
    """Tilt at which the found answers fall to half of the 0 deg row (linear between the measured tilts)."""
    out = {}
    for k, tab in tables.items():
        f0 = next(x['found'] for x in tab if x['tilt'] == 0)
        for axis in AXES:
            pts = [(0.0, f0)] + [(x['tilt'], x['found']) for x in tab if x['axis'] == axis]
            if len(pts) < 2:
                continue
            h = None
            for (t1, y1), (t2, y2) in zip(pts, pts[1:]):
                if y1 >= f0 / 2 > y2:
                    h = t1 + (y1 - f0 / 2) / (y1 - y2) * (t2 - t1)
                    break
            out[f'{k}/{axis}'] = h if h is not None else f'> {pts[-1][0]}'
    return out


def figure(tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    names = {'nclt': 'NCLT 2012-05-26', 'mulran': 'MulRan Riverside03'}
    for sname, col in (('nclt', 'C0'), ('mulran', 'C1')):
        for form, ls in (('scan', '-'), ('lm', '--')):
            tab = tables.get(f'{sname}/single/{form}')
            if not tab:
                continue
            f0 = next(x for x in tab if x['tilt'] == 0)
            pts = [(0.0, f0['found'] / f0['own'])] + [(x['tilt'], x['found'] / x['own']) for x in tab if x['axis'] == 'rand']
            ax.plot(*zip(*pts), ls, color=col, marker='o', ms=3,
                    label=f'{names[sname]}, {"scan" if form == "scan" else "landmarks"} tilted')
    ax.set_xlabel('tilt of the query (deg), random horizontal axis')
    ax.set_ylabel('found share of the own queries')
    ax.set_title('Single scan: found answers against tilt')
    ax.set_ylim(bottom=0)
    ax.legend()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(FIG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sample', 'cache', 'run', 'table'])
    ap.add_argument('--set', default='nclt', choices=list(SETS))
    ap.add_argument('--row', default='single', choices=['single', 'acc'])
    ap.add_argument('--form', default='lm', choices=['scan', 'lm'])
    ap.add_argument('--kind', default='own', choices=['own', 'ctl'])
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    a = ap.parse_args()
    {'sample': cmd_sample, 'cache': cmd_cache, 'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
