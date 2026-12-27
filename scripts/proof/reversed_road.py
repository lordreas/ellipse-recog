"""Reversed-road answers (docs/proof/reversed_road.md; branch exp/reversed-road, experiment only).

Development data only: MulRan Riverside03 against Riverside01 (control: against DCC01) and NCLT 2012-05-26 against
2012-01-15 (control: against KITTI 00), the sample of the tilt test (docs/proof/tilt_test.md section 3) and the
perturbed runs of the sensitivity test (docs/proof/sensitivity.md) and of the tilt test.

The query runs unchanged (same engine, map, statistics); a hook around ``OursGpu._decide_lm`` keeps the top-5
candidates and computes the statistics of the candidate tests at query time (no ground truth is read there):

  twin      the best count check excess s among "turned twins" of the pick: poses turned by 180 deg about the
            vertical and shifted along the pick's heading by d in [-D, D] (the family that holds the true pose when
            the pick is the reversed road), each refined locally (small grid of lateral shift and heading).
  hyp_twin  the same from the engine's own 50 hypotheses: the best s of a hypothesis whose heading differs from the
            pick by 180 +- 20 deg and whose position lies within 6 m of the pick's heading line.
  spread    the support of the pick: query landmarks with an assigned map landmark within the count radius; the
            share of them ahead of the query origin (x > 0 in the query frame), and their extent along x.

  reversed_road.py probe --set S [--var V --val X] [--tilt AXIS:DEG] [--frames ...] [--kind own|ctl] --tag T
  reversed_road.py views --set S [--kind own|ctl] [--var V --val X] --tag T   map-only step with the hook
  reversed_road.py table                                                      (evaluation; reads the truth)

Outputs under /media/leonard/T9/ellipse-recog/reversed_road/.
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

MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
for p in ('lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'paper_tables', 'fp_audit', 'proof'):
    sys.path.insert(0, str(MAIN / 'scripts' / p))
OUT = Path('/media/leonard/T9/ellipse-recog/reversed_road')
EMPTY = np.zeros((0, 3), np.float32)
TWIN_DYAW, TWIN_LAT, OTHER = 20.0, 6.0, 5.0     # turned twin: heading 180 +- 20 deg, within 6 m of the line, > 5 m
TWIN_D = np.arange(-80.0, 80.01, 1.0)           # shifts along the pick heading (m)
GRID_LAT = np.arange(-1.5, 1.51, 0.5)           # lateral shifts of the local refinement (m)
GRID_YAW = np.radians(np.arange(-4.0, 4.01, 2.0))   # heading changes of the local refinement (rad)


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Hook:
    """Wraps m._decide_lm; keeps the last query's candidates and the candidate-test statistics."""

    def __init__(self, m, twin=True):
        self.m, self.orig, self.cap, self.twin = m, m._decide_lm, None, twin
        m._decide_lm = self

    def counts(self, P, x, qt):
        LR = self._LR
        o = self.m.lmrule
        c = self.m.lmgrid.assign(LR.poses(P[:, :, :3], P[:, :, 3], True), x, qt, two_d=False,
                                 count_radius=o['radius'])
        cc = np.asarray(c['c3'], float).reshape(len(P), -1)
        co = np.asarray(c['c3_obj'], float).reshape(len(P), -1)
        return cc[:, 0] - cc[:, 1:].mean(1), co[:, 0] - co[:, 1:].mean(1), cc[:, 0]

    def __call__(self, res, x, lm):
        from ellipse_recog.core import lmrules as LR
        self._LR = LR
        t0 = time.perf_counter()
        out = self.orig(res, x, lm)
        t_rule = time.perf_counter() - t0
        best, M, det = out
        o = self.m.lmrule
        order = np.asarray(det['lm_order'])
        qt = np.zeros(len(x), np.int32) if getattr(lm, 'tag', None) is None else np.asarray(lm.tag, np.int32)
        pick = int(det['pick'])
        R, t = res['R'][order], res['t'][order]
        Rp, tp = R[pick], t[pick]
        cap = dict(order=order.tolist(), R=R.tolist(), t=t.tolist(), count=res['count'][order].tolist(),
                   votes=np.asarray(res['votes'])[order].tolist(), score=list(det['score']), pick=pick,
                   margin=float(M), obj=list(det.get('obj', [])), t_rule=t_rule,
                   all_t=np.asarray(res['t']).tolist(), all_yaw=[yaw_of(r) for r in res['R']],
                   all_count=np.asarray(res['count']).tolist())
        # counts of the candidates at their pose and the 8 moved copies (as the rule)
        P = np.concatenate([R, t[:, :, None]], axis=2)
        c = self.m.lmgrid.assign(LR.poses(R, t, True), x, qt, two_d=False, count_radius=o['radius'])
        cap['c3'] = np.asarray(c['c3']).reshape(len(R), -1).tolist()
        cap['c3_obj'] = np.asarray(c['c3_obj']).reshape(len(R), -1).tolist()
        # support of the pick: per query landmark offset at the pick pose
        d = self.m.lmgrid.assign(P[pick:pick + 1], x, qt, two_d=False)
        a3 = np.asarray(d['d3'][0])
        sup = a3 <= o['radius']
        xs = np.asarray(x)[sup]
        cap['sup_n'] = int(sup.sum())
        cap['sup_ahead'] = float(np.mean(xs[:, 0] > 0)) if len(xs) else np.nan
        cap['sup_left'] = float(np.mean(xs[:, 1] > 0)) if len(xs) else np.nan
        cap['sup_x'] = [float(np.percentile(xs[:, 0], q)) for q in (5, 50, 95)] if len(xs) else None
        cap['sup_y'] = [float(np.percentile(xs[:, 1], q)) for q in (5, 50, 95)] if len(xs) else None
        cap['sup_r'] = float(np.median(np.hypot(xs[:, 0], xs[:, 1]))) if len(xs) else np.nan
        # hypothesis twin: among the 50 hypotheses (twin_index: 180 +- 20 deg, within 6 m of the heading line, > 5 m)
        hy = np.array([yaw_of(r) for r in res['R']])
        yp = yaw_of(Rp)
        h = np.array([np.cos(yp), np.sin(yp)])
        T50 = np.asarray(res['t'])
        dt = T50[:, :2] - tp[:2]
        along = dt @ h
        lat = dt @ np.array([-h[1], h[0]])
        tw = twin_index(T50, hy, int(order[pick]), np.ones(len(hy), bool))
        cap['hyp_twin_idx'] = np.nonzero(tw)[0].tolist()
        if tw.any():
            t2 = time.perf_counter()
            Pt = np.concatenate([res['R'][tw], T50[tw][:, :, None]], axis=2)
            s_t, o_t, _ = self.counts(Pt, x, qt)
            k = int(np.argmax(s_t))
            cap['hyp_twin'] = dict(s=float(s_t[k]), obj=float(o_t[k]), along=float(along[tw][k]),
                                   lat=float(lat[tw][k]), idx=int(np.nonzero(tw)[0][k]), n=int(tw.sum()),
                                   in5=bool(np.isin(np.nonzero(tw)[0][k], order)),
                                   s5=float(max([s_t[i] for i, j in enumerate(np.nonzero(tw)[0]) if j in order],
                                                default=-np.inf)))
            cap['t_hyp_twin'] = time.perf_counter() - t2
        else:
            cap['hyp_twin'] = None
            cap['t_hyp_twin'] = 0.0
        # turned twin family: turn by 180 deg, shift d along the heading, local refinement
        if self.twin:
            t1 = time.perf_counter()
            Rt = rz(np.pi) @ Rp
            Ps, meta = [], []
            nrm = np.array([-h[1], h[0]])
            for dd in TWIN_D:
                for la in GRID_LAT:
                    for dy in GRID_YAW:
                        Ps.append(np.c_[rz(dy) @ Rt, tp + np.r_[dd * h + la * nrm, 0.0]])
                        meta.append((dd, la, dy))
            Ps = np.stack(Ps)
            # raw counts first (one pose each), then the excess of the best per d
            cr = np.asarray(self.m.lmgrid.assign(Ps, x, qt, two_d=False, count_radius=o['radius'])['c3'], float)
            meta = np.array(meta)
            nd = len(TWIN_D)
            cr = cr.reshape(nd, -1)
            kbest = cr.argmax(1)
            Pb = Ps.reshape(nd, -1, 3, 4)[np.arange(nd), kbest]
            s_b, o_b, c_b = self.counts(Pb, x, qt)
            k = int(np.argmax(s_b))
            mb = meta.reshape(nd, -1, 3)[k, kbest[k]]
            # the same scan without the turn (shift along the heading only): the "shifted twin" (along-road ambiguity)
            Ps2 = []
            for dd in TWIN_D:
                for la in GRID_LAT:
                    for dy in GRID_YAW:
                        Ps2.append(np.c_[rz(dy) @ Rp, tp + np.r_[dd * h + la * nrm, 0.0]])
            Ps2 = np.stack(Ps2)
            cr2 = np.asarray(self.m.lmgrid.assign(Ps2, x, qt, two_d=False, count_radius=o['radius'])['c3'],
                             float).reshape(nd, -1)
            far = np.abs(TWIN_D) > o['other_m']
            kb2 = cr2.argmax(1)
            Pb2 = Ps2.reshape(nd, -1, 3, 4)[np.arange(nd), kb2][far]
            s_b2, o_b2, _ = self.counts(Pb2, x, qt)
            k2 = int(np.argmax(s_b2))
            cap['twin'] = dict(s=float(s_b[k]), obj=float(o_b[k]), c=float(c_b[k]), d=float(mb[0]), lat=float(mb[1]),
                               dyaw=float(np.degrees(mb[2])), s_d=s_b.tolist())
            cap['shift'] = dict(s=float(s_b2[k2]), obj=float(o_b2[k2]), d=float(TWIN_D[far][k2]), s_d=s_b2.tolist())
            cap['t_twin'] = time.perf_counter() - t1
        self.cap = cap
        return out


def method(sname, var, val):
    import sensitivity as SE
    SE.set_constants(var, val)
    return SE.method(sname, var, val)


def load(sname, kind, var='default', val='default', twin=True):
    import sensitivity as SE
    lcm = method(sname, var, val)
    lcm.load(SE.mirror_wd(sname, kind))
    return lcm, Hook(lcm.m, twin)


def cmd_probe(a):
    import tilt_test as TT
    import lc as L
    var, val = a.var, a.val
    if var != 'default':
        import sensitivity as SE
        val = SE.parse_val(var, val)
    sm = TT.sample()[a.set]
    seq = TT.SETS[a.set]['seq']
    D = TT.dataset(a.set)
    qs = sm['own'] if a.kind == 'own' else sm['ctl']
    if a.frames:
        want = set(int(f) for f in a.frames.split(','))
        qs = [q for q in qs if int(q[0]) in want] + [[f, 0.0] for f in want - {int(q[0]) for q in qs}]
    axis, deg = (a.tilt.split(':') + ['0'])[:2] if a.tilt else ('none', '0')
    deg = float(deg)
    lcm, hook = load(a.set, a.kind, var, val, twin=a.grid)
    ex = lcm.m.extract
    out = OUT / 'probe' / a.tag / f'{a.set}_{a.kind}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.perf_counter()
    for i, phi in qs:
        i = int(i)
        uid = D.uid(seq, i)
        lm = ex(L._frame(uid, EMPTY if ex.path(uid).exists() else D.scan(seq, i)))
        Rt = TT.rot(axis, deg, float(phi))
        lm = TT.tilt_lm(lm, Rt) if a.form == 'lm' else TT.landmarks(ex, D, seq, i, Rt, 'scan')
        hook.cap = None
        t1 = time.perf_counter()
        r = TT.query_with(lcm, lm, uid)
        T = r.get('T')
        rows.append(dict(set=a.set, kind=a.kind, frame=i, n_lm=len(lm), lm_score=r.get('lm_score'),
                         lm_pick=r.get('lm_pick'), lm_margin=r.get('lm_margin'), lm_obj=r.get('lm_obj'),
                         est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                         tilt=[axis, deg, float(phi)], s_wall=time.perf_counter() - t1, cap=hook.cap))
    out.write_text(''.join(json.dumps(r, default=float) + '\n' for r in rows))
    print(out, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_views(a):
    """Map-only step (single-scan views, as map_null.run_views) with the hook: per view the 50 hypotheses (s of all
    50, position, heading) and the turned-twin facts of its pick. No ground truth."""
    import place_bg as PB
    import sensitivity as SE
    from ellipse_recog.landmarks.base import Landmarks
    var, val = a.var, (a.val if a.var == 'default' else SE.parse_val(a.var, a.val))
    if a.wd:
        import lc as L
        wd = Path(a.wd)
        lcm = L.unified('ours_uf', 'kitti')
        lcm.load(wd)
        hook = Hook(lcm.m, False)
        name = wd.parent.name
    else:
        lcm, hook = load(a.set, a.kind, var, val, twin=False)
        wd = SE.mirror_wd(a.set, a.kind)
        name = f'{a.set}_{a.kind}'
    m = lcm.m
    m.lmrule['top'] = 50
    z, V = PB.views(wd)
    out = OUT / 'views' / a.tag / f'{name}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(view=[], pos=[], yaw0=[], score=[], t=[], yaw=[], obj=[], pick=[], twin_s=[], twin_along=[])
    t0 = time.perf_counter()
    for j in range(len(V)):
        idx, T = V[j]
        if len(idx) < 10:
            continue
        x = (z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]
        tg = z['tag'][idx].astype(np.int8) if 'tag' in z.files else None
        lm = Landmarks(x.astype(np.float32), z['saliency'][idx].astype(np.float32), z['size'][idx].astype(np.float32),
                       {}, 'objects_topview', 0.0, tg)
        m._frame_uid = f'rr_{a.tag}_{wd.parent.name}_{j}'
        hook.cap = None
        d = m._localize_vote(x, lm, {}).debug
        c = hook.cap
        if c is None or 'lm_score' not in d:
            continue
        k = len(c['score'])
        pad = lambda v, f=np.nan: np.r_[np.asarray(v, float), np.full(50 - len(v), f)]   # noqa: E731
        rec['view'].append(j), rec['pos'].append(T[:3, 3].copy()), rec['yaw0'].append(yaw_of(T[:3, :3]))
        rec['score'].append(pad(c['score'])), rec['obj'].append(pad(c['obj']))
        tt = np.full((50, 3), np.nan)
        tt[:k] = np.asarray(c['t'])
        rec['t'].append(tt)
        rec['yaw'].append(pad([yaw_of(np.asarray(r)) for r in c['R']]))
        rec['pick'].append(c['pick'])
        ht = c['hyp_twin']
        rec['twin_s'].append(np.nan if ht is None else ht['s'])
        rec['twin_along'].append(np.nan if ht is None else ht['along'])
    np.savez(out, **{k: np.asarray(v) for k, v in rec.items()}, kf=np.asarray(z['keyframes'])[:, :3, 3])
    print(out, len(rec['view']), f'{time.perf_counter() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['probe', 'views', 'table'])
    ap.add_argument('--set', default='mulran', choices=['nclt', 'mulran'])
    ap.add_argument('--kind', default='own', choices=['own', 'ctl'])
    ap.add_argument('--var', default='default')
    ap.add_argument('--val', default='default')
    ap.add_argument('--tilt', default='')
    ap.add_argument('--form', default='lm', choices=['lm', 'scan'])
    ap.add_argument('--frames', default='')
    ap.add_argument('--no-twin', action='store_true')    # kept for old commands; the grid is off by default
    ap.add_argument('--grid', action='store_true')       # the turned-twin family grid (slow)
    ap.add_argument('--wd', default='')                  # views: another map folder (Road Trip; row ours_uf_car)
    ap.add_argument('--tag', default='test')
    a = ap.parse_args()
    {'probe': cmd_probe, 'views': cmd_views, 'table': cmd_table}[a.cmd](a)



# ---- evaluation (reads the ground truth; never called by the query) -------------------------------------------------
_P, _KF, _ST = {}, {}, {}


def truth(sname):
    import tilt_test as TT
    if sname not in _P:
        _P[sname] = TT.dataset(sname).poses(TT.SETS[sname]['seq'])
    return _P[sname]


def map_kf(sname, kind):
    import place_bg as PB
    import sensitivity as SE
    if (sname, kind) not in _KF:
        z, _ = PB.views(SE.mirror_wd(sname, kind))
        _KF[(sname, kind)] = np.asarray(z['keyframes'])
    return _KF[(sname, kind)]


def stats(sname, kind, var='default', val='default', views=None):
    """Map statistics (tails of b, l, o) of the map views: the sensitivity test's views of this variant."""
    import sensitivity as SE
    key = (sname, kind, var, str(val), views)
    if key not in _ST:
        side = 'default' if var == 'default' else SE.VARIANTS[var][3]
        kw = {}
        if views is None:
            vv = (var, val) if side in ('default', 'query', 'map') else ('default', 'default')
            f = SE.vdir('views', *vv) / f'{sname}_{kind}.npz'
        else:
            f = Path(views)
        if side in ('decision', 'stats'):          # as sensitivity.cell
            kw = {'views.top': dict(top=int(val)), 'views.other': dict(other=float(val)),
                  'stats.drop': dict(drop=float(val)), 'stats.q': dict(q=float(val))}[SE.VARIANTS[var][0]]
        st = SE.statistics(np.load(f), **kw)
        # the twin tail: the turned twin of each view's own place (this experiment's views of the same variant)
        tv = 'default' if side in ('default', 'decision', 'stats') else f'{var}_{val}'
        tf = OUT / 'views' / tv / f'{sname}_{kind}.npz'
        st['tw'] = twin_tail(np.load(tf)) if tf.exists() else None
        st['tw5'] = twin_tail(np.load(tf), 5) if tf.exists() else None
        _ST[key] = st
    return _ST[key]


def twin_tail(z, first=None):
    """Tail model (map_statistics.tail_model) of the excess s of the turned twin of each view's own place (pick within
    2 m of the view); a view without a twin hypothesis counts 0 (no twin support). first=5: only twins among the
    first 5 hypotheses (decision order) of the view."""
    import ellipse_recog.core.map_statistics as MS
    pk = z['pick']
    t = z['t'][np.arange(len(pk)), pk]
    own = np.hypot(t[:, 0] - z['pos'][:, 0], t[:, 1] - z['pos'][:, 1]) <= 2.0
    if first is None:
        tw = np.where(np.isfinite(z['twin_s']), z['twin_s'], 0.0)[own]
    else:
        tw = []
        for k in np.flatnonzero(own):
            sc, tt, yy = z['score'][k], z['t'][k], z['yaw'][k]
            ok = np.isfinite(sc) & np.isfinite(yy)
            ok[first:] = False
            w = twin_index(tt, yy, int(pk[k]), ok)
            tw.append(float(sc[w].max()) if w.any() else 0.0)
        tw = np.asarray(tw)
    return MS.tail_model(tw)


def load_probe(tag, sname, kind):
    f = OUT / 'probe' / tag / f'{sname}_{kind}.jsonl'
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def evaluate(tag, sname, kind, var='default', val='default'):
    """One record per query: decision of the final design, label, direction, pick against truth, candidate facts."""
    import pandas as pd
    import sensitivity as SE
    import ellipse_recog.core.map_statistics as MS
    from lc_eval import rot_deg
    rows = load_probe(tag, sname, kind)
    st = stats(sname, kind, var, val)
    d = SE.decide(rows, st)
    P = truth(sname)
    kf = map_kf(sname, 'own')
    kyaw = np.arctan2(kf[:, 1, 0], kf[:, 0, 0])
    recs = []
    for k, r in enumerate(rows):
        c = r['cap']
        rec = dict(frame=r['frame'], n_lm=r['n_lm'], s=d['s'][k], g=d['g'][k], S=d['S'][k], G=d['G'][k],
                   F=d['F'][k], acc=bool(d['acc'][k]), acc2=bool(d['acc2'][k]), s_wall=r['s_wall'])
        if c is not None:
            rec.update(t_rule=c['t_rule'], sup_n=c['sup_n'], sup_ahead=c['sup_ahead'], sup_left=c['sup_left'],
                       hyp_twin_s=np.nan if c['hyp_twin'] is None else c['hyp_twin']['s'],
                       hyp_twin_s5=np.nan if c['hyp_twin'] is None else c['hyp_twin'].get('s5', np.nan),
                       hyp_twin_along=np.nan if c['hyp_twin'] is None else c['hyp_twin']['along'],
                       t_hyp_twin=c.get('t_hyp_twin', np.nan))
            if 'twin' in c:
                rec.update(twin_s=c['twin']['s'], twin_d=c['twin']['d'], shift_s=c['shift']['s'],
                           t_twin=c['t_twin'])
        if kind == 'own':
            T = P[int(r['frame'])]
            yt = yaw_of(T[:3, :3])
            j = int(np.argmin(np.hypot(kf[:, 0, 3] - T[0, 3], kf[:, 1, 3] - T[1, 3])))
            rec['d_kf'] = float(np.hypot(kf[j, 0, 3] - T[0, 3], kf[j, 1, 3] - T[1, 3]))
            rec['dir'] = 'same' if abs((kyaw[j] - yt + np.pi) % (2 * np.pi) - np.pi) < np.pi / 2 else 'opposite'
            if c is not None:
                pk = c['pick']
                tp = np.array(c['t'][pk])
                dyaw = np.degrees(abs((yaw_of(np.array(c['R'][pk])) - yt + np.pi) % (2 * np.pi) - np.pi))
                rec.update(pick_dist=float(np.linalg.norm(tp[:2] - T[:2, 3])), pick_dyaw=dyaw)
                # the true candidate among the 5 (within 2 m, 5 deg) and its s
                tr = [i for i in range(len(c['t'])) if np.linalg.norm(np.array(c['t'][i])[:2] - T[:2, 3]) <= 2.0
                      and np.degrees(abs((yaw_of(np.array(c['R'][i])) - yt + np.pi) % (2 * np.pi) - np.pi)) <= 5]
                rec['true_s'] = max((c['score'][i] for i in tr), default=np.nan)
            if r['est'] is None:
                rec['ans'] = 'none'
            else:
                E = np.asarray(r['est']).reshape(4, 4)
                te = float(np.linalg.norm(E[:3, 3] - T[:3, 3]))
                re = rot_deg(E[:3, :3].T @ T[:3, :3])
                rec['ans'] = 'found' if te <= 2.0 and re <= 5.0 else ('near' if te <= 15.0 else 'wrong')
        else:
            rec['ans'] = 'control' if r['est'] is not None else 'none'
        rec['label'] = rec['ans'] if rec['acc'] else 'refused'
        recs.append(rec)
    df = pd.DataFrame(recs)
    return add_tests(df, st)


LEVELS_A = (1.0, 2.0, 3.0)


def add_tests(df, st):
    """Candidate tests on top of the final design (column acc): refuse an answer when
    A<L>:  the best turned twin among the 50 hypotheses has S_twin = -log10 P_b(s_twin) >= L (the map's count tail);
    A5<L>: the same with the twins among the first 5 candidates only (no extra count check);
    B:     the twin's -log10 P_tw(s_twin) >= 3, P_tw the tail of the own-place twins of the map's views."""
    import ellipse_recog.core.map_statistics as MS
    tw = df['hyp_twin_s'].to_numpy(float) if 'hyp_twin_s' in df else np.full(len(df), np.nan)
    tw5 = df['hyp_twin_s5'].to_numpy(float) if 'hyp_twin_s5' in df else np.full(len(df), np.nan)
    f = lambda x, t: -np.log10(MS.tail_p(np.where(np.isfinite(x), x, -1e9), t))   # noqa: E731
    df['S_twin'] = f(tw, st['tb'])
    df['S_twin5'] = f(tw5, st['tb'])
    for L in LEVELS_A:
        df[f'acc_A{L:g}'] = df['acc'] & ~(df['S_twin'] >= L)
        df[f'acc_A5_{L:g}'] = df['acc'] & ~(df['S_twin5'] >= L)
    if st.get('tw') is not None:
        df['B_twin'] = f(tw, st['tw'])
        df['acc_B'] = df['acc'] & ~(df['B_twin'] >= -np.log10(MS.EPS))
        df['B_twin5'] = f(tw5, st['tw5'])
        df['acc_B5'] = df['acc'] & ~(df['B_twin5'] >= -np.log10(MS.EPS))
    return df


# ---- Road Trip city route: the stored 50-hypothesis rows of the hard test (docs/proof/hard_city_route.md) -----------
def twin_index(t, yaw, j, valid):
    """Turned twins of hypothesis j: heading 180 +- TWIN_DYAW deg from j, within TWIN_LAT m of j's heading line,
    more than OTHER m from j; only hypotheses with ``valid``."""
    h = np.array([np.cos(yaw[j]), np.sin(yaw[j])])
    dt = t[:, :2] - t[j, :2]
    lat = np.abs(dt @ np.array([-h[1], h[0]]))
    dy = np.degrees(np.abs((yaw - yaw[j] + np.pi) % (2 * np.pi) - np.pi))
    return valid & (np.abs(dy - 180.0) <= TWIN_DYAW) & (lat <= TWIN_LAT) & (np.hypot(*dt.T) > OTHER)


def rt_city(mode):
    """Deployed (nothing dropped) and hard (30 m hole) decisions of every stored city-route row with the twin facts."""
    import pandas as pd
    import hard_city as HC
    from ellipse_recog.core import map_statistics as MS
    from lc_eval import rot_deg
    if mode == 'single':
        import tail_proof as TP
        vb, vl = TP.views('rt_final_20', 'boreas', 'rt_glen_map')
        tb, tl = TP.tail(vb), TP.tail(vl)
        z = dict(np.load(MAIN / 'data' / 'work' / 'demos' / 'fp_audit' / 'obj' / 'rt_glen_map_views.npz'))
        v = MS.view_statistics(dict(z, obj=z['split'][..., 1]))
        to = MS.tail_model(v['obj'][np.isfinite(v['best'])])
        Sf = lambda x: -np.log10(TP.tp(np.atleast_1d(np.asarray(x, float)), tb))   # noqa: E731
        Gf = lambda x: -np.log10(TP.tp(np.atleast_1d(np.asarray(x, float)), tl))   # noqa: E731
    else:
        st = HC.night_tails()
        tb, tl, to = st['tb'], st['tl'], st['to']
        Sf = lambda x: -np.log10(MS.tail_p(np.atleast_1d(np.asarray(x, float)), tb))   # noqa: E731
        Gf = lambda x: -np.log10(MS.tail_p(np.atleast_1d(np.asarray(x, float)), tl))   # noqa: E731
    tvf = OUT / 'views' / 'default' / 'rt_glen_map.npz'
    ttw = twin_tail(np.load(tvf)) if (mode == 'single' and tvf.exists()) else None
    recs = []
    for r in HC.load(mode, full=True):
        if r.get('h') is None:
            continue
        h = r['h']
        T = np.asarray(r['T']).reshape(4, 4)
        pos = T[:3, 3]
        sc = np.asarray(h['score'], float)
        t = np.asarray(h['t'], float).reshape(-1, 3)
        yaw = np.asarray(h['yaw'], float)
        ob = np.asarray(h['obj'], float) if h.get('obj') is not None else np.full(len(sc), np.nan)
        yt = yaw_of(T[:3, :3])
        for cons, drop in (('deployed', -1.0), ('hard', HC.DROP)):
            b, l, pk = HC.rule(h, pos, drop=drop)
            if pk < 0:
                continue
            S, G = float(Sf(b)[0]), float(Gf(l)[0])
            O = float(-np.log10(MS.tail_p(np.array([ob[pk] if np.isfinite(ob[pk]) else -np.inf]), to)[0]))
            F = float(MS.fisher(S, O))
            keep = np.isfinite(sc) & (np.hypot(t[:, 0] - pos[0], t[:, 1] - pos[1]) > drop)
            tw = twin_index(t, yaw, pk, keep)
            s_w = float(sc[tw].max()) if tw.any() else -np.inf
            # the same restricted to the first 5 kept hypotheses (no extra count check needed)
            first5 = np.zeros(len(sc), bool)
            first5[np.flatnonzero(keep)[:HC.TOP]] = True
            s_w5 = float(sc[tw & first5].max()) if (tw & first5).any() else -np.inf
            te = float(np.hypot(t[pk, 0] - pos[0], t[pk, 1] - pos[1]))
            dy = float(np.degrees(abs((yaw[pk] - yt + np.pi) % (2 * np.pi) - np.pi)))
            two = S >= 3 - 1e-12 and G >= 3 - 1e-12
            recs.append(dict(mode=mode, cons=cons, seq=r['seq'], frame=r['frame'], uid=r['uid'],
                             direction=r['direction'], s=b, g=l, S=S, G=G, O=O, F=F, two=two,
                             three=bool(two and F >= MS.LEVEL_F - 1e-12), te=te, dyaw=dy, s_twin=s_w,
                             S_twin=float(Sf(s_w)[0]) if np.isfinite(s_w) else 0.0,
                             S_twin5=float(Sf(s_w5)[0]) if np.isfinite(s_w5) else 0.0,
                             B_twin=(float(-np.log10(MS.tail_p(np.array([s_w]), ttw)[0])) if np.isfinite(s_w)
                                     else 0.0) if ttw is not None else np.nan,
                             u_b=float(tb['u'])))
    d = pd.DataFrame(recs)
    # label (2 m / 5 deg of the truth; the answer heading against the truth heading is dyaw)
    d['label'] = np.where(~d['three'], 'refused', np.where((d.te <= 2) & (d.dyaw <= 5), 'found',
                                                           np.where(d.te <= 15, 'near', 'wrong')))
    return d


# ---- table (evaluation) ---------------------------------------------------------------------------------------------
TESTS = ['acc'] + [f'acc_A{L:g}' for L in LEVELS_A] + [f'acc_A5_{L:g}' for L in LEVELS_A] + ['acc_B', 'acc_B5']
TILTS = ['lm_roll_2', 'lm_roll_3', 'lm_roll_10', 'lm_pitch_5', 'lm_pitch_7.5', 'lm_pitch_10', 'lm_rand_5', 'lm_rand_10',
         'scan_rand_2', 'scan_pitch_3', 'scan_rand_5']
QCELLS = ['vote_cell_6.0', 'vote_angle_deg_7.5', 'fit_radius_0.25', 'regroup_2.25', 'regroup_3.0', 'count_radius_0.4',
          'lm_radius_0.225', 'query_cap_512', 'query_cap_1536', 'query_cap_2048', 'cell_cap_128', 'perturb_shift_3.0']


def cells():
    """(name, probe tag, sensitivity variant, value, sets) of every measured cell."""
    out = [('default', 'default', 'default', 'default', ('mulran', 'nclt'))]
    out += [(f'tilt {t}', f'tilt_{t}', 'default', 'default', ('mulran',)) for t in TILTS]
    out += [(f'other_m {v}', f'other_m_{v}', 'other_m', float(v), ('mulran',)) for v in ('2.5', '3.75')]
    out += [(f'exclusion {v}', 'default', 'exclusion', float(v), ('mulran',)) for v in ('45.0', '60.0')]
    for c in QCELLS:
        var, val = c.rsplit('_', 1)
        out.append((c.replace('_' + val, ' ' + val), c, var, val, ('mulran',)))
    return out


def summarise(own, ctl, test):
    lab = np.where(own[test], own['ans'], 'refused')
    labc = np.where(ctl[test], ctl['ans'], 'refused')
    return dict(found=int((lab == 'found').sum()), near=int((lab == 'near').sum()), wrong=int((lab == 'wrong').sum()),
                control=int((labc == 'control').sum()),
                wrong_frames=sorted(int(f) for f in own['frame'][lab == 'wrong']))


def cmd_table(a):
    import sensitivity as SE
    res = []
    for name, tag, var, val, sets in cells():
        for sname in sets:
            if not (OUT / 'probe' / tag / f'{sname}_own.jsonl').exists() or \
                    not (OUT / 'probe' / tag / f'{sname}_ctl.jsonl').exists():
                print('missing', name, sname)
                continue
            v = val if var == 'default' else SE.parse_val(var, str(val))
            own, ctl = evaluate(tag, sname, 'own', var, v), evaluate(tag, sname, 'ctl', var, v)
            rec = dict(cell=name, set=sname, n_own=len(own), n_ctl=len(ctl),
                       rule_ms=1e3 * float(np.median(own['t_rule'])),
                       twin_ms=1e3 * float(np.median(own['t_hyp_twin'])),
                       twin_ms_p95=1e3 * float(np.percentile(own['t_hyp_twin'], 95)))
            for t in TESTS:
                if t in own and t in ctl:
                    rec[t] = summarise(own, ctl, t)
            w = own[own['label'] == 'wrong']
            rec['wrong_detail'] = w[['frame', 'S', 'G', 'F', 's', 'hyp_twin_s', 'S_twin', 'S_twin5']
                                    + (['B_twin'] if 'B_twin' in w else []) + ['pick_dist', 'pick_dyaw',
                                                                               'sup_ahead']].to_dict('records')
            res.append(rec)
            print(name, sname, {t: (rec[t]['found'], rec[t]['wrong'], rec[t]['control']) for t in TESTS if t in rec},
                  flush=True)
    (OUT / 'table.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
