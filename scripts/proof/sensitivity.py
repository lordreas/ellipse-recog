"""Open item M11 (docs/proof/sensitivity.md): sensitivity of the fixed engine values of the final design.

One value at a time is set to about 0.5, 0.75, 1.5 and 2 times its default (nearest sensible step for integers); all
other values stay at their defaults. Development data only: NCLT 2012-05-26 against the map 2012-01-15 (control: the
same drive against KITTI 00) and MulRan Riverside03 against Riverside01 (control: against DCC01); the sample of the
tilt test (docs/proof/tilt_test.md: 1,000 own queries per set, seed 20261226, all control queries); single scan.

For every changed value that changes the counts of the views, the map-only step runs again on both maps of the set
with the changed engine, and the decision uses the tails of these new views (the method: thresholds from the map's own
views). Values that enter the map triples (neighbours, triple span limits, stop list) build the map triples again
(engine cache) from the stored landmark map. Values of the decision only (candidates, other place, exclusion radius,
tail start) take the stored default views. No change under src/: values are set through the method parameters
(configs row ``ours_uf_nclt`` / ``ours_uf_car`` copied and changed in memory) or, where the method has no parameter, by
setting a module constant in this process (moved copies of the count check: ``lmrules.PERTURB``; other place of the
view statistics: ``map_statistics.OTHER_PLACE``).

  sensitivity.py mirror                         map folders on the T9 with links to the stored maps and engine caches
  sensitivity.py run --var V --val X --set S    map-only step (if needed) and queries -> OUT/{views,res}/V/X/
  sensitivity.py table                          decision, labels, check, tables -> OUT/summary.json, OUT/table.md

The ground truth is read only by ``table``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
import tomllib
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'paper_tables', 'fp_audit', 'proof'):
    sys.path.insert(0, str(ROOT / 'scripts' / p))
OUT = Path('/media/leonard/T9/ellipse-recog/sensitivity')
UNIFIED = ROOT / 'configs' / 'lidar_benchmarks' / 'unified.toml'
ROW = {'nclt': 'ours_uf_nclt', 'mulran': 'ours_uf_car'}
MAPS = {('nclt', 'own'): 'lm_test2', ('nclt', 'ctl'): 'control_kitti00_lm_test2',
        ('mulran', 'own'): 'ours_u_Riverside01', ('mulran', 'ctl'): 'ours_u_DCC01'}
STORED_VIEWS = {('nclt', 'own'): 'src_f3', ('nclt', 'ctl'): 'src_final',          # KITTI 00: no file with the object
                ('mulran', 'own'): 'src_f3', ('mulran', 'ctl'): 'src_f3'}         # count (tilt_test.md section 4)
DEFAULT_KEY = 'cfce6e24'
PERTURB0 = ((6.0, 0.0, 0.0), (-6.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, -6.0, 0.0), (4.2, 4.2, 0.0), (0.0, 0.0, 90.0),
            (0.0, 0.0, 180.0), (0.0, 0.0, 270.0))

# name: (where, default, steps, side). where: engine.<k> | extra.<k> | lmrule.<k> | pool | perturb | map_select.drop |
# views.top | views.other | stats.drop | stats.q. side: 'map' (map triples rebuilt, views again), 'query' (views again),
# 'decision' (stored default views; queries again), 'stats' (stored default views and rows).
VARIANTS = {
    # M11 (open decisions): vote bins, neighbours, gates, count radius, hypotheses
    'vote_cell': ('engine.vote_cell', 3.0, (1.5, 2.25, 4.5, 6.0), 'query'),
    'vote_angle_deg': ('engine.vote_angle_deg', 10.0, (5.0, 7.5, 15.0, 20.0), 'query'),
    'take': ('engine.take', 8, (4, 6, 12, 16), 'map'),
    'fit_radius': ('engine.fit_radius', 0.5, (0.25, 0.375, 0.75, 1.0), 'query'),
    'regroup': ('extra.regroup', 1.5, (0.75, 1.125, 2.25, 3.0), 'query'),
    'count_radius': ('engine.count_radius', 0.8, (0.4, 0.6, 1.2, 1.6), 'query'),
    'groups': ('engine.groups', 50, (25, 38, 64), 'query'),            # the kernels hold at most 64 groups
    # 'lm_gate' (lmrule.gate 1.5 m): removed from the engine on 2026-12-30 (no effect for any gate >= 0.3 m)
    'lm_radius': ('lmrule.radius', 0.3, (0.15, 0.225, 0.45, 0.6), 'query'),
    'lm_top': ('views.top', 5, (3, 4, 8, 10), 'decision'),
    'other_m': ('views.other', 5.0, (2.5, 3.75, 7.5, 10.0), 'decision'),
    # further hand-set values of kb/results/00_method.md with a parameter
    'hash_radius': ('engine.hash_radius', 0.8, (0.4, 0.6, 1.2, 1.6), 'query'),
    'pool_radii': ('pool', 1.0, (0.5, 0.75, 1.5, 2.0), 'query'),        # factor on (4.0, 0.8, 0.8) m
    'final_radius': ('engine.final_radius', 0.4, (0.2, 0.3, 0.6, 0.8), 'query'),
    'query_cap': ('engine.query_cap', 1024, (512, 768, 1536, 2048), 'query'),
    'cell_cap': ('extra.cell_cap', 256, (128, 192, 384, 512), 'query'),
    'order_slack': ('engine.order_slack', 0.6, (0.3, 0.45, 0.9, 1.2), 'query'),
    'perturb_shift': ('perturb', 6.0, (3.0, 4.5, 9.0, 12.0), 'query'),  # shift of the moved copies (m)
    'neighborhood_radius': ('engine.neighborhood_radius', 25.0, (12.5, 18.75, 37.5, 50.0), 'map'),
    'min_span': ('engine.min_span', 4.0, (2.0, 3.0, 6.0, 8.0), 'map'),
    'max_span': ('engine.max_span', 40.0, (20.0, 30.0, 60.0, 80.0), 'map'),
    'stop_drop': ('map_select.drop', 0.2, (0.1, 0.15, 0.3, 0.4), 'map'),
    'exclusion': ('stats.drop', 30.0, (15.0, 22.5, 45.0, 60.0), 'stats'),
    'tail_q': ('stats.q', 0.9, (0.95, 0.925, 0.85, 0.8), 'stats'),     # tail share 0.1 x 0.5, 0.75, 1.5, 2
}
ORDER = list(VARIANTS)
EMPTY = np.zeros((0, 3), np.float32)


def vdir(kind, var, val):
    return OUT / kind / var / str(val)


def mirror_wd(sname, kind):
    return OUT / 'maps' / MAPS[(sname, kind)] / 'map'


def cmd_mirror(a):
    """Map folders on the T9 with copies of the stored maps (landmarks) and of their default engine cache and sub-cell
    layout (the T9 is exFAT: no links), so that every new cache and layout file of a variant is written on the T9."""
    import map_null as MN
    from ellipse_recog.methods.ours_engine import engine_cache_path
    import lc as L
    eng = OUT / 'demos' / 'boreas' / 'engine'
    eng.mkdir(parents=True, exist_ok=True)
    for (sname, kind), key in MAPS.items():
        src = MN.FIXED_MAPS[(sname, key)]
        wd = mirror_wd(sname, kind)
        wd.mkdir(parents=True, exist_ok=True)
        for name in ('landmarks.npz', 'map_info.json', '.built'):
            if (src / name).exists() and not (wd / name).exists():
                shutil.copy2(src / name, wd / name)
        m = L.unified('ours_uf', sname).m
        c0 = engine_cache_path(src, m.ecfg, m._map_select())
        c1 = engine_cache_path(wd, m.ecfg, m._map_select())
        assert c1.parent == eng and c0.name == c1.name, (c0, c1)
        for f in (c0, c0.with_name(f'{c0.stem}.layout-sub-r0.8.npz')):
            if not (eng / f.name).exists():
                shutil.copy2(f, eng / f.name)
        print(sname, kind, wd, '->', src, [f.name for f in eng.glob(c1.stem + '*')], flush=True)


def params(sname, var, val):
    """Method parameters of the final design with one value changed."""
    p = copy.deepcopy(tomllib.loads(UNIFIED.read_text())['methods'][ROW[sname]])
    if var == 'default':
        return p
    where = VARIANTS[var][0]
    head, _, k = where.partition('.')
    if head == 'engine':
        p['engine'][k] = val
        if k in p['spatial']:                  # the same value in the (non-triple) spatial table, for consistency
            p['spatial'][k] = val
    elif head == 'extra':
        p['engine']['extra'][k] = val
    elif head == 'lmrule':
        p['lmrule'][k] = val
    elif head == 'pool':
        p['engine']['pool_radii'] = [4.0 * val, 0.8 * val, 0.8 * val]
    elif head == 'map_select':
        p['map_select'][k] = val
    elif head == 'views' and k == 'top':
        p['lmrule']['top'] = int(val)
    elif head == 'views' and k == 'other':
        p['lmrule']['other_m'] = float(val)
    elif head in ('perturb',):
        pass                                    # module constant (set_constants)
    else:
        raise ValueError(where)
    return p


def set_constants(var, val):
    """Values without a method parameter: module constants of this process (no source change)."""
    import ellipse_recog.core.lmrules as LR
    import ellipse_recog.core.map_statistics as MS
    LR.PERTURB = PERTURB0
    MS.OTHER_PLACE = 5.0
    if var == 'perturb_shift':
        f = float(val) / 6.0
        LR.PERTURB = tuple((dx * f, dy * f, da) for dx, dy, da in PERTURB0)
    if var == 'other_m':
        MS.OTHER_PLACE = float(val)


def method(sname, var, val):
    import lc as L
    from ellipse_recog.api import make_method
    p = params(sname, var, val)
    lcm = L.OursLC.__new__(L.OursLC)
    lcm.m = make_method(p.pop('method'), p)
    return lcm


def parse_val(var, s):
    if var == 'default':
        return 'default'
    d = VARIANTS[var][1]
    return int(s) if isinstance(d, int) else float(s)


def own_engine_files(sname):
    """Engine cache and layout files of this set's mirrored maps other than the default copies (made by a variant)."""
    eng = OUT / 'demos' / 'boreas' / 'engine'
    out = []
    for kind in ('own', 'ctl'):
        stem = f'{MAPS[(sname, kind)]}-map-'
        keep = {f'{stem}{DEFAULT_KEY}.npz', f'{stem}{DEFAULT_KEY}.layout-sub-r0.8.npz'}
        for f in eng.glob(stem + '*'):
            if f.name not in keep:
                out.append(f)
    return out


def cmd_run(a):
    import map_null as MN
    import tilt_test as TT
    var, val = a.var, parse_val(a.var, a.val)
    side = 'default' if var == 'default' else VARIANTS[var][3]
    if side == 'stats':
        raise ValueError('stats variants need no run')
    set_constants(var, val)
    sm = TT.sample()[a.set]
    seq = TT.SETS[a.set]['seq']
    D = TT.dataset(a.set)
    rd, vd = vdir('res', var, val), vdir('views', var, val)
    rd.mkdir(parents=True, exist_ok=True)
    vd.mkdir(parents=True, exist_ok=True)
    for kind in ('own', 'ctl'):
        out = rd / f'{a.set}_{kind}.jsonl'
        vout = vd / f'{a.set}_{kind}.npz'
        if out.exists() and (side == 'decision' or vout.exists()):
            print(out, 'exists', flush=True)
            continue
        t0 = time.perf_counter()
        lcm = method(a.set, var, val)
        wd = mirror_wd(a.set, kind)
        lcm.load(wd)
        t_load = time.perf_counter() - t0
        info = dict(var=var, val=val, set=a.set, kind=kind, load_s=t_load, side=side)
        if side != 'decision' and not vout.exists():          # map-only step with this engine (all views)
            top = lcm.m.lmrule['top']
            lcm.m.lmrule['top'] = 50
            tmp = vout.with_name(vout.stem + '.tmp.npz')
            nrun, dt = MN.run_views(lcm.m, wd, tmp, tag=f'sens_{var}_{val}')
            tmp.replace(vout)
            lcm.m.lmrule['top'] = top
            info.update(views=nrun, views_s=dt)
            print(f'{var} {val} {a.set} {kind}: {nrun} views in {dt:.0f} s', flush=True)
        ex = lcm.m.extract
        qs = sm['own'] if kind == 'own' else sm['ctl']
        rows = []
        t1 = time.perf_counter()
        for i, _ in qs:
            i = int(i)
            uid = D.uid(seq, i)
            t2 = time.perf_counter()
            lm = ex(_frame(uid, EMPTY if ex.path(uid).exists() else D.scan(seq, i)))   # landmark cache
            r = TT.query_with(lcm, lm, uid)
            T = r.get('T')
            rows.append(dict(set=a.set, kind=kind, frame=i, n_lm=len(lm), lm_score=r.get('lm_score'),
                             lm_pick=r.get('lm_pick'), lm_margin=r.get('lm_margin'), lm_obj=r.get('lm_obj'),
                             est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                             s_wall=time.perf_counter() - t2))
        info.update(queries=len(rows), queries_s=time.perf_counter() - t1)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(out)
        (rd / f'{a.set}_{kind}.info.json').write_text(json.dumps(info))
        print(f'{var} {val} {a.set} {kind}: {len(rows)} queries in {info["queries_s"]:.0f} s', flush=True)
        del lcm
        import torch
        torch.cuda.empty_cache()
    if side == 'map' or var in ('hash_radius',):    # caches and layouts made by this variant: not needed again
        for f in own_engine_files(a.set):
            f.unlink()
            print('removed', f, flush=True)


def _frame(uid, p):
    import lc as L
    return L._frame(uid, p)


def jobs_list(a):
    """Job lines for the chain: '<var> <val> <set>' (map-only step and queries per set)."""
    out = [('default', 'default', s) for s in ('nclt', 'mulran')]
    for var in ORDER:
        _, _, steps, side = VARIANTS[var]
        if side == 'stats':
            continue
        for v in steps:
            for s in ('nclt', 'mulran'):
                out.append((var, v, s))
    for j in out:
        print(*j)


# ---- tables (evaluation: reads the ground truth) ----------------------------------------------------------------------
def load_rows(var, val, sname, kind):
    f = vdir('res', var, val) / f'{sname}_{kind}.jsonl'
    if not f.exists():
        return None
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def views_file(var, val, sname, kind):
    f = vdir('views', var, val) / f'{sname}_{kind}.npz'
    return f if f.exists() else None


def statistics(z, drop=30.0, top=5, other=5.0, q=0.9):
    import ellipse_recog.core.map_statistics as MS
    MS.OTHER_PLACE = other
    v = MS.view_statistics(z, drop, top, window=False)
    MS.OTHER_PLACE = 5.0
    ok = np.isfinite(v['best'])
    v = {k: x[ok] for k, x in v.items()}
    tb, tl = MS.tail_model(v['best'], q), MS.tail_model(v['lead'], q)
    ob = v['obj'][np.isfinite(v['obj'])]
    to = MS.tail_model(ob, q) if len(ob) else None
    if to is not None:                         # tail of F over the views (third test, calibrated), same q
        f = MS.fisher(-np.log10(MS.tail_p(v['best'], tb)), -np.log10(MS.tail_p(v['obj'], to)))
        to['f'] = MS.tail_model(f[np.isfinite(v['obj'])], q)
    return dict(views=int(ok.sum()), tb=tb, tl=tl, to=to, theta=float(MS.level(tb)), delta=float(MS.level(tl)),
                theta_o=None if to is None else float(MS.level(to)))


def decide(rows, st):
    import ellipse_recog.core.map_statistics as MS
    s = np.array([(-np.inf if not isinstance(r.get('lm_score'), list) or r.get('lm_pick') is None
                   else float(r['lm_score'][int(r['lm_pick'])])) for r in rows])
    g = np.array([(-np.inf if r.get('lm_margin') is None else float(r['lm_margin'])) for r in rows])
    est = np.array([r['est'] is not None for r in rows])
    o = np.array([MS.pick_value(r.get('lm_obj'), r.get('lm_pick')) for r in rows])
    o = np.where(est, o, 0.0)
    if st['views'] < MS.MIN_VIEWS:
        z = np.zeros(len(rows))
        return dict(s=s, g=g, S=z, G=z, F=z, acc=np.zeros(len(rows), bool), acc2=np.zeros(len(rows), bool))
    if st['to'] is None:                       # map statistics without the object count: two tests
        S, G, ok = MS.decide(s, g, st['tb'], st['tl'])
        F = np.full(len(rows), np.nan)
        acc = ok
    else:
        S, G, _, F, _, acc = MS.decide_f(s, g, o, st['tb'], st['tl'], st['to'])
        ok = (S >= 3) & (G >= 3)
    return dict(s=s, g=g, S=S, G=G, F=F, acc=est & acc, acc2=est & ok)


def labels(rows, d, sname, P):
    from lc_eval import rot_deg
    lab = []
    for r, a in zip(rows, d['acc']):
        if not a:
            lab.append('refused')
            continue
        if r['kind'] == 'ctl':
            lab.append('control')
            continue
        E = np.asarray(r['est']).reshape(4, 4)
        Tg = P[int(r['frame'])]
        te = float(np.linalg.norm(E[:3, 3] - Tg[:3, 3]))
        re = rot_deg(E[:3, :3].T @ Tg[:3, :3])
        lab.append('found' if te <= 2.0 and re <= 5.0 else ('near' if te <= 15.0 else 'wrong'))
    return lab


def cell(var, val, sname, P, cache):
    """Found / near / wrong / refused among the own queries, control answers, thresholds, median time."""
    side = 'default' if var == 'default' else VARIANTS[var][3]
    rvar, rval = (var, val) if side in ('default', 'query', 'map', 'decision') else ('default', 'default')
    vvar, vval = (var, val) if side in ('default', 'query', 'map') else ('default', 'default')
    kw = {}
    if side in ('decision', 'stats'):
        where = VARIANTS[var][0]
        kw = {'views.top': dict(top=int(val)), 'views.other': dict(other=float(val)), 'stats.drop': dict(drop=float(val)),
              'stats.q': dict(q=float(val))}[where]
    out = dict(var=var, val=val, set=sname)
    for kind in ('own', 'ctl'):
        rows = load_rows(rvar, rval, sname, kind)
        vf = views_file(vvar, vval, sname, kind)
        if rows is None or vf is None:
            return None
        ck = (str(vf), json.dumps(kw, sort_keys=True))
        if ck not in cache:
            cache[ck] = statistics(np.load(vf), **kw)
        st = cache[ck]
        d = decide(rows, st)
        lab = labels(rows, d, sname, P[sname])
        for k, x in enumerate(lab):            # every false answer: frame, error, scores
            if x not in ('wrong', 'control'):
                continue
            E = np.asarray(rows[k]['est']).reshape(4, 4)
            Tg = P[sname][int(rows[k]['frame'])]
            from lc_eval import rot_deg
            out.setdefault('false_list', []).append(dict(
                kind=kind, frame=int(rows[k]['frame']), te=float(np.linalg.norm(E[:3, 3] - Tg[:3, 3])),
                re=float(rot_deg(E[:3, :3].T @ Tg[:3, :3])), S=float(d['S'][k]), G=float(d['G'][k]),
                F=float(d['F'][k]), s=float(d['s'][k]), g=float(d['g'][k])))
        out[f'{kind}_theta'], out[f'{kind}_delta'], out[f'{kind}_views'] = st['theta'], st['delta'], st['views']
        out[f'{kind}_third'] = st['to'] is not None
        out[f'{kind}_ms'] = 1e3 * float(np.median([r['s_wall'] for r in rows]))
        if kind == 'own':
            for c in ('found', 'near', 'wrong', 'refused'):
                out[c] = lab.count(c)
            out['own'] = len(rows)
            fo = [k for k, x in enumerate(lab) if x == 'found']
            out['S_found_med'] = float(np.median(d['S'][fo])) if fo else None
            out['G_found_med'] = float(np.median(d['G'][fo])) if fo else None
            out['n_lm_med'] = float(np.median([r['n_lm'] for r in rows]))
        else:
            out['controls'] = len(rows)
            out['control_answers'] = lab.count('control')
            out['control_answers_two_tests'] = int(d['acc2'].sum())
            out['ctl_S_max'] = float(np.max(d['S'])) if len(rows) else None
    return out


def check(P):
    """Default run against the stored rows (pick, s, g, pose), the stored map-only files (every view: scores, object
    counts, positions) and the stored S, G and decisions (fp_audit dev.pkl; tilt test rows.pkl at 0 deg)."""
    import pandas as pd
    import map_null as MN
    import tilt_test as TT
    out = {}
    dev = pd.read_pickle(TT.LB.parents[0] / 'fp_audit' / 'dev.pkl')
    devset = {'nclt': 'dev_nclt', 'mulran': 'dev_mulran_xs'}
    tilt = pd.read_pickle(TT.OUT / 'rows.pkl')
    tilt = tilt[(tilt['tilt'] == 0) & (tilt['row'] == 'single') & (tilt['form'] == 'lm')]
    for sname in ('nclt', 'mulran'):
        for kind in ('own', 'ctl'):
            rows = load_rows('default', 'default', sname, kind)
            if rows is None:
                continue
            st_rows = {int(r['frame']): r for r in TT.stored(sname, 'single', kind)}
            same_pick = 0
            ds = dg = dT = 0.0
            for r in rows:
                q = st_rows[int(r['frame'])]
                same_pick += int(q.get('lm_pick') == r.get('lm_pick'))
                s0 = -np.inf if not isinstance(q.get('lm_score'), list) else float(q['lm_score'][int(q['lm_pick'])])
                s1 = -np.inf if not isinstance(r.get('lm_score'), list) else float(r['lm_score'][int(r['lm_pick'])])
                g0 = -np.inf if q.get('lm_margin') is None else float(q['lm_margin'])
                g1 = -np.inf if r.get('lm_margin') is None else float(r['lm_margin'])
                ds = max(ds, 0.0 if s0 == s1 else abs(s0 - s1))
                dg = max(dg, 0.0 if g0 == g1 else abs(g0 - g1))
                e0, e1 = q.get('est'), r.get('est')
                if (e0 is None) != (e1 is None):
                    dT = np.inf
                elif e0 is not None:
                    dT = max(dT, float(np.max(np.abs(np.asarray(e0) - np.asarray(e1)))))
            rec = dict(queries=len(rows), same_pick=same_pick, max_ds=ds, max_dg=dg, max_dpose=dT)
            # views against the stored map-only file
            z1 = np.load(views_file('default', 'default', sname, kind))
            z0 = np.load(MN.OUT / STORED_VIEWS[(sname, kind)] / sname / f'{MAPS[(sname, kind)]}.npz')
            same_v = np.array_equal(z0['view'], z1['view'])
            rec['views_equal_index'] = bool(same_v)
            if same_v:
                a0, a1 = z0['score'], z1['score']
                rec['views_max_dscore'] = float(np.nanmax(np.abs(np.where(np.isfinite(a0), a0, 0)
                                                                 - np.where(np.isfinite(a1), a1, 0))))
                rec['views_nan_equal'] = bool(np.array_equal(np.isfinite(a0), np.isfinite(a1)))
                rec['views_max_dt'] = float(np.nanmax(np.abs(z0['t'] - z1['t'])))
                if 'obj' in z0.files:
                    rec['views_max_dobj'] = float(np.nanmax(np.abs(np.where(np.isfinite(z0['obj']), z0['obj'], 0)
                                                                   - np.where(np.isfinite(z1['obj']), z1['obj'], 0))))
            # S, G against dev.pkl; decision against the tilt test's 0 deg rows
            st = statistics(z1)
            d = decide(rows, st)
            v = dev[(dev['set'] == devset[sname]) & (dev['row'] == 'ours_uf') & (dev['seq'] == TT.SETS[sname]['seq'])
                    & (dev['own'] == (kind == 'own'))].set_index('frame')
            fr = np.array([int(r['frame']) for r in rows])
            com = np.isin(fr, v.index)
            if com.any():
                vS = v.loc[fr[com], 'S'].to_numpy(float)
                vG = v.loc[fr[com], 'G'].to_numpy(float)
                f0 = lambda x: np.where(np.isfinite(x), x, 0)  # noqa: E731
                rec['dev_rows'] = int(com.sum())
                rec['max_dS'] = float(np.max(np.abs(f0(vS) - f0(d['S'][com]))))
                rec['max_dG'] = float(np.max(np.abs(f0(vG) - f0(d['G'][com]))))
                rec['two_test_equal'] = int((v.loc[fr[com], 'acc'].to_numpy(bool) == d['acc2'][com]).sum())
            t = tilt[(tilt['set'] == sname) & (tilt['kind'] == kind)].set_index('frame')
            rec['tilt_decision_equal'] = int((t.loc[fr, 'acc'].to_numpy(bool) == d['acc']).sum())
            rec['tilt_two_only'] = bool(t['two_only'].any())
            out[f'{sname}/{kind}'] = rec
    return out


def cmd_table(a):
    import tilt_test as TT
    P = {s: TT.dataset(s).poses(TT.SETS[s]['seq']) for s in ('nclt', 'mulran')}
    cache = {}
    res = dict(check=check(P), cells=[])
    print(json.dumps(res['check'], indent=1, default=float), flush=True)
    base = {s: cell('default', 'default', s, P, cache) for s in ('nclt', 'mulran')}
    res['cells'] += [b for b in base.values() if b]
    for var in ORDER:
        for v in VARIANTS[var][2]:
            for s in ('nclt', 'mulran'):
                c = cell(var, v, s, P, cache)
                if c is not None:
                    res['cells'].append(c)
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    md = tables(res, base)
    (OUT / 'table.md').write_text(md)
    print(md)


def tables(res, base):
    lines = []
    by = {}
    for c in res['cells']:
        by[(c['var'], c['val'], c['set'])] = c
    fmt = lambda c: f"{c['found']} / {c['near']} / {c['wrong']} / {c['refused']}"  # noqa: E731
    lines.append('| Value | Step | Factor | NCLT f / n / w / r | NCLT ctl | NCLT theta, delta | MulRan f / n / w / r | '
                 'MulRan ctl | MulRan theta, delta | NCLT ms | MulRan ms |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for s in ('nclt', 'mulran'):
        if base.get(s) is None:
            return '\n'.join(lines) + '\n(default missing)\n'
    lines.append('| default | - | 1 | ' + ' | '.join([
        fmt(base['nclt']), str(base['nclt']['control_answers']),
        f"{base['nclt']['own_theta']:.2f}, {base['nclt']['own_delta']:.2f}",
        fmt(base['mulran']), str(base['mulran']['control_answers']),
        f"{base['mulran']['own_theta']:.2f}, {base['mulran']['own_delta']:.2f}",
        f"{base['nclt']['own_ms']:.1f}", f"{base['mulran']['own_ms']:.1f}"]) + ' |')
    sens = {}
    for var in ORDER:
        d0 = VARIANTS[var][1]
        for v in VARIANTS[var][2]:
            n, m = by.get((var, v, 'nclt')), by.get((var, v, 'mulran'))
            cols = []
            for c, s in ((n, 'nclt'), (m, 'mulran')):
                if c is None:
                    cols += ['not run', '-', '-']
                else:
                    cols += [fmt(c), str(c['control_answers']), f"{c['own_theta']:.2f}, {c['own_delta']:.2f}"]
            cols += [f"{n['own_ms']:.1f}" if n else '-', f"{m['own_ms']:.1f}" if m else '-']
            lines.append(f'| {var} | {v} | {v / d0:.2f} | ' + ' | '.join(cols) + ' |')
            for c, s in ((n, 'nclt'), (m, 'mulran')):
                if c is None:
                    continue
                f0 = base[s]['found']
                rel = (c['found'] - f0) / f0
                e = sens.setdefault(var, dict(inner={'nclt': 0.0, 'mulran': 0.0}, outer={'nclt': 0.0, 'mulran': 0.0},
                                              false_inner=0, false=0, rel={}))
                e['rel'][f'{s}@{v}'] = rel
                inner = v in VARIANTS[var][2][1:3]          # the steps of about 0.75 and 1.5 times
                key = 'inner' if inner else 'outer'
                if abs(rel) > abs(e[key][s]):
                    e[key][s] = rel
                e['false'] += c['wrong'] + c['control_answers']
                if inner:
                    e['false_inner'] += c['wrong'] + c['control_answers']
    lines.append('')
    lines.append('| Value | inner steps | largest found change at the inner steps, NCLT / MulRan | at the outer steps | '
                 'false answers, inner / all steps | sensitive |')
    lines.append('|---|---|---|---|---|---|')
    for var, e in sens.items():
        mi = max(abs(e['inner']['nclt']), abs(e['inner']['mulran']))
        st = VARIANTS[var][2][1:3]
        lines.append(f"| {var} | {st[0]}, {st[1]} | {100 * e['inner']['nclt']:+.1f} % / {100 * e['inner']['mulran']:+.1f} % | "
                     f"{100 * e['outer']['nclt']:+.1f} % / {100 * e['outer']['mulran']:+.1f} % | "
                     f"{e['false_inner']} / {e['false']} | {'yes' if mi > 0.05 or e['false_inner'] > 0 else 'no'} |")
    res['sensitivity'] = sens
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['mirror', 'run', 'jobs', 'table'])
    ap.add_argument('--var', default='default')
    ap.add_argument('--val', default='default')
    ap.add_argument('--set', default='nclt', choices=['nclt', 'mulran'])
    a = ap.parse_args()
    {'mirror': cmd_mirror, 'run': cmd_run, 'jobs': jobs_list, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
