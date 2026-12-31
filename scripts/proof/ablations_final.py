"""Group B of docs/proof/ablations_final.md: ablations of the final design on the two-set sample of the sensitivity study.

Sample and tooling of scripts/proof/sensitivity.py (docs/proof/sensitivity.md section 2): NCLT 2012-05-26 against the
map 2012-01-15 (control: against KITTI 00) and MulRan Riverside03 against Riverside01 (control: against DCC01); the
1,000 own queries per set of the tilt test (seed 20261226) and all control queries; single scan; query landmarks from
the stored landmark cache. For every variant that changes the counts of the views, the map-only step runs again on
both maps of the set with the changed engine; the decision (S >= 3, G >= 3, Fc >= 3) uses the tails of these views.
Development data only.

  ablations_final.py mirror                       map folders under OUT/maps (copies of the sensitivity mirror: maps
                                                  and default engine caches); filtered maps for objects / corners only
  ablations_final.py run --var V --set S          map-only step (if the variant changes views) and queries
                                                  -> OUT/{views,res}/V/
  ablations_final.py time --var V --set S         own queries only, for the time per query (run under the exclusive
                                                  GPU lock) -> OUT/time/V/
  ablations_final.py table                        decision, labels, checks, tables -> OUT/summary.json, OUT/table.md

Values are set in a copy of the configuration row in memory (``ours_uf_nclt`` / ``ours_uf_car``); the moved copies of
the count check are a module constant of this process (as sensitivity.py; ``lmrules.PERTURB``). The ground truth is
read only by ``table``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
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
OUT = Path(os.environ.get('ABLATIONS_OUT', ROOT / 'data' / 'work' / 'ablations_final'))   # maps, engine caches, results
STAGE = os.environ.get('ABLATIONS_STAGE', '')      # results of one code state under OUT/<kind>/<stage>/ (removals_final.md)
SENS = Path('/media/leonard/T9/ellipse-recog/sensitivity')
UNIFIED = ROOT / 'configs' / 'lidar_benchmarks' / 'unified.toml'
ROW = {'nclt': 'ours_uf_nclt', 'mulran': 'ours_uf_car'}
MAPS = {('nclt', 'own'): 'lm_test2', ('nclt', 'ctl'): 'control_kitti00_lm_test2',
        ('mulran', 'own'): 'ours_u_Riverside01', ('mulran', 'ctl'): 'ours_u_DCC01'}
DEFAULT_KEY = 'cfce6e24'
PERTURB0 = ((6.0, 0.0, 0.0), (-6.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, -6.0, 0.0), (4.2, 4.2, 0.0), (0.0, 0.0, 90.0),
            (0.0, 0.0, 180.0), (0.0, 0.0, 270.0))
_S45 = 6.0 / np.sqrt(2.0)
PERTURBS = {
    'plain': ((1.0e6, 0.0, 0.0),),               # one copy far outside every map: its count is 0, so s = c (plain count)
    'shifts': PERTURB0[:5],
    'turns': PERTURB0[5:],
    'four': ((6.0, 0.0, 0.0), (0.0, -6.0, 0.0), (0.0, 0.0, 90.0), (0.0, 0.0, 270.0)),
    'sixteen': tuple((6.0 * np.cos(np.radians(a)), 6.0 * np.sin(np.radians(a)), 0.0) for a in range(0, 360, 45))
    + tuple((0.0, 0.0, float(a)) for a in range(40, 360, 40)),
}

# name: (list of (where, value), side, audit rows, purpose). where: engine.<k> | extra.<k> | lmrule.<k> |
# map_select.<k> | gpu.<k> | perturb | landmarks. side: 'map' (map triples built again, views again), 'query' (views
# again), 'none' (default). purpose 'speed' for parts that exist for speed or memory (rule of section 1.1).
VARIANTS = {
    'default': ([], 'none', '-', 'answers'),
    'regroup_off': ([('extra.regroup', 0.0)], 'query', 'R2, R3', 'answers'),
    'one_grid': ([('extra.one_grid', True)], 'query', 'V4', 'answers'),
    'final_refit_off': ([('extra.final_refit', False)], 'query', 'R5', 'pose'),
    'final_radius_0': ([('engine.final_radius', 0.0)], 'query', 'R5 (0.4 m pass only)', 'pose'),
    'fit_gravity': ([('extra.fit', 'gravity')], 'query', 'R6', 'pose'),
    'plain_count': ([('perturb', 'plain')], 'query', 'C7', 'answers'),
    'copies_shifts': ([('perturb', 'shifts')], 'query', 'C9', 'answers'),
    'copies_turns': ([('perturb', 'turns')], 'query', 'C9', 'answers'),
    'copies_4': ([('perturb', 'four')], 'query', 'C10', 'answers'),
    'copies_16': ([('perturb', 'sixteen')], 'query', 'C10', 'answers'),
    'cand_2e6': ([('extra.max_candidates', 2_000_000)], 'query', 'L5', 'speed'),
    'cand_8e6': ([('extra.max_candidates', 8_000_000)], 'query', 'L5', 'speed'),
    'cand_off': ([('extra.max_candidates', 0), ('gpu.gpu_memory_gb', 12.0)], 'query', 'L5', 'speed'),
    'fit_radius_off': ([('engine.fit_radius', 1.0e3)], 'query', 'V1', 'speed'),
    'max_span_off': ([('engine.max_span', 1.0e3)], 'map', 'T4', 'answers'),
    'min_span_2': ([('engine.min_span', 2.0)], 'map', 'T3', 'answers'),
    'min_span_0': ([('engine.min_span', 0.01)], 'map', 'T3', 'answers'),   # 0 is refused by the config check
    'slack_0': ([('engine.order_slack', 0.0)], 'query', 'T8a', 'answers'),
    'slack_all': ([('engine.order_slack', 100.0)], 'query', 'T8a, T8b', 'answers'),
    'nbr_radius_off': ([('engine.neighborhood_radius', 1.0e3)], 'map', 'T2', 'answers'),
    'stop_off': ([('map_select.drop', 0.0)], 'map', 'L3', 'speed'),
    'objects_only': ([('landmarks', 0)], 'map', 'F11', 'answers'),
    'corners_only': ([('landmarks', 1)], 'map', 'F11', 'answers'),
    'cell_read': ([('gpu.lookup', 'inplace:fmt=f32,sub=0')], 'query', 'L2', 'speed'),
    'select_rare': ([('extra.query_select', {'rule': 'rare'})], 'query', 'T6', 'answers'),
    'pick_a': ([('lmrule.pick', 'a')], 'decision', 'C11', 'answers'),     # views: default file, statistics of rule a
}
TIMED = ('default', 'cand_2e6', 'cand_8e6', 'cand_off', 'fit_radius_off', 'stop_off', 'cell_read', 'regroup_off',
         'one_grid', 'max_span_off', 'nbr_radius_off', 'slack_all', 'slack_0', 'min_span_0')
EMPTY = np.zeros((0, 3), np.float32)


def vdir(kind, var):
    return OUT / kind / STAGE / var if STAGE else OUT / kind / var


def map_name(sname, kind, var):
    ch = dict(VARIANTS[var][0])
    if 'landmarks' in ch:
        return f"{MAPS[(sname, kind)]}_tag{ch['landmarks']}"
    return MAPS[(sname, kind)]


def map_wd(sname, kind, var='default'):
    return OUT / 'maps' / map_name(sname, kind, var) / 'map'


def engine_dir():
    return OUT / 'demos' / 'boreas' / 'engine'


def cmd_mirror(a):
    """Copies of the four maps and their default engine caches (from the sensitivity mirror) and the maps filtered to
    one landmark type (objects: tag 0, corners: tag 1; observations of the dropped type removed, indices remapped)."""
    eng = engine_dir()
    eng.mkdir(parents=True, exist_ok=True)
    for (sname, kind), key in MAPS.items():
        wd = map_wd(sname, kind)
        wd.mkdir(parents=True, exist_ok=True)
        src = SENS / 'maps' / key / 'map'
        for name in ('landmarks.npz', 'map_info.json', '.built'):
            if (src / name).exists() and not (wd / name).exists():
                shutil.copy2(src / name, wd / name)
        for f in (SENS / 'demos' / 'boreas' / 'engine').glob(f'{key}-map-{DEFAULT_KEY}*'):
            if not (eng / f.name).exists():
                shutil.copy2(f, eng / f.name)
        for tag in (0, 1):
            fw = OUT / 'maps' / f'{key}_tag{tag}' / 'map'
            if (fw / 'landmarks.npz').exists():
                continue
            fw.mkdir(parents=True, exist_ok=True)
            z = np.load(wd / 'landmarks.npz')
            keep = z['tag'] == tag
            new = np.full(len(keep), -1, np.int64)
            new[keep] = np.arange(int(keep.sum()))
            ob = keep[z['obs_owner']]
            d = {k: z[k] for k in z.files}
            for k in ('xyz', 'saliency', 'size', 'n_obs', 'tag'):
                d[k] = z[k][keep]
            d['obs_kf'] = z['obs_kf'][ob]
            d['obs_owner'] = new[z['obs_owner'][ob]].astype(z['obs_owner'].dtype)
            np.savez(fw / 'landmarks.npz', **d)
            for name in ('map_info.json', '.built'):
                if (wd / name).exists():
                    shutil.copy2(wd / name, fw / name)
            print(key, 'tag', tag, int(keep.sum()), 'of', len(keep), flush=True)
        print(sname, kind, wd, flush=True)


def params(sname, var):
    """Method parameters of the final design with the variant's values set."""
    p = copy.deepcopy(tomllib.loads(UNIFIED.read_text())['methods'][ROW[sname]])
    for where, val in VARIANTS[var][0]:
        head, _, k = where.partition('.')
        if head == 'engine':
            p['engine'][k] = val
            if k in p['spatial']:
                p['spatial'][k] = val
        elif head == 'extra':
            p['engine']['extra'][k] = val
        elif head == 'lmrule':
            p['lmrule'][k] = val
        elif head == 'map_select':
            p['map_select'][k] = val
        elif head == 'gpu':
            p['gpu'][k] = val
        elif head in ('perturb', 'landmarks'):
            pass
        else:
            raise ValueError(where)
    return p


def set_constants(var):
    import ellipse_recog.core.lmrules as LR
    LR.PERTURB = PERTURB0
    for where, val in VARIANTS[var][0]:
        if where == 'perturb':
            LR.PERTURB = PERTURBS[val]


def method(sname, var):
    import lc as L
    from ellipse_recog.api import make_method
    p = params(sname, var)
    lcm = L.OursLC.__new__(L.OursLC)
    lcm.m = make_method(p.pop('method'), p)
    return lcm


def keep_tag(var):
    ch = dict(VARIANTS[var][0])
    return ch.get('landmarks')


def filter_lm(lm, tag):
    from ellipse_recog.landmarks.base import Landmarks
    if tag is None or lm.tag is None:
        return lm
    k = np.asarray(lm.tag) == tag
    return Landmarks(np.asarray(lm.xyz)[k], np.asarray(lm.saliency)[k], np.asarray(lm.size)[k], lm.features, lm.kind,
                     lm.extract_s, np.asarray(lm.tag)[k])


_STAT = re.compile(r'(\w+)=(-?\d+)')


def query(lcm, lm, uid):
    """The unchanged localize of the method on the given landmarks; the fields of the decision and the run."""
    import lc as L
    mm = lcm.m
    ex = mm.extract
    mm.extract = lambda frame: lm
    t0 = time.perf_counter()
    try:
        est = mm.localize(L._frame(uid, EMPTY), None)
    finally:
        mm.extract = ex
    wall = time.perf_counter() - t0
    d, tm = est.debug, est.timing
    st = {k: int(v) for k, v in _STAT.findall(d.get('text', '')) if k in ('tuples', 'probes', 'candidates', 'fits',
                                                                         'groups', 'members', 'repeated')}
    T = est.T_map_lidar
    return dict(n_lm=len(lm), lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                lm_obj=np.asarray(d['lm_obj']).tolist() if 'lm_obj' in d else None,
                lm_t=np.asarray(d['lm_t']).reshape(-1, 3).tolist() if 'lm_t' in d else None,
                est=None if T is None else [float(v) for v in np.asarray(T).ravel()], s_wall=wall,
                backend_s=float(tm.get('backend_s', np.nan)), lmrule_s=float(tm.get('lmrule_s', np.nan)), **st)


def gpu_mem():
    import torch
    torch.cuda.synchronize()
    return int(torch.cuda.memory_allocated())


def cmd_run(a, timing=False):
    import map_null as MN
    import tilt_test as TT
    import torch
    var = a.var
    side = VARIANTS[var][1]
    set_constants(var)
    tag = keep_tag(var)
    sm = TT.sample()[a.set]
    seq = TT.SETS[a.set]['seq']
    D = TT.dataset(a.set)
    rd = vdir('time' if timing else 'res', var)
    vd = vdir('views', var)
    rd.mkdir(parents=True, exist_ok=True)
    vd.mkdir(parents=True, exist_ok=True)
    for kind in (('own',) if timing else ('own', 'ctl')):
        out = rd / f'{a.set}_{kind}.jsonl'
        vout = vd / f'{a.set}_{kind}.npz'
        if out.exists() and (timing or side == 'decision' or vout.exists()):
            print(out, 'exists', flush=True)
            continue
        m0 = gpu_mem()
        t0 = time.perf_counter()
        lcm = method(a.set, var)
        wd = map_wd(a.set, kind, var)
        lcm.load(wd)
        info = dict(var=var, set=a.set, kind=kind, load_s=time.perf_counter() - t0, side=side,
                    map_gpu_bytes=gpu_mem() - m0, map_triples=int(getattr(lcm.m.backend, 'T', -1)),
                    map_landmarks=int(len(lcm.m.lmap.xyz)))
        if not timing and side != 'decision' and not vout.exists():
            top = lcm.m.lmrule['top']
            lcm.m.lmrule['top'] = 50
            tmp = vout.with_name(vout.stem + '.tmp.npz')
            nrun, dt = MN.run_views(lcm.m, wd, tmp, tag=f'abl_{var}')
            tmp.replace(vout)
            lcm.m.lmrule['top'] = top
            info.update(views=nrun, views_s=dt)
            print(f'{var} {a.set} {kind}: {nrun} views in {dt:.0f} s', flush=True)
        ex = lcm.m.extract
        qs = sm['own'] if kind == 'own' else sm['ctl']
        rows = []
        torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        for i, _ in qs:
            i = int(i)
            uid = D.uid(seq, i)
            lm = filter_lm(ex(_frame(uid, EMPTY if ex.path(uid).exists() else D.scan(seq, i))), tag)
            r = query(lcm, lm, uid)
            r.update(set=a.set, kind=kind, frame=i)
            rows.append(r)
        info.update(queries=len(rows), queries_s=time.perf_counter() - t1,
                    peak_gpu_bytes=int(torch.cuda.max_memory_allocated()), repeats=int(lcm.m.backend.repeats))
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(out)
        (rd / f'{a.set}_{kind}.info.json').write_text(json.dumps(info))
        print(f'{var} {a.set} {kind}: {len(rows)} queries in {info["queries_s"]:.0f} s', flush=True)
        del lcm
        torch.cuda.empty_cache()
    if side == 'map' and not timing:          # caches made by this variant: not needed again (the time pass rebuilds)
        for f in own_engine_files(a.set):
            f.unlink()
            print('removed', f, flush=True)


def own_engine_files(sname):
    """Engine caches of this set's maps other than the default copies (made by a map-side variant)."""
    out = []
    for kind in ('own', 'ctl'):
        key = MAPS[(sname, kind)]
        keep = {f'{key}-map-{DEFAULT_KEY}.npz', f'{key}-map-{DEFAULT_KEY}.layout-sub-r0.8.npz'}
        for stem in (key, f'{key}_tag0', f'{key}_tag1'):
            out += [f for f in engine_dir().glob(f'{stem}-map-*') if f.name not in keep]
    return out


def _frame(uid, p):
    import lc as L
    return L._frame(uid, p)


def jobs_list(a):
    for var in VARIANTS:
        for s in ('nclt', 'mulran'):
            print(var, s)


# ---- tables (evaluation: reads the ground truth) ----------------------------------------------------------------------
def load_rows(kind, var, sname, part):
    f = vdir(kind, var) / f'{sname}_{part}.jsonl'
    if not f.exists():
        return None
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def load_info(kind, var, sname, part):
    f = vdir(kind, var) / f'{sname}_{part}.info.json'
    return json.loads(f.read_text()) if f.exists() else None


def views_npz(var, sname, part):
    v = var if VARIANTS[var][1] not in ('none', 'decision') else 'default'
    f = vdir('views', v) / f'{sname}_{part}.npz'
    return np.load(f) if f.exists() else None


def view_stats_pick_a(z, drop=30.0, top=5, other=5.0):
    """map_statistics.view_statistics with the pick of rule a (the first of the remaining hypotheses, not the largest
    count): audit row C11."""
    best, lead, objp = [], [], []
    ob = z['obj']
    for j, sc, t, p, oc in zip(z['view'], z['score'], z['t'], z['pos'], ob):
        d = np.hypot(*(t[:, :2] - p[:2]).T)
        ok = np.isfinite(sc) & (d > drop)
        s, tt, oo = sc[ok][:top], t[ok][:top], oc[ok][:top]
        if not len(s):
            best.append(np.nan), lead.append(np.nan), objp.append(np.nan)
            continue
        i = 0
        o = np.hypot(*(tt[:, :2] - tt[i, :2]).T) > other
        o[i] = False
        best.append(s[i]), lead.append(s[i] - (s[o].max() if o.any() else 0.0)), objp.append(oo[i])
    return dict(best=np.array(best), lead=np.array(lead), obj=np.array(objp))


def stats_from(v):
    import ellipse_recog.core.map_statistics as MS
    ok = np.isfinite(v['best'])
    v = {k: x[ok] for k, x in v.items()}
    tb, tl = MS.tail_model(v['best']), MS.tail_model(v['lead'])
    ob = v['obj'][np.isfinite(v['obj'])]
    to = MS.tail_model(ob)
    f = MS.fisher(-np.log10(MS.tail_p(v['best'], tb)), -np.log10(MS.tail_p(v['obj'], to)))
    to['f'] = MS.tail_model(f[np.isfinite(v['obj'])])
    return dict(views=int(ok.sum()), tb=tb, tl=tl, to=to, theta=float(MS.level(tb)), delta=float(MS.level(tl)))


def errors(rows, P, sname):
    from lc_eval import rot_deg
    te, re = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for k, r in enumerate(rows):
        if r['est'] is None or r['kind'] == 'ctl':
            continue
        E = np.asarray(r['est']).reshape(4, 4)
        Tg = P[sname][int(r['frame'])]
        te[k] = float(np.linalg.norm(E[:3, 3] - Tg[:3, 3]))
        re[k] = rot_deg(E[:3, :3].T @ Tg[:3, :3])
    return te, re


def cell(var, sname, P):
    """TP / FP / W among the own queries, control answers, time, memory, pose errors of the TPs, candidate counts."""
    import sensitivity as SE
    out = dict(var=var, set=sname)
    for part in ('own', 'ctl'):
        rows = load_rows('res', var, sname, part)
        z = views_npz(var, sname, part)
        if rows is None or z is None:
            return None
        if var == 'pick_a':
            st = stats_from(view_stats_pick_a(z))
        else:
            st = SE.statistics(z)
        d = SE.decide(rows, st)
        acc = d['acc']
        te, re = errors(rows, P, sname)
        tp = acc & (te <= 2.0) & (re <= 5.0)
        nc = np.array([_no_competitor(r) for r in rows])      # C13: pick without another place among the 5
        out[f'{part}_nocomp'] = dict(rows=int(nc.sum()), answered=int((nc & acc).sum()), tp=int((nc & tp).sum()),
                                     w=int((nc & acc & (te > 15.0)).sum()))
        if part == 'own':
            out.update(tp=int(tp.sum()), fp=int((acc & ~tp).sum()), w=int((acc & (te > 15.0)).sum()),
                       te_med=float(np.median(te[tp])) if tp.any() else None,
                       te_p90=float(np.percentile(te[tp], 90)) if tp.any() else None,
                       re_med=float(np.median(re[tp])) if tp.any() else None,
                       re_p90=float(np.percentile(re[tp], 90)) if tp.any() else None,
                       n_lm_lt8=int(sum(r['n_lm'] < 8 for r in rows)),
                       cand_med=float(np.median([r.get('candidates', 0) for r in rows])),
                       cand_max=int(max(r.get('candidates', 0) for r in rows)),
                       cand_gt4e6=int(sum(r.get('candidates', 0) > 4_000_000 for r in rows)),
                       cand_gt2e6=int(sum(r.get('candidates', 0) > 2_000_000 for r in rows)),
                       ms_med=1e3 * float(np.median([r['s_wall'] for r in rows])),
                       backend_ms_med=1e3 * float(np.median([r['backend_s'] for r in rows])),
                       theta=st['theta'], delta=st['delta'], views=st['views'],
                       tp_frames=[int(r['frame']) for r, x in zip(rows, tp) if x],
                       acc_frames=[int(r['frame']) for r, x in zip(rows, acc) if x],
                       w_list=[dict(frame=int(r['frame']), te=float(te[k]), re=float(re[k]), S=float(d['S'][k]),
                                    G=float(d['G'][k]), F=float(d['F'][k])) for k, r in enumerate(rows)
                               if acc[k] and te[k] > 15.0])
            info = load_info('res', var, sname, 'own')
            if info:
                out.update(map_gpu_bytes=info.get('map_gpu_bytes'), map_triples=info.get('map_triples'),
                           peak_gpu_bytes=info.get('peak_gpu_bytes'), views_s=info.get('views_s'))
            tinfo = load_rows('time', var, sname, 'own')
            if tinfo:
                out['time_ms_med'] = 1e3 * float(np.median([r['s_wall'] for r in tinfo]))
                out['time_backend_ms_med'] = 1e3 * float(np.median([r['backend_s'] for r in tinfo]))
                ti = load_info('time', var, sname, 'own')
                out['time_map_gpu_bytes'] = ti.get('map_gpu_bytes') if ti else None
        else:
            out['control_answers'] = int(acc.sum())
            out['controls'] = len(rows)
    return out


def check_default():
    """The default run against the stored rows of the sensitivity study (pick, s, g, pose; every view)."""
    import sensitivity as SE
    res = {}
    for sname in ('nclt', 'mulran'):
        for part in ('own', 'ctl'):
            a = load_rows('res', 'default', sname, part)
            b = SE.load_rows('default', 'default', sname, part)
            if a is None or b is None:
                continue
            bf = {int(r['frame']): r for r in b}
            same = dict(n=len(a), pick=0, score=0, margin=0, obj=0, pose=0)
            for r in a:
                q = bf[int(r['frame'])]
                same['pick'] += int(r['lm_pick'] == q['lm_pick'])
                same['score'] += int(r['lm_score'] == q['lm_score'])
                same['margin'] += int(r['lm_margin'] == q['lm_margin'])
                same['obj'] += int(r['lm_obj'] == q['lm_obj'])
                same['pose'] += int(r['est'] == q['est'])
            z1 = np.load(vdir('views', 'default') / f'{sname}_{part}.npz')
            z0 = np.load(SE.vdir('views', 'default', 'default') / f'{sname}_{part}.npz')
            same['views_equal'] = all(np.array_equal(z0[k], z1[k], equal_nan=True) for k in z0.files)
            res[f'{sname}/{part}'] = same
    return res


def cmd_table(a):
    import tilt_test as TT
    P = {s: TT.dataset(s).poses(TT.SETS[s]['seq']) for s in ('nclt', 'mulran')}
    res = dict(check=check_default(), cells=[])
    print(json.dumps(res['check'], indent=1), flush=True)
    for var in VARIANTS:
        for s in ('nclt', 'mulran'):
            c = cell(var, s, P)
            if c is not None:
                res['cells'].append(c)
    res['no_competitor'] = no_competitor()
    sfx = f'_{STAGE}' if STAGE else ''
    (OUT / f'summary{sfx}.json').write_text(json.dumps(res, indent=1, default=float))
    md = tables(res)
    (OUT / f'table{sfx}.md').write_text(md)
    print(md)


def _no_competitor(r):
    if not r.get('lm_t') or r.get('lm_pick') is None:
        return False
    t = np.asarray(r['lm_t'], float)
    far = np.hypot(*(t[:, :2] - t[r['lm_pick'], :2]).T) > 5.0
    far[r['lm_pick']] = False
    return not far.any()


def no_competitor():
    """C13: answered default queries whose pick has no other place (> 5 m) among the 5 candidates (g = s)."""
    out = {}
    for s in ('nclt', 'mulran'):
        rows = load_rows('res', 'default', s, 'own') + load_rows('res', 'default', s, 'ctl')
        n = 0
        for r in rows:
            if r.get('lm_t') and r.get('lm_pick') is not None:
                t = np.asarray(r['lm_t'], float)
                far = np.hypot(*(t[:, :2] - t[r['lm_pick'], :2]).T) > 5.0
                far[r['lm_pick']] = False
                n += int(not far.any())
        out[s] = n
    return out


def tables(res):
    by = {(c['var'], c['set']): c for c in res['cells']}
    L = ['| Variant | rows | NCLT TP / FP / W | ctl | MulRan TP / FP / W | ctl | TP change NCLT / MulRan | '
         'ms NCLT / MulRan (shared run) | ms (timing run) | map GPU MB NCLT / MulRan | verdict |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    base = {s: by.get(('default', s)) for s in ('nclt', 'mulran')}
    if not all(base.values()):
        return 'default missing\n'
    names = list(VARIANTS)
    for var in names:
        n, m = by.get((var, 'nclt')), by.get((var, 'mulran'))
        if n is None and m is None:
            continue
        cols, eff = [], False
        for c, s in ((n, 'nclt'), (m, 'mulran')):
            if c is None:
                cols += ['not run', '-']
                continue
            cols += [f"{c['tp']} / {c['fp']} / {c['w']}", str(c['control_answers'])]
        ch = []
        for c, s in ((n, 'nclt'), (m, 'mulran')):
            if c is None:
                ch.append('-')
                continue
            r = 100 * (c['tp'] - base[s]['tp']) / base[s]['tp']
            ch.append(f'{r:+.1f} %')
            eff |= abs(r) > 2.0 or c['w'] != base[s]['w'] or c['control_answers'] != base[s]['control_answers']
        speed = VARIANTS.get(var, ([], '', '', 'answers'))[3] == 'speed'
        tm = []
        for c, s in ((n, 'nclt'), (m, 'mulran')):
            if c is not None and c.get('time_ms_med') is not None and base[s].get('time_ms_med'):
                tm.append(f"{c['time_ms_med']:.1f}")
                if speed and abs(c['time_ms_med'] / base[s]['time_ms_med'] - 1) > 0.10:
                    eff = True
            else:
                tm.append('-')
            if speed and c is not None and c.get('map_gpu_bytes') and base[s].get('map_gpu_bytes') and \
                    abs(c['map_gpu_bytes'] / base[s]['map_gpu_bytes'] - 1) > 0.10:
                eff = True
        mem = ' / '.join(f"{c['map_gpu_bytes'] / 2 ** 20:.0f}" if c and c.get('map_gpu_bytes') else '-' for c in (n, m))
        ms = ' / '.join(f"{c['ms_med']:.1f}" if c else '-' for c in (n, m))
        rows = VARIANTS[var][2]
        L.append(f"| {var} | {rows} | " + ' | '.join(cols) + f" | {ch[0]} / {ch[1]} | {ms} | {' / '.join(tm)} | {mem} | "
                 f"{'effect shown' if eff else 'no effect on this sample'} |")
    L += ['', '| Variant | NCLT TP pose error: median / 90 % (m, deg) | MulRan | candidates median / max, queries > 4e6 '
          '(NCLT; MulRan) | queries < 8 landmarks |', '|---|---|---|---|---|']
    for var in names:
        n, m = by.get((var, 'nclt')), by.get((var, 'mulran'))
        if n is None or m is None:
            continue
        pe = lambda c: (f"{c['te_med']:.3f} / {c['te_p90']:.3f} m, {c['re_med']:.2f} / {c['re_p90']:.2f} deg"  # noqa: E731
                        if c['te_med'] is not None else '-')
        L.append(f"| {var} | {pe(n)} | {pe(m)} | {n['cand_med']:.0f} / {n['cand_max']}, {n['cand_gt4e6']}; "
                 f"{m['cand_med']:.0f} / {m['cand_max']}, {m['cand_gt4e6']} | {n['n_lm_lt8']}; {m['n_lm_lt8']} |")
    L.append(f"\nC13 queries whose pick has no other place among the 5 (all rows): {res['no_competitor']}")
    for s in ('nclt', 'mulran'):
        c = by.get(('default', s))
        L.append(f"C13 {s}: own {c['own_nocomp']}, control {c['ctl_nocomp']}")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['mirror', 'run', 'time', 'jobs', 'table'])
    ap.add_argument('--var', default='default')
    ap.add_argument('--set', default='nclt', choices=['nclt', 'mulran'])
    a = ap.parse_args()
    if a.cmd == 'time':
        return cmd_run(a, timing=True)
    {'mirror': cmd_mirror, 'run': cmd_run, 'jobs': jobs_list, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
