"""Review experiment E7 (docs/proof/no_type.md): what the landmark type label adds to the final design.

The front-end gives every landmark a type label (tag 0 object, tag 1 corner). In the final design (single scan
`ours_uf`) the label enters (1) the map build (each type merged on its own), (2) the count check (a query landmark is
assigned only to a map landmark of the same type) and (3) the third test F (object-only count, tag 0). The key, the
lookup, the vote and the group count do not read it. Variant `one`: every landmark of the map and of the query gets
the label 0 before it reaches the engine (a wrapper on the extractor output; nothing under `src/` changes). The map is
built again from the relabelled keyframe landmarks, and the map-only step runs again on the new map, so that the
thresholds come from the changed map's own views. Variant `default`: the stored maps and map statistics.

Development data, the sample of the tilt test (docs/proof/tilt_test.md; 1,000 own queries per set, seed 20261226,
every control query; landmark cache, no scan read):

  no_type.py build --key K --variant default|one     map from the keyframe landmarks -> OUT/<variant>/m/<K>/map
                                                     (default: only the check against the stored map)
  no_type.py mapstep --key K --variant default|one   map-only step (mode f3) -> OUT/src/<variant>/<K>.npz
  no_type.py run --set S --kind own|ctl --variant V  queries -> OUT/res/<S>_<kind>_<V>.jsonl
  no_type.py table                                   decision, labels, check, tables -> OUT/summary.json

The ground truth is read only by `table` (labels) and by `build` (keyframe poses of the map, as every map build).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tilt_test as TT  # noqa: E402  (sample, sets, loaders; also puts scripts/lidar_benchmarks on the path)

OUT = Path('/media/leonard/T9/ellipse-recog/no_type')
SETS = TT.SETS
MAPS = {'lm_test2': 'nclt', 'control_kitti00_lm_test2': 'nclt', 'ours_u_Riverside01': 'mulran',
        'ours_u_DCC01': 'mulran'}
STATS = ('tuples', 'probes', 'candidates', 'fits', 'groups', 'members', 'count', 'votes')


def relabel(lm):
    """The same landmarks with one type label (0) for all."""
    from ellipse_recog.landmarks.base import Landmarks
    return Landmarks(lm.xyz, lm.saliency, lm.size, lm.features, lm.kind, lm.extract_s, np.zeros(len(lm), np.int8))


class OneType:
    """Wrapper on the method's cached extractor: its landmarks with one type label."""

    def __init__(self, ex):
        self.ex, self.extractor = ex, ex.extractor

    def path(self, uid):
        return self.ex.path(uid)

    def __call__(self, frame):
        return relabel(self.ex(frame))


def mapdir(variant, key):
    # three levels below OUT/<variant>: the engine cache goes to OUT/<variant>/demos/boreas/engine (ours_gpu rule)
    return OUT / variant / 'm' / key / 'map'


def map_wd(variant, key):
    import map_null as MN
    return MN.FIXED_MAPS[(MAPS[key], key)] if variant == 'default' else mapdir('one', key)


def method(data):
    import lc as L
    return L.unified('ours_uf', data)


def cmd_build(a):
    import data as Dm
    import lc as L
    import map_null as MN
    from ellipse_recog.api import MapFrame
    data = MAPS[a.key]
    dn, seq = MN.FIXED_SRC[(data, a.key)]
    D = Dm.dataset(dn)
    P = D.poses(seq)
    kf = Dm.keyframes(P, np.arange(D.n(seq)), 2.0)
    stored = MN.FIXED_MAPS[(data, a.key)]
    K = np.load(stored / 'landmarks.npz')['keyframes']
    if len(K) != len(kf) or not np.allclose(P[kf], K, atol=1e-6):
        raise ValueError(f'keyframes of {stored} are not the 2 m keyframes of {seq}')
    wd = mapdir('default_check' if a.variant == 'default' else 'one', a.key)
    if (wd / '.built').exists():
        print(wd, 'exists')
        return
    lcm = method(data)
    ex = lcm.m.extract
    miss = [int(i) for i in kf if not ex.path(D.uid(seq, int(i))).exists()]
    if miss:                                   # every keyframe must come from the landmark cache (nothing written)
        raise RuntimeError(f'{len(miss)} map keyframes without landmark cache')
    lcm.m.extract = ex if a.variant == 'default' else OneType(ex)

    def frames():
        for i in kf:
            yield MapFrame(L._frame(D.uid(seq, int(i)), TT.EMPTY), P[i])
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lcm.m.build_map(frames(), wd)
    info = dict(key=a.key, variant=a.variant, keyframes=len(kf), build_s=time.perf_counter() - t0)
    z = np.load(wd / 'landmarks.npz')
    info.update(landmarks=len(z['xyz']), tags=np.unique(z['tag'], return_counts=True)[1].tolist() if 'tag' in z.files
                else None)
    if a.variant == 'default':                 # check: the same build path gives the stored map
        s = np.load(stored / 'landmarks.npz')
        eq = {}
        for f in s.files:
            if f == 'kind':
                eq[f] = str(s[f]) == str(z[f])
            else:
                eq[f] = bool(f in z.files and s[f].shape == z[f].shape and np.array_equal(s[f], z[f]))
        si, zi = np.load(stored / 'index.npz'), np.load(wd / 'index.npz')
        eq['index'] = all(np.array_equal(si[f], zi[f]) for f in si.files)
        info['equal_to_stored'] = eq
    print(json.dumps(info), flush=True)
    (wd.parent / 'build.json').write_text(json.dumps(info, indent=1))
    if a.variant == 'default':                 # only the check is kept
        for f in wd.iterdir():
            f.unlink()
        wd.rmdir()
    else:
        (wd / '.built').write_text('ok')


def src_file(variant, key):
    return OUT / 'src' / variant / f'{key}.npz'


def cmd_mapstep(a):
    import map_null as MN
    out = src_file(a.variant, a.key)
    if out.exists():
        print(out, 'exists')
        return
    wd = map_wd(a.variant, a.key)
    lcm = method(MAPS[a.key])
    lcm.m.lmrule['top'] = 50                   # as map_null.cmd_accstep
    t0 = time.perf_counter()
    lcm.load(wd)
    tmp = out.with_name(out.stem + '.tmp.npz')
    nrun, dt = MN.run_views(lcm.m, wd, tmp, tag='f3')
    tmp.replace(out)
    print(f'mapstep {a.variant} {a.key}: {nrun} views in {dt:.1f} s (load {time.perf_counter() - t0 - dt:.1f} s)',
          flush=True)


def cmd_run(a):
    import lc as L
    S = SETS[a.set]
    seq, data = S['seq'], S['data']
    key = S['own'] if a.kind == 'own' else S['ctl']
    sm = TT.sample()[a.set]
    qs = sm['own'] if a.kind == 'own' else sm['ctl']
    out = OUT / 'res' / f'{a.set}_{a.kind}_{a.variant}.jsonl'
    if out.exists():
        print(out, 'exists')
        return
    D = TT.dataset(a.set)
    lcm = method(data)
    lcm.load(map_wd(a.variant, key))
    mm = lcm.m
    ex = mm.extract
    rows = []
    t0 = time.perf_counter()
    for n, (i, _) in enumerate(qs):
        i = int(i)
        uid = D.uid(seq, i)
        t1 = time.perf_counter()
        lm = ex(L._frame(uid, TT.EMPTY if ex.path(uid).exists() else D.scan(seq, i)))
        if a.variant == 'one':
            lm = relabel(lm)
        mm.extract = lambda frame: lm
        try:
            est = mm.localize(L._frame(uid, TT.EMPTY), None)
        finally:
            mm.extract = ex
        d = est.debug
        st = {k: int(v) for k, v in re.findall(r'(\w+)=(-?\d+)\b', d.get('text', '')) if k in STATS}
        T = est.T_map_lidar
        rows.append(dict(set=a.set, kind=a.kind, variant=a.variant, seq=seq, frame=i, n_lm=len(lm),
                         n_corner=int(np.count_nonzero(np.asarray(lm.tag) == 1)),
                         lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                         lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                         lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None,
                         lm_obj=np.asarray(d['lm_obj']).tolist() if 'lm_obj' in d else None,
                         est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                         stats=st, backend_s=est.timing.get('backend_s'), s_wall=time.perf_counter() - t1))
        if n % 200 == 0:
            print(out.name, n, 'of', len(qs), f'{time.perf_counter() - t0:.0f} s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    tmp.replace(out)
    print(out.name, 'done', len(rows), f'{time.perf_counter() - t0:.0f} s', f'load {os.getloadavg()}', flush=True)


# ---- tables (evaluation: reads the ground truth) ----------------------------------------------------------------------
def map_stats(variant, key):
    import ellipse_recog.core.map_statistics as MS
    z = np.load(src_file(variant, key))
    r = MS.view_statistics(z)
    ok = np.isfinite(r['best'])
    r = {c: v[ok] for c, v in r.items()}
    tb, tl, to = MS.tail_model(r['best']), MS.tail_model(r['lead']), MS.object_tail(r)
    return dict(views=int(len(r['best'])), tb=tb, tl=tl, to=to,
                s_level=float(MS.level(tb)), g_level=float(MS.level(tl)), o_level=float(MS.level(to)),
                u_best=tb['u'], sigma_best=tb['sigma'], m_best=tb['m'], u_lead=tl['u'], sigma_lead=tl['sigma'],
                m_lead=tl['m'])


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
    for k in STATS:
        d[k] = [st.get(k, np.nan) if isinstance(st, dict) else np.nan for st in d['stats']]
    return d


def decide(d, ms):
    import ellipse_recog.core.map_statistics as MS
    d = d.reset_index(drop=True)
    S, G, O, F = (np.zeros(len(d)) for _ in range(4))
    acc = np.zeros(len(d), bool)
    for (sname, kind, var), g in d.groupby(['set', 'kind', 'variant']):
        key = SETS[sname]['own'] if kind == 'own' else SETS[sname]['ctl']
        m = ms[(var, key)]
        ii = g.index.to_numpy()
        est = g['est'].notna().to_numpy()
        o = np.array([MS.pick_value(v, p) for v, p in zip(g['lm_obj'], g['lm_pick'])])
        o = np.where(est, o, 0.0)
        s_, g_, o_, f_, _, ok = MS.decide_f(g['s'].to_numpy(float), g['g'].to_numpy(float), o, m['tb'], m['tl'], m['to'])
        if m['views'] < MS.MIN_VIEWS:
            ok[:] = False
        S[ii], G[ii], O[ii], F[ii], acc[ii] = s_, g_, o_, f_, ok & est
    d['S'], d['G'], d['O'], d['F'], d['acc'] = S, G, O, F, acc
    d['acc2'] = d['est'].notna() & (d['S'] >= 3) & (d['G'] >= 3)
    return d


def label(d):
    from lc_eval import rot_deg
    P = {s: TT.dataset(s).poses(SETS[s]['seq']) for s in SETS}
    te, re_, lab = [], [], []
    for r in d.itertuples():
        if r.est is None:
            te.append(np.inf), re_.append(np.inf)
        else:
            E = np.asarray(r.est).reshape(4, 4)
            Tg = P[r.set][int(r.frame)]
            te.append(float(np.linalg.norm(E[:3, 3] - Tg[:3, 3])))
            re_.append(rot_deg(E[:3, :3].T @ Tg[:3, :3]))
        if not r.acc:
            lab.append('refused')
        elif r.kind == 'ctl':
            lab.append('control')
        elif te[-1] <= 2.0 and re_[-1] <= 5.0:
            lab.append('found')
        elif te[-1] <= 15.0:
            lab.append('near')
        else:
            lab.append('wrong')
    d['te'], d['re'], d['lab'] = te, re_, lab
    return d


def check(d, ms):
    """Default rows against the stored rows (pick, s, g, pose), the stored development S, G and two-test decision
    (fp_audit dev.pkl), the tilt test's three-test decision at 0 deg (rows.pkl, single scan, landmark form); the
    map-only files of the default maps against the stored ones (mode f3)."""
    import pandas as pd
    import map_null as MN
    out = {}
    dev = pd.read_pickle(TT.LB.parents[0] / 'fp_audit' / 'dev.pkl')
    devset = {'nclt': 'dev_nclt', 'mulran': 'dev_mulran_xs'}
    tilt = pd.read_pickle(TT.OUT / 'rows.pkl')
    tilt = tilt[(tilt['row'] == 'single') & (tilt['form'] == 'lm') & (tilt['tilt'] == 0)]
    for (sname, kind), g in d[d['variant'] == 'default'].groupby(['set', 'kind']):
        st = {int(r['frame']): r for r in TT.stored(sname, 'single', kind)}
        same_pick, ds, dg, dT = 0, 0.0, 0.0, 0.0
        for r in g.itertuples():
            q = st[int(r.frame)]
            same_pick += int(q.get('lm_pick') == r.lm_pick)
            s0 = -np.inf if not isinstance(q.get('lm_score'), list) else float(q['lm_score'][int(q['lm_pick'])])
            g0 = -np.inf if q.get('lm_margin') is None else float(q['lm_margin'])
            ds = max(ds, 0.0 if s0 == r.s else abs(s0 - r.s))
            dg = max(dg, 0.0 if g0 == r.g else abs(g0 - r.g))
            e0, e1 = q.get('est'), r.est
            if (e0 is None) != (e1 is None):
                dT = np.inf
            elif e0 is not None:
                dT = max(dT, float(np.max(np.abs(np.asarray(e0) - np.asarray(e1)))))
        v = dev[(dev['set'] == devset[sname]) & (dev['row'] == 'ours_uf') & (dev['seq'] == SETS[sname]['seq'])
                & (dev['own'] == (kind == 'own'))].set_index('frame')
        gg = g.set_index('frame')
        com = gg.index.intersection(v.index)
        fin = lambda x: np.where(np.isfinite(x), x, 0.0)  # noqa: E731
        dS = float(np.max(np.abs(fin(v.loc[com, 'S'].to_numpy(float)) - fin(gg.loc[com, 'S'].to_numpy(float)))))
        dG = float(np.max(np.abs(fin(v.loc[com, 'G'].to_numpy(float)) - fin(gg.loc[com, 'G'].to_numpy(float)))))
        acc2 = int((v.loc[com, 'acc'].to_numpy(bool) == gg.loc[com, 'acc2'].to_numpy(bool)).sum())
        tt = tilt[(tilt['set'] == sname) & (tilt['kind'] == kind)].drop_duplicates('frame').set_index('frame')
        ct = gg.index.intersection(tt.index)
        two_only = bool(tt['two_only'].any())
        a3 = int((tt.loc[ct, 'acc'].to_numpy(bool) == gg.loc[ct, 'acc2' if two_only else 'acc'].to_numpy(bool)).sum())
        out[f'{sname}/{kind}'] = dict(queries=len(g), same_pick=same_pick, max_ds=ds, max_dg=dg, max_dpose=dT,
                                      dev_rows=len(com), max_dS=dS, max_dG=dG, two_test_decision_equal=acc2,
                                      tilt_rows=len(ct), tilt_decision_equal=a3, tilt_two_only=two_only)
    MN.set_mode('f3')
    for key in MAPS:
        f = MN.src(MAPS[key], key)
        mine = src_file('default', key)
        if f is None or not mine.exists():
            out[f'mapstep/{key}'] = 'no stored map-only file (f3)' if f is None else 'not run'
            continue
        a, b = np.load(f), np.load(mine)
        out[f'mapstep/{key}'] = {c: bool(np.array_equal(a[c], b[c], equal_nan=True)) for c in a.files}
    MN.set_mode('')
    for p in sorted((OUT / 'default_check' / 'm').glob('*/build.json')):
        out[f'build/{p.parent.name}'] = json.loads(p.read_text())['equal_to_stored']
    return out


def cmd_table(a):
    import pandas as pd
    ms = {(v, k): map_stats(v, k) for v in ('default', 'one') for k in MAPS if src_file(v, k).exists()}
    d = label(decide(load_res(), ms))
    d.drop(columns=['stats']).to_pickle(OUT / 'rows.pkl')
    res = dict(check=check(d, ms), maps={}, tables=[], wrong=[], control_answers=[])
    for (v, k), m in ms.items():
        info = {}
        bj = mapdir('one', k).parent / 'build.json'
        if v == 'one' and bj.exists():
            info = json.loads(bj.read_text())
        elif v == 'default':
            from ellipse_recog.landmarks.map import LandmarkMap
            z = LandmarkMap.load(map_wd('default', k) / 'landmarks.npz')
            info = dict(landmarks=len(z.xyz), tags=np.unique(z.tag, return_counts=True)[1].tolist())
        res['maps'][f'{v}/{k}'] = {**{c: x for c, x in m.items() if c not in ('tb', 'tl', 'to')}, **info}
    for (sname, var), g in d.groupby(['set', 'variant']):
        o, c = g[g['kind'] == 'own'], g[g['kind'] == 'ctl']
        fo = o[o['lab'] == 'found']
        ans = g[g['acc']]
        res['tables'].append(dict(
            set=sname, variant=var, own=len(o), found=int((o['lab'] == 'found').sum()),
            near=int((o['lab'] == 'near').sum()), wrong=int((o['lab'] == 'wrong').sum()),
            refused=int((o['lab'] == 'refused').sum()), controls=len(c), control_answers=int((c['lab'] == 'control').sum()),
            found_two_tests=int((o['acc2'] & (o['te'] <= 2) & (o['re'] <= 5)).sum()),
            wrong_two_tests=int((o['acc2'] & (o['te'] > 15)).sum()), control_two_tests=int(c['acc2'].sum()),
            refused_by_f=int((g['acc2'] & ~g['acc']).sum()),
            median_S_found=float(fo['S'].median()) if len(fo) else None,
            median_G_found=float(fo['G'].median()) if len(fo) else None,
            max_S_ctl=float(c['S'].max()), max_G_ctl=float(c['G'].max()),
            max_min_SG_ctl=float(np.minimum(c['S'], c['G']).max()),
            median_lm=float(g['n_lm'].median()), median_corner_share=float((g['n_corner'] / g['n_lm']).median()),
            **{f'median_{k}': float(g[k].median()) for k in ('probes', 'candidates', 'members')},
            median_backend_ms=1e3 * float(g['backend_s'].median()), median_wall_ms=1e3 * float(g['s_wall'].median()),
            n_answers=len(ans)))
        for r in g[(g['lab'] == 'wrong') | (g['lab'] == 'control')].itertuples():
            res['wrong' if r.lab == 'wrong' else 'control_answers'].append(
                dict(set=sname, variant=var, frame=int(r.frame), te=r.te, re=r.re, S=r.S, G=r.G, F=r.F))
    # query by query: default against one (own queries)
    trans = {}
    for sname in SETS:
        o = d[(d['set'] == sname) & (d['kind'] == 'own')].pivot(index='frame', columns='variant', values='lab')
        if {'default', 'one'} <= set(o.columns):
            trans[sname] = {f'{a}->{b}': int(n) for (a, b), n in o.groupby(['default', 'one']).size().items()}
    res['transitions'] = trans
    print(pd.DataFrame(res['tables']).T.to_string(), flush=True)
    print(json.dumps({k: v for k, v in res.items() if k != 'tables'}, indent=1, default=float), flush=True)
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'mapstep', 'run', 'table'])
    ap.add_argument('--key', choices=list(MAPS))
    ap.add_argument('--set', default='nclt', choices=list(SETS))
    ap.add_argument('--kind', default='own', choices=['own', 'ctl'])
    ap.add_argument('--variant', default='one', choices=['default', 'one'])
    a = ap.parse_args()
    {'build': cmd_build, 'mapstep': cmd_mapstep, 'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
