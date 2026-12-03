"""Landmark-map decision rules as engine options (``lmrule`` of ours_gpu; docs/runtime_cuda.md): equality with the
offline frozen rows 2-10 on the tuning set (docs/spires_tls_bench.md sections 20.5, 21.3). Tuning only; no locked site,
no validation sequence, no Bodleian data.

  lookalike                      write the map-only look-alike statistics (configs/spires/lmrules.toml) as
                                 lookalike.json into the map folders of variants B, C, D
  ref                            offline reference: the frozen rows from the stored offsets of rounds 10-11
                                 (e2e/dense/r10_*.pkl, r11_*.pkl) with the frozen values, per query and form
  run --rows r3_C,r6_C,r9_C      the engine with the option, all tuning queries, forms B, Bc, Bc2; compare
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_dense as D  # noqa: E402
import tls_llr as LL  # noqa: E402
import tls_lmrules as LR  # noqa: E402

E, B = D.E, D.B
CONF = HERE.parents[1] / 'configs' / 'spires' / 'lmrules.toml'
OUT = B.OUT / 'runtime' / 'lmrules'
SPEC = {'B': 'topview@r03#96', 'C': 'objects+topview@r03', 'D': 'objects+topview@r03#64'}
FORMS = ('B', 'Bc', 'Bc2')
TYPE_ID = {'objects': 0, 'corners': 1}           # offline type index (tls_llr.types_of)


def conf() -> dict:
    return tomllib.loads(CONF.read_text())


def cmd_lookalike(a):
    import cand_cover as CC
    look = conf()['lookalike']
    for var, spec in SPEC.items():
        CC.register(spec)
        for site, st in look.items():
            wd = CC.build_map(spec, site, 'v5sub')
            (wd / 'lookalike.json').write_text(json.dumps(dict(
                source='docs/spires_tls_bench.md section 21.1 (map-only, strongest look-alike per view)',
                types={k: dict(sigma=v['sigma'], p_d=v['p_d']) for k, v in st.items()}), indent=1))
            print(wd / 'lookalike.json', flush=True)


# ---- offline reference ----------------------------------------------------------------------------------------------
def _stats_offline(lmrule: dict) -> dict:
    """The row's statistics keyed by the offline type index (0 objects, 1 corners)."""
    return {TYPE_ID[k]: dict(sigma=v['sigma'], p_d=v['p_d']) for k, v in lmrule['stats'].items()}


def cmd_ref(a):
    import tls_lookalike as LK
    from ellipse_recog.core.decision import log10_nfa
    rows = conf()['rows']
    look = {s: {TYPE_ID[k]: v for k, v in st.items()} for s, st in conf()['lookalike'].items()}
    out = []
    for var in ('B', 'C', 'D'):
        spec, groups, grow, suf = LR.VARIANTS[var]
        Ls = LR.lists(var).set_index(['form', 'uid'])
        S = pd.read_pickle(D.DENSE / f'r10_{var}.pkl').set_index(['form', 'uid', 'i'])
        P = pd.read_pickle(D.DENSE / f'r11_{var}.pkl')
        Hs = {}
        for form in FORMS:
            Hd = pd.read_pickle(D.DENSE / f"{D.stem('tune', spec, groups)}_{form}_hyps{'_grow' if grow else ''}{suf}.pkl")
            for h in Hd.to_dict('records'):
                if isinstance(h.get('t'), np.ndarray):
                    Hs[(form, h['uid'])] = (float(h['bound'][0]) - log10_nfa(int(h['count'][0]), int(h['n']),
                                                                             float(h['p'][0]), 1)) * np.log(10)
        cells = {}
        if grow:
            Q = E.queries('tune')
            QI = Q.set_index('uid')
            odo = {s: B.odometry(s) for s in Q['sequence'].unique()}
            hz = E._horizon_grow(Q, B.views_items('tune'), 60.0, 10.0)
            cache = {}
            for r in P:
                if r['uid'] not in cells:
                    q = Ls.loc[(r['form'], r['uid'])].to_dict()
                    q['uid'] = r['uid']
                    x, _ = LR._query(spec, True, q, cache, odo, hz, QI)
                    c = np.floor(x / LL.CELL).astype(np.int64)
                    cells[r['uid']] = (c[:, 0] * 100003 + c[:, 1]) * 100003 + c[:, 2]
        names = [k for k, v in rows.items() if v['variant'] == var]
        for r in P:
            q = Ls.loc[(r['form'], r['uid'])]
            t, k = q['t'], min(5, q['k'])
            for name in names:
                o = rows[name]['lmrule']
                rule = o['rule']
                if rule == 'test2':
                    s = np.array([S.loc[(r['form'], r['uid'], i), 'c03'] - S.loc[(r['form'], r['uid'], i), 'ch03']
                                  for i in range(k)])
                    i = 0 if o.get('pick', 'b') == 'a' else int(np.argmax(s))
                    far = np.hypot(*(t[:k, :2] - t[i, :2]).T) > 5.0
                    far[i] = False
                    M = s[i] - (s[far].max() if far.any() else 0.0)
                    acc = s[i] >= o['theta'] and M >= o['margin']
                else:
                    st = _stats_offline(o)
                    cl = cells.get(r['uid']) if o.get('cells') else None
                    if rule == 'llr':
                        two = any(v.get('two_d') for v in o['stats'].values())
                        Sv = np.array([LL.score(h, r['ty'], st, None, two, cl) for h in r['hyp']])
                    else:
                        Sv = np.array([LK.score_ll(h, r['ty'], st, look[q['map_site']], cl) for h in r['hyp']])
                    i, M = LL.decide(Sv, t, o['pick'], Hs[(r['form'], r['uid'])])
                    acc = M >= np.log((1 - o['eps']) / o['eps'])
                lab = (q['lab'][i] if r['form'] == 'B' else 'control') if acc else None
                out.append(dict(row=name, var=var, form=r['form'], uid=r['uid'], pick=i if acc else None, margin=float(M),
                                lab=lab))
    d = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_pickle(OUT / 'ref.pkl')
    print(tally(d))


def tally(d: pd.DataFrame) -> str:
    lines = ['| row | found / near / wrong | control |', '|---|---|---|']
    for row, g in d.groupby('row', sort=False):
        c = g['lab'].value_counts()
        lines.append(f"| {row} | {c.get('true', 0)} / {c.get('near', 0)} / {c.get('wrong', 0)} | {c.get('control', 0)} |")
    return '\n'.join(lines)


# ---- engine run -------------------------------------------------------------------------------------------------
def cmd_run(a):
    import torch
    import cand_cover as CC
    from ellipse_recog.api import make_method
    from ellipse_recog.geometry import pose_errors
    from spires_e2e import _frame
    rows_c = conf()['rows']
    cfg = tomllib.loads(E.CONFIG.read_text())['methods'][E.TRI]
    Q = E.queries('tune')
    T = B.truth()
    ref = pd.read_pickle(OUT / 'ref.pkl').set_index(['row', 'form', 'uid'])
    res_all = []
    for name in a.rows.split(','):
        var = rows_c[name]['variant']
        spec = SPEC[var]
        grow = var == 'D'
        CC.register(spec)
        Ls = LR.lists(var).set_index(['form', 'uid'])
        odo = {s: B.odometry(s) for s in Q['sequence'].unique()} if grow else {}
        hz = E._horizon_grow(Q, B.views_items('tune'), 60.0, 10.0) if grow else {}
        cache = {}

        def raw(uid):
            if uid not in cache:
                cache[uid] = CC.lm_raw(spec, 'sub', uid)
            return cache[uid]
        p0 = E._deep_merge(cfg, {'engine': {'groups': 50}, 'lmrule': rows_c[name]['lmrule'],
                                 **({'member_cap': a.member_cap} if a.member_cap else {})})
        for form in FORMS:
            for site, g in Q.groupby('site'):
                ms = D.map_site(site, form)
                p = dict(p0)
                m = make_method(p.pop('method'), p)
                m.load_map(CC.build_map(spec, ms, 'v5sub'))
                provider = {}
                m.extract = lambda frame: provider[frame.uid]
                for r in g.itertuples():
                    Rq = B.level_rotation(np.load(B.OUT / 'chain' / f'{r.uid}.npz')['up'])
                    pts = [raw(r.uid)]
                    if grow:
                        Tq = odo[r.sequence]['T'][int(r.scan)]
                        for vu, vs in hz[r.uid][1]:
                            Tqv = np.linalg.inv(Tq) @ odo[r.sequence]['T'][vs]
                            x, s_, sz, tg = raw(vu)
                            pts.append((x @ Tqv[:3, :3].T + Tqv[:3, 3], s_, sz, tg))
                    cat = [np.concatenate([p_[i] for p_ in pts]) for i in range(4)]
                    cat[0] = cat[0] @ Rq.T
                    provider[r.uid] = CC.to_landmarks(spec, *cat)
                    ends = np.cumsum([len(p_[0]) for p_ in pts])
                    views = [(int(e - len(p_[0])), int(e)) for p_, e in zip(pts, ends) if len(p_[0])]
                    m.query_views = views if len(views) > 1 else None
                    t0 = time.perf_counter()
                    est = m.localize(_frame(r.uid), None)
                    dt = time.perf_counter() - t0
                    m.query_views = None
                    dbg = est.debug
                    acc = est.T_map_lidar is not None
                    pick = int(dbg['lm_pick']) if acc else None
                    lab = None
                    if acc:
                        if form == 'B':
                            L4 = np.eye(4)
                            L4[:3, :3] = Rq
                            te, re = pose_errors(np.asarray(est.T_map_lidar) @ L4, T[r.uid])
                            lab = 'true' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'
                        else:
                            lab = 'control'
                    q = Ls.loc[(form, r.uid)] if (form, r.uid) in Ls.index else None
                    same_list = bool(q is not None and 'lm_t' in dbg and q['k'] and
                                     np.array_equal(np.asarray(dbg['lm_t']), q['t'][:len(dbg['lm_t'])]))
                    rf = ref.loc[(name, form, r.uid)] if (name, form, r.uid) in ref.index else None
                    res_all.append(dict(row=name, var=var, form=form, uid=r.uid, pick=pick, lab=lab,
                                        margin=float(dbg['lm_margin']) if 'lm_margin' in dbg else np.nan,
                                        same_list=same_list, ref_pick=None if rf is None else rf['pick'],
                                        ref_lab=None if rf is None else rf['lab'],
                                        ref_margin=np.nan if rf is None else rf['margin'],
                                        n=len(provider[r.uid]), t_backend=est.timing.get('backend_s'),
                                        t_lm=est.timing.get('lmrule_s'), t_wall=dt))
                del m
                gc.collect()
                torch.cuda.empty_cache()
        d = pd.DataFrame([x for x in res_all if x['row'] == name])
        d.to_pickle(OUT / f"run_{name}{f'_mc{a.member_cap}' if a.member_cap else ''}.pkl")
        print(summary(d), flush=True)


def _eq(a, b):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return b is None or (isinstance(b, float) and np.isnan(b))
    return a == b


def summary(d: pd.DataFrame) -> str:
    name = d['row'].iloc[0]
    c, rc = d['lab'].value_counts(), d['ref_lab'].value_counts()
    same = [(_eq(x, y) and _eq(u, v)) for x, y, u, v in zip(d['pick'], d['ref_pick'], d['lab'], d['ref_lab'])]
    diff = d[~np.array(same)]
    dm = (d['margin'] - d['ref_margin']).abs()
    return (f"{name}: engine {c.get('true', 0)} / {c.get('near', 0)} / {c.get('wrong', 0)}, control {c.get('control', 0)}; "
            f"offline {rc.get('true', 0)} / {rc.get('near', 0)} / {rc.get('wrong', 0)}, control {rc.get('control', 0)}; "
            f"same decision {sum(same)} of {len(d)}; top-5 list equal {int(d['same_list'].sum())}; margin |diff| "
            f"median {dm.median():.2e} max {dm.max():.2e}; rule time median {1e3 * d['t_lm'].median():.2f} ms, engine "
            f"{1e3 * d['t_backend'].median():.2f} ms; different: " +
            '; '.join(f"{r.form} {r.uid} pick {r.pick}/{r.ref_pick} {r.lab}/{r.ref_lab} M {r.margin:.3f}/{r.ref_margin:.3f}"
                      for r in diff.head(12).itertuples()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['lookalike', 'ref', 'run'])
    ap.add_argument('--rows', default='r3_C')
    ap.add_argument('--member-cap', type=int, default=0)
    a = ap.parse_args()
    {'lookalike': cmd_lookalike, 'ref': cmd_ref, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
