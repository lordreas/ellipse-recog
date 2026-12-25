"""Recount for docs/proof/recall_review.md: the numbers of docs/recall_study.md (branch exp/recall, commit 49aad917)
from the stored rows. Nothing is imported from scripts/recall or from src: the rule (first 5 hypotheses, pick, lead,
object count, tail model, Fisher combination, window exclusion) is written again. No query and no map-only step runs.

Inputs: /media/leonard/T9/ellipse-recog/recall/rows/{base,acc}, views/{base,accv} (written by scripts/recall/rec.py),
data/work/demos/fp_audit/obj (views of the block maps, accumulated views of the Road Trip maps),
data/work/demos/fp_audit/dev.pkl and boreas_rt_full/runs_acc (stored rows of the audit, for the cross-check).
Output: text on stdout, data/work/demos/proof/recall/recount.json and rows.pkl.

  recall_recount.py build      evaluate every stored row (single scan and accumulated) -> rows.pkl
  recall_recount.py report     all tables from rows.pkl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/home/leonard/git/ellipse-recog')
BIG = Path('/media/leonard/T9/ellipse-recog/recall')
OBJ = ROOT / 'data' / 'work' / 'demos' / 'fp_audit' / 'obj'
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'recall'
RT_ACC = Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full/runs_acc')
KITTI_CONTROL = {'07': '09', '09': '07', '13': '15', '15': '16', '16': '18', '18': '13', '03': '04', '04': '10',
                 '10': '03'}                       # scripts/lidar_benchmarks/data.py, Kitti.CONTROL (development part)
SINGLE_VIEWS = {('mxs', 'Riverside03_own'): 'ours_u_Riverside01', ('mxs', 'Riverside03_control'): 'ours_u_DCC01',
                ('nclt', 'own'): 'ours_u_2012-01-15', ('nclt', 'control'): 'ours_u_control_kitti00',
                ('rt_short', 'short'): 'rt_short_map', ('rt_glen', 'glen'): 'rt_glen_map'}
ACC_VIEWS = {('mxs', 'Riverside03_own'): 'ours_u_Riverside01', ('mxs', 'Riverside03_control'): 'ours_u_DCC01',
             ('nclt', 'own'): 'lm_test2', ('nclt', 'control'): 'control_kitti00_lm_test2',
             ('rt_short', 'short'): 'rt_short_map', ('rt_glen', 'glen'): 'rt_glen_map'}
NAME = {'lc_kitti': 'KITTI loop closure (dev)', 'lc_mulran': 'MulRan loop closure Riverside03',
        'mxs': 'MulRan Riverside03 -> 01', 'nclt': 'NCLT 05-26, 08-20', 'rt_glen': 'Road Trip city route (4 dev)',
        'rt_short': 'Road Trip short road'}
RERUN = ('mxs', 'nclt', 'rt_glen', 'rt_short')


# ---- the rule, written again ------------------------------------------------------------------------------------
def tail(v, q=0.9):
    v = np.sort(np.asarray(v, float)[np.isfinite(v)])
    u = float(np.quantile(v, q))
    ex = v[v > u] - u
    return dict(u=u, sigma=max(float(ex.mean()) if len(ex) else 1.0, 0.25), m=max(len(ex), 1), q=q, v=v)


def tp(x, t):
    x = np.asarray(x, float)
    V = len(t['v'])
    rank = (V - np.searchsorted(t['v'], x, 'left') + 1) / (V + 1)
    with np.errstate(all='ignore'):
        lom = (1 - t['q']) * (1 + (x - t['u']) / (t['m'] * t['sigma'])) ** (-t['m'])
    return np.where(np.isfinite(x), np.where(x > t['u'], lom, rank), 1.0)


def nl(x, t):
    return -np.log10(tp(x, t))


def fisher2(S, O):
    x = (np.asarray(S, float) + np.asarray(O, float)) * np.log(10)
    return -np.log10(np.exp(-x) * (1 + x))


def rule(sc, t, ob, holes=None, drop=30.0, top=5, other=5.0):
    """Per row: the first `top` hypotheses with a count (after the hypotheses within `drop` m of any position in
    holes[i] are removed), the pick (largest count), the lead over the best one more than `other` m from the pick,
    the object count at the pick. Returns pick (index in the list of 50, -1 = none), s, g, o."""
    n = len(sc)
    pick = np.full(n, -1)
    s, g, o = np.full(n, -np.inf), np.full(n, -np.inf), np.full(n, np.nan)
    for i in range(n):
        ok = np.isfinite(sc[i])
        if holes is not None:
            h = np.atleast_2d(holes[i])
            d = np.hypot(t[i, :, None, 0] - h[None, :, 0], t[i, :, None, 1] - h[None, :, 1]).min(1)
            ok &= d > drop
        idx = np.flatnonzero(ok)[:top]
        if not len(idx):
            continue
        j = idx[int(np.argmax(sc[i, idx]))]
        far = np.hypot(t[i, idx, 0] - t[i, j, 0], t[i, idx, 1] - t[i, j, 1]) > other
        pick[i], s[i], o[i] = j, sc[i, j], ob[i, j]
        g[i] = sc[i, j] - (sc[i, idx][far].max() if far.any() else 0.0)
    return pick, s, g, o


def window(kf, j, step=10.0, length=60.0):
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kf, axis=0), axis=1))]
    out, mark = [], step
    for k in range(j - 1, -1, -1):
        d = path[j] - path[k]
        if d > length + 1e-9:
            break
        if d >= mark:
            out.append(k)
            mark += step
    return out


def load_views(p):
    z = np.load(p)
    sp = z['r_split'] if 'r_split' in z.files else z['split']
    return dict(score=z['score'].astype(float), t=z['t'].astype(float), ob=sp[..., 1].astype(float),
                c0=sp[..., 0].astype(float), pos=z['pos'].astype(float), kf=z['kf'].astype(float),
                view=z['view'].astype(int))


def view_tails(V, win=False):
    if win:
        holes = [V['kf'][[int(j)] + window(V['kf'], int(j))][:, :2] for j in V['view']]
    else:
        holes = [p[None, :2] for p in V['pos']]
    pk, s, g, o = rule(V['score'], V['t'], V['ob'], holes)
    ok = pk >= 0
    return dict(b=tail(s[ok]), l=tail(g[ok]), o=tail(o[ok]), n=int(ok.sum()))


def pool(vs):
    return {k: np.concatenate([v[k] for v in vs]) for k in ('score', 't', 'ob', 'pos')} | \
        {'kf': vs[-1]['kf'], 'view': np.zeros(0, int)}


# ---- rows ---------------------------------------------------------------------------------------------------------
def rows(tag):
    for f in sorted((BIG / 'rows' / tag).glob('*.npz')):
        z = np.load(f)
        meta = json.loads(str(z['meta']))
        if meta['queries']:
            yield meta['set'], meta['job'], pd.DataFrame(meta['queries']), z


def single_groups(st, job, q):
    """(mask, views): the map views that give the statistics of the queries in mask."""
    if st in ('mxs', 'rt_short', 'rt_glen'):
        return [(np.ones(len(q), bool), load_views(BIG / 'views' / 'base' / f'{SINGLE_VIEWS[(st, job)]}.npz'))]
    if st == 'nclt':
        k = 'own' if job.endswith('own') else 'control'
        return [(np.ones(len(q), bool), load_views(BIG / 'views' / 'base' / f'{SINGLE_VIEWS[(st, k)]}.npz'))]
    data = st.split('_')[1]

    def blocks(seq):
        return [(int(f.name.split('_b')[-1][:3]), load_views(f))
                for f in sorted((OBJ / 'lc' / data / seq).glob(f'ours_u_{seq}_b*_views.npz'))]
    own = blocks(job)
    out = []
    for b in sorted(q.loc[q['block'] >= 0, 'block'].unique()):
        vs = [v for bb, v in own if bb <= b]
        out.append(((q['block'] == b).to_numpy(), pool(vs) if vs else None))
    if (q['block'] < 0).any():
        cs = KITTI_CONTROL.get(job) if data == 'kitti' else None
        vs = [v for _, v in blocks(cs)] if cs else []
        out.append(((q['block'] < 0).to_numpy(), pool(vs) if vs else None))
    return out


def errors(z, q):
    T = np.array(q['truth'].tolist()).reshape(-1, 4, 4)
    tt, ty = T[:, :3, 3], np.arctan2(T[:, 1, 0], T[:, 0, 0])
    t, yaw = z['t'].astype(float), z['yaw'].astype(float)
    te = np.linalg.norm(t - tt[:, None, :], axis=2)
    re = np.degrees(np.abs((yaw - ty[:, None] + np.pi) % (2 * np.pi) - np.pi))
    return tt, te, re


def at(a, pk):
    return np.where(pk >= 0, a[np.arange(len(pk)), np.maximum(pk, 0)], np.inf)


def path_holes(q, tt, length=60.0):
    """Per query the true positions of the queries of the same drive on the last `length` m of path (itself first):
    the stand-in for the true positions of the scans in the window of the accumulated query."""
    out = [None] * len(q)
    for _, g in q.groupby('seq', sort=False):
        idx = g.sort_values('frame').index.to_numpy()
        p = tt[idx, :2]
        path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        lo = np.searchsorted(path, path - length - 1e-9, 'left')
        for r, i in enumerate(idx):
            out[i] = p[lo[r]:r + 1][::-1]
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for st, job, q, z in rows('base'):
        q = q.reset_index(drop=True)
        tt, te, re = errors(z, q)
        sp = z['split'].astype(float)
        sc, ob, t = sp[..., 0], sp[..., 1], z['t'].astype(float)
        fin = np.isfinite(sc)
        right = (te <= 2.0) & (re <= 5.0) & fin
        d = pd.DataFrame(dict(set=st, job=job, uid=q['uid'], seq=q['seq'].astype(str), frame=q['frame'],
                              own=q['own'].astype(bool), n=z['n'], n_obj=z['n_obj'], wall=z['wall'],
                              tx=tt[:, 0], ty=tt[:, 1]))
        for c in ('block', 'stamp', 'direction', 'd_map', 'stored_count', 'stored_label', 'stored_accept'):
            if c in q:
                d[c] = q[c]
        d['rr'] = np.where(right.any(1), np.argmax(right, 1), -1)        # place of the first right hypothesis
        d['rr5'] = [int(right[i, np.flatnonzero(fin[i])[:5]].any()) for i in range(len(q))]
        pk, s, g, o = rule(sc, t, ob)
        hp, hs, hg, ho = rule(sc, t, ob, [p[None, :2] for p in tt])
        d['pick'], d['s'], d['g'], d['o'], d['te'], d['re'] = pk, s, g, o, at(te, pk), at(re, pk)
        d['hte'] = at(te, hp)
        d['hre'] = at(re, hp)
        for c in ('S', 'G', 'O', 'F', 'hS', 'hG', 'hF', 'dmin'):
            d[c] = np.nan
        d['nv'] = 0
        for mask, V in single_groups(st, job, q):
            if V is None:
                continue
            T = view_tails(V)
            m = mask
            d.loc[m, 'dmin'] = np.hypot(tt[m, None, 0] - V['kf'][None, :, 0], tt[m, None, 1] - V['kf'][None, :, 1]).min(1)
            d.loc[m, 'S'], d.loc[m, 'G'], d.loc[m, 'O'] = nl(s[m], T['b']), nl(g[m], T['l']), nl(o[m], T['o'])
            d.loc[m, 'hS'], d.loc[m, 'hG'] = nl(hs[m], T['b']), nl(hg[m], T['l'])
            d.loc[m, 'hF'] = fisher2(nl(hs[m], T['b']), nl(ho[m], T['o']))
            d.loc[m, 'nv'] = T['n']
        d['F'] = fisher2(d['S'], d['O'])
        frames.append(d)
        print('single', st, job, len(d), flush=True)
    single = pd.concat(frames, ignore_index=True)
    frames = []
    for st, job, q, z in rows('acc'):
        q = q.reset_index(drop=True)
        k = ACC_VIEWS[(st, ('own' if job.endswith('own') else 'control') if st == 'nclt' else job)]
        p = BIG / 'views' / 'accv' / f'{k}.npz'
        V = load_views(p if p.exists() else OBJ / f'{k}_accviews.npz')
        T = view_tails(V, win=True)
        tt, te, re = errors(z, q)
        sp = z['split'].astype(float)
        sc, ob, t = sp[..., 0], sp[..., 1], z['t'].astype(float)
        fin = np.isfinite(sc)
        right = (te <= 2.0) & (re <= 5.0) & fin
        pk, s, g, o = rule(sc, t, ob)
        d = pd.DataFrame(dict(set=st, job=job, uid=q['uid'], own=q['own'].astype(bool), a_s=s, a_g=g, a_o=o, a_te=at(te, pk), a_re=at(re, pk),
                              a_wall=z['wall'], a_n=z['n'], a_nv=T['n']))
        d['a_rr'] = np.where(right.any(1), np.argmax(right, 1), -1)
        d['a_rr5'] = [int(right[i, np.flatnonzero(fin[i])[:5]].any()) for i in range(len(q))]
        d['a_S'], d['a_G'], d['a_O'] = nl(s, T['b']), nl(g, T['l']), nl(o, T['o'])
        d['a_F'] = fisher2(d['a_S'], d['a_O'])
        # hard query as in the study (hole of 30 m at the true position), and with the window exclusion of the map
        # views (hole of 30 m at every true position of the last 60 m of path)
        for pre, holes in (('ah', [p[None, :2] for p in tt]), ('aw', path_holes(q, tt))):
            hp, hs, hg, ho = rule(sc, t, ob, holes)
            d[pre + 'S'], d[pre + 'G'] = nl(hs, T['b']), nl(hg, T['l'])
            d[pre + 'F'] = fisher2(nl(hs, T['b']), nl(ho, T['o']))
            d[pre + 'te'], d[pre + 're'] = at(te, hp), at(re, hp)
        frames.append(d)
        print('acc', st, job, len(d), 'views', T['n'], flush=True)
    acc = pd.concat(frames, ignore_index=True)
    d = single.merge(acc, on=['set', 'job', 'uid', 'own'], how='left', validate='one_to_one')
    d.to_pickle(OUT / 'rows.pkl')
    print('rows', len(d), 'with accumulated row', int(d['a_S'].notna().sum()))


# ---- decisions and labels ---------------------------------------------------------------------------------------
def acc1(d, waive=None, pre=''):
    S, G, F = (d[pre + c].to_numpy(float) for c in ('S', 'G', 'F'))
    gate = (G >= 3) if waive is None else ((G >= 3) | (F >= waive))
    return (d['nv'].to_numpy() >= 20) & (S >= 3) & gate & (F >= 3.7)


def acc2(d, pre='a_', L=3.0):
    S, G, F = (d[pre + c].to_numpy(float) for c in ('S', 'G', 'F'))
    return (d['a_nv'].to_numpy() >= 100) & (S >= L) & (G >= L) & (F >= 0.7 + L)


def lab(d, a, te='te', re='re'):
    e, r = d[te].to_numpy(float), d[re].to_numpy(float)
    out = np.where(~a, 'none', np.where((e <= 2) & (r <= 5), 'found', np.where(e <= 15, 'near', 'wrong')))
    return np.where(a & ~d['own'].to_numpy(bool), 'control', out)


def cnt(L, m=None):
    L = L if m is None else L[m]
    return {k: int((L == k).sum()) for k in ('found', 'near', 'wrong', 'control')}


def fmt(c):
    return f"{c['found']} / {c['near']} / {c['wrong']} / {c['control']}"


def report():
    d = pd.read_pickle(OUT / 'rows.pkl')
    res = {}
    own = d['own'].to_numpy(bool)
    dm = d['dmin'].to_numpy(float)
    inmap, band, oom = own & (dm <= 5), own & (dm > 5) & (dm <= 15), own & (dm > 15)
    a1 = acc1(d)
    l1 = lab(d, a1)
    S, G, F = (d[c].to_numpy(float) for c in ('S', 'G', 'F'))
    hyp = d['pick'].to_numpy() >= 0
    pr = (d['te'].to_numpy() <= 2) & (d['re'].to_numpy() <= 5)
    rr = d['rr'].to_numpy()
    cls = np.full(len(d), 'unclassified', object)
    for k in ('found', 'near', 'wrong', 'control'):
        cls[l1 == k] = k
    m = l1 == 'none'
    cls[m & ~hyp] = 'a'
    cls[m & hyp & ~pr & (rr < 0)] = 'b'
    cls[m & hyp & ~pr & (rr >= 5)] = 'c 6-50'
    cls[m & hyp & ~pr & (rr >= 0) & (rr < 5)] = 'c first 5'
    cls[m & hyp & pr & (S < 3)] = 'd S'
    cls[m & hyp & pr & (S >= 3) & (G < 3)] = 'd G'
    cls[m & hyp & pr & (S >= 3) & (G >= 3) & (F < 3.7)] = 'd F'
    cls[m & hyp & pr & (S >= 3) & (G >= 3) & (F >= 3.7)] = 'd views'       # refused by the number of views only
    order = ['found', 'a', 'b', 'c 6-50', 'c first 5', 'd S', 'd G', 'd F', 'd views', 'near', 'wrong', 'unclassified']
    print('== 1. Loss classes, single scan ==')
    for title, sel in (('within 5 m', inmap), ('5-15 m', band)):
        print(f'own queries, nearest map keyframe {title}: set | queries | ' + ' | '.join(order) + ' | sum of classes')
        for st in NAME:
            mm = sel & (d['set'] == st).to_numpy()
            c = [int((cls[mm] == k).sum()) for k in order]
            print(f'| {NAME[st]} | {int(mm.sum())} | ' + ' | '.join(map(str, c)) + f' | {sum(c)} |')
            res[f'loss {title} {st}'] = dict(zip(order, c), queries=int(mm.sum()))
    print('rr refers to the list of 50; right hypothesis within the first 5 with a count but class b or c 6-50:',
          int(((d['rr5'] == 1) & np.isin(cls, ['b', 'c 6-50'])).sum()))
    print('all queries: set | queries | own | control | in-map | 5-15 m | out-of-map | found / near / wrong / control '
          '| answers to out-of-map queries (found, near, wrong)')
    for st in NAME:
        mm = (d['set'] == st).to_numpy()
        o = cnt(l1, mm & oom)
        print(f'| {NAME[st]} | {int(mm.sum())} | {int((mm & own).sum())} | {int((mm & ~own).sum())} | '
              f'{int((mm & inmap).sum())} | {int((mm & band).sum())} | {int((mm & oom).sum())} | {fmt(cnt(l1, mm))} | '
              f"{o['found']}, {o['near']}, {o['wrong']} | no dmin {int((mm & own & np.isnan(dm)).sum())}")
        res[f'single {st}'] = cnt(l1, mm) | dict(queries=int(mm.sum()), control_q=int((mm & ~own).sum()),
                                                 oom_q=int((mm & oom).sum()), oom_answers=o)
    nc = (d['set'] == 'nclt').to_numpy() & inmap
    for k in ('found', 'd S', 'b'):
        x = d[nc & (cls == k)]
        print(f'NCLT in-map, class {k}: n {len(x)}, median error of the pick {x["te"].median():.2f} m, landmarks '
              f'{x["n"].median():.0f} (objects {x["n_obj"].median():.0f})')
    x = d[inmap & (cls == 'd S')]
    print('all sets, class d S: pick within 2 m and 5 deg by definition of the class; median error',
          round(float(x['te'].median()), 2))

    # ---- cross-checks against stored rows -------------------------------------------------------------------------
    print('\n== 2. Cross-checks ==')
    x = d[d['stored_count'].notna()]
    same = np.isclose(x['s'], x['stored_count'], atol=1e-6)
    print('re-run count of the pick against the stored count (rows with a stored count):')
    print(pd.DataFrame(dict(set=x['set'], same=same)).groupby('set')['same'].agg(['sum', 'size']).to_string())
    dev = pd.read_pickle(ROOT / 'data' / 'work' / 'demos' / 'fp_audit' / 'dev.pkl')
    smap = {'dev_kitti': 'lc_kitti', 'dev_mulran_lc': 'lc_mulran', 'dev_mulran_xs': 'mxs', 'dev_nclt': 'nclt'}
    dev['set'] = dev['set'].map(smap)
    dev['seq'] = dev['seq'].astype(str)
    key = ['set', 'seq', 'frame', 'own']
    for row, pre in (('ours_uf', ''), ('ours_ufa', 'a_')):
        v = dev[dev['row'] == row][key + ['S', 'G', 'lab_dev', 'acc', 'te']].rename(
            columns=dict(S='S_st', G='G_st', acc='acc_st', te='te_st'))
        x = d.merge(v, on=key, how='inner')
        x = x[x[pre + 'S'].notna()]
        print(f'{row}: rows matched {len(x)}')
        for st, g in x.groupby('set'):
            dS = np.abs(g[pre + 'S'] - g['S_st']).to_numpy()
            dG = np.abs(g[pre + 'G'] - g['G_st']).to_numpy()
            mine = (g[pre + 'S'] >= 3) & (g[pre + 'G'] >= 3) & (g['nv' if not pre else 'a_nv'] >= (20 if not pre else 100))
            print(f'  {st}: |S - stored| > 1e-6 on {int(np.nansum(dS > 1e-6))}, |G - stored| > 1e-6 on '
                  f'{int(np.nansum(dG > 1e-6))} of {len(g)}; accepted by S, G: mine {int(mine.sum())}, stored '
                  f'{int(g["acc_st"].sum())}, both {int((mine & g["acc_st"]).sum())}')
        res[f'stored {row}'] = x
    xa = res.pop('stored ours_ufa')
    res.pop('stored ours_uf')
    # found / near split: yaw error (study) against the stored evaluation, accumulated rows accepted by both
    both = xa[(xa['a_S'] >= 3) & (xa['a_G'] >= 3) & xa['acc_st'] & xa['own']]
    mine = np.where((both['a_te'] <= 2) & (both['a_re'] <= 5), 'found', np.where(both['a_te'] <= 15, 'near', 'wrong'))
    st_l = both['lab_dev'].replace({'true': 'found'}).to_numpy()
    print('accumulated rows accepted by S, G here and in the stored row, label of the study (yaw error) against the '
          'stored label:')
    print(pd.crosstab(pd.Series(mine, name='study'), [both['set'].to_numpy(), pd.Series(st_l, name='stored')]).to_string())
    stored_lab = dict(zip(zip(xa['set'], xa['job'], xa['uid']), xa['lab_dev'].replace({'true': 'found'})))
    # Road Trip: stored accumulated rows (two-test rule)
    rt = {}
    for key_, st in (('rt_short_map', 'rt_short'), ('rt_glen_map', 'rt_glen')):
        for fn in sorted(RT_ACC.glob(f'{key_}__*.jsonl')):
            for ln in fn.read_text().splitlines():
                r = json.loads(ln)
                rt[(st, r['seq'], int(r['stamp']))] = (r.get('S'), r.get('G'), bool(r['accept']), r.get('label'),
                                                       r.get('te'), r.get('re'))
    x = d[d['set'].isin(['rt_short', 'rt_glen'])]
    got = [rt.get((s, q, int(t))) for s, q, t in zip(x['set'], x['seq'], x['stamp'])]
    have = np.array([g is not None for g in got])
    xs = x[have]
    gs = [g for g in got if g is not None]
    dS = np.abs(xs['a_S'].to_numpy() - np.array([g[0] if g[0] is not None else np.nan for g in gs], float))
    mine = ((xs['a_S'] >= 3) & (xs['a_G'] >= 3)).to_numpy()
    sto = np.array([g[2] for g in gs])
    print(f'Road Trip accumulated: stored row for {int(have.sum())} of {len(x)}; |S - stored| > 1e-6 on '
          f'{int(np.nansum(dS > 1e-6))}; accepted by S, G: mine {int(mine.sum())}, stored {int(sto.sum())}, both '
          f'{int((mine & sto).sum())}')
    for (s, q, t), g in zip(zip(xs['set'], xs['job'], xs['uid']), gs):
        stored_lab[(s, q, t)] = g[3]
    sl = np.array([g[3] for g in gs], object)
    ml = lab(xs, mine, 'a_te', 'a_re')
    print('  labels of the answers accepted by both (study | stored):')
    print(pd.crosstab(pd.Series(ml[mine & sto], name='study'), pd.Series(sl[mine & sto], name='stored')).to_string())
    rs = d[d['stored_label'].notna()]
    two = ((rs['S'] >= 3) & (rs['G'] >= 3) & (rs['nv'] >= 20)).to_numpy()
    sa = rs['stored_accept'].to_numpy().astype(bool)
    print('Road Trip single scan, two-test rule: accepted mine', int(two.sum()), 'stored', int(sa.sum()), 'both',
          int((two & sa).sum()))
    print(pd.crosstab(pd.Series(lab(rs, two)[two & sa], name='study'),
                      pd.Series(rs['stored_label'].to_numpy()[two & sa], name='stored')).to_string())

    # ---- question b: single, accumulated alone, second look ---------------------------------------------------------
    print('\n== 3. Single scan, accumulated query alone, second look (rule with F on both) ==')
    r4 = d['a_S'].notna().to_numpy()
    aa = acc2(d) & r4
    la = lab(d, aa, 'a_te', 'a_re')
    comb = np.where(l1 != 'none', l1, la)            # single scan first, accumulated query if refused
    rev = np.where(la != 'none', la, l1)             # accumulated query first, single scan if refused
    h1 = acc1(d, pre='h') & inmap
    ha = acc2(d, pre='ah') & inmap & r4
    hw = acc2(d, pre='aw') & inmap & r4
    tot = {}
    print('| Set | row | found | near | wrong | control answers (of n) | answers to out-of-map queries (of n) | hard, '
          'hole at the truth (of in-map) | hard, hole along the window | engine time per query (s) |')
    for st in RERUN:
        mm = (d['set'] == st).to_numpy()
        ref = mm & (l1 == 'none')
        tw = {'single scan': d.loc[mm, 'wall'].mean(), 'accumulated alone': d.loc[mm, 'a_wall'].mean(),
              'second look (single, then accumulated)': (d.loc[mm, 'wall'].sum() + d.loc[ref, 'a_wall'].sum()) / mm.sum()}
        tw['accumulated, then single if refused'] = (d.loc[mm, 'a_wall'].sum() + d.loc[mm & (la == 'none'), 'wall'].sum()) / mm.sum()
        for name, L, hh, hh2 in (('single scan', l1, h1, h1), ('accumulated alone', la, ha, hw),
                                 ('second look (single, then accumulated)', comb, h1 | ha, h1 | hw),
                                 ('accumulated, then single if refused', rev, h1 | ha, h1 | hw)):
            c = cnt(L, mm)
            oo = int(((L != 'none') & mm & oom).sum())
            row = dict(c, control_q=int((mm & ~own).sum()), oom=oo, oom_q=int((mm & oom).sum()), hard=int((hh & mm).sum()),
                       hard_w=int((hh2 & mm).sum()), inmap=int((mm & inmap).sum()), t=float(tw[name]),
                       refused=int(ref.sum()), queries=int(mm.sum()))
            res[f'b {st} {name}'] = row
            for k, v in row.items():
                if k != 't':
                    tot.setdefault(name, {}).setdefault(k, 0)
                    tot[name][k] += v
            print(f"| {NAME[st]} | {name} | {c['found']} | {c['near']} | {c['wrong']} | {c['control']} of {row['control_q']} | "
                  f"{oo} of {row['oom_q']} | {row['hard']} of {row['inmap']} | {row['hard_w']} | {row['t']:.4f} |")
        both_f = int((mm & (l1 == 'found') & (la == 'found')).sum())
        print(f"  {st}: refused by the single scan {int(ref.sum())} of {int(mm.sum())}; found by both {both_f}, by the "
              f"single scan only {int((mm & (l1 == 'found') & (la != 'found')).sum())}, by the accumulated query only "
              f"{int((mm & (l1 != 'found') & (la == 'found')).sum())}; single near and accumulated found "
              f"{int((mm & (l1 == 'near') & (la == 'found')).sum())}; single found and accumulated near "
              f"{int((mm & (l1 == 'found') & (la == 'near')).sum())}")
    for name, row in tot.items():
        print(f"| sum of the four sets | {name} | {row['found']} | {row['near']} | {row['wrong']} | {row['control']} of "
              f"{row['control_q']} | {row['oom']} of {row['oom_q']} | {row['hard']} of {row['inmap']} | {row['hard_w']} | |")
    res['b sum'] = tot
    # labels of the stored evaluation for the accumulated answers (full rotation error), where a stored row exists
    k3 = list(zip(d['set'], d['job'], d['uid']))
    sl = np.array([stored_lab.get(k) for k in k3], object)
    la_st = np.where((la == 'found') | (la == 'near'), np.where(pd.isna(sl) | (sl == 'none') | (sl == 'control'), la, sl), la)
    comb_st = np.where(l1 != 'none', l1, la_st)
    print('accumulated answers with the found / near label of the stored evaluation (where the stored row has one):')
    for st in RERUN:
        mm = (d['set'] == st).to_numpy()
        print(f"  {NAME[st]}: accumulated alone {fmt(cnt(la_st, mm))}; second look {fmt(cnt(comb_st, mm))}")
    res['b stored labels'] = {st: dict(acc=cnt(la_st, (d['set'] == st).to_numpy()),
                                       second=cnt(comb_st, (d['set'] == st).to_numpy())) for st in RERUN}
    # Road Trip per direction
    print('Road Trip per direction (same / opposite to the map drive), found / near / wrong / control:')
    for st in ('rt_glen', 'rt_short'):
        for dr in ('same', 'opposite'):
            mm = ((d['set'] == st) & (d['direction'] == dr)).to_numpy()
            print(f"  {NAME[st]} {dr}: queries {int(mm.sum())}, in-map {int((mm & inmap).sum())}; single {fmt(cnt(l1, mm))}; "
                  f"accumulated alone {fmt(cnt(la, mm))}; second look {fmt(cnt(comb, mm))}")
    # loop-closure sets: stored accumulated rows (two tests, no F)
    print('loop-closure sets, accumulated answers of the stored rows (S, G only; stored labels):')
    v = dev[dev['row'] == 'ours_ufa'][key + ['lab_dev', 'acc']]
    x = d[d['set'].isin(['lc_kitti', 'lc_mulran'])].merge(v, on=key, how='left')
    xl1 = lab(x, acc1(x))
    xla = np.where(x['acc'].fillna(False).to_numpy(bool), x['lab_dev'].replace({'true': 'found'}).to_numpy(object), 'none')
    xc = np.where(xl1 != 'none', xl1, xla)
    for st in ('lc_kitti', 'lc_mulran'):
        mm = (x['set'] == st).to_numpy()
        print(f"  {NAME[st]}: no stored row {int((mm & x['acc'].isna()).sum())}; single {fmt(cnt(xl1, mm))}; accumulated "
              f"alone (matched queries) {fmt(cnt(xla, mm))}; second look {fmt(cnt(xc, mm))}")
        res[f'lc {st}'] = dict(single=cnt(xl1, mm), acc=cnt(xla, mm), second=cnt(xc, mm))

    # ---- hard queries ---------------------------------------------------------------------------------------------
    print('\n== 4. Hard queries (in-map queries, hypotheses near the truth removed; every answer is false) ==')
    for st in RERUN:
        mm = (d['set'] == st).to_numpy()
        for name, h, te, re in (('single scan', h1, 'hte', 'hre'), ('accumulated, hole at the truth', ha, 'ahte', 'ahre'),
                                ('accumulated, hole along the window', hw, 'awte', 'awre')):
            x = d[mm & h]
            if len(x):
                e = x[te].to_numpy()
                print(f"  {NAME[st]} {name}: {len(x)}; distance to the truth 30-60 m: {int(((e > 30) & (e <= 60)).sum())}, "
                      f"60-90 m: {int(((e > 60) & (e <= 90)).sum())}, beyond 90 m: {int((e > 90).sum())}; heading error "
                      f"above 90 deg: {int((x[re] > 90).sum())}; drives {x['job'].value_counts().to_dict()}")
        print(f"  {NAME[st]}: single and accumulated (hole at the truth) both {int((mm & h1 & ha).sum())}")
    nb = (d['set'] == 'nclt').to_numpy() & inmap & r4
    noright = nb & (d['a_rr5'] == 0)
    print(f"NCLT in-map: accumulated query without a right hypothesis in its first 5: {int(noright.sum())}; answered "
          f"{int((noright & aa).sum())} (near {int((noright & (la == 'near')).sum())}, wrong {int((noright & (la == 'wrong')).sum())})")
    sb = (d['set'] == 'nclt').to_numpy() & inmap
    nr1 = sb & (d['rr5'] == 0)
    print(f"NCLT in-map: single scan without a right hypothesis in its first 5: {int(nr1.sum())}; answered "
          f"{int((nr1 & a1).sum())} (near {int((nr1 & (l1 == 'near')).sum())}, wrong {int((nr1 & (l1 == 'wrong')).sum())})")
    for L in (3.0, 3.5, 4.0, 4.5):
        aL = acc2(d, L=L) & r4
        lL = lab(d, aL, 'a_te', 'a_re')
        cL = np.where(l1 != 'none', l1, lL)
        hL = h1 | (acc2(d, pre='ah', L=L) & inmap & r4)
        print(f'  accumulated second look at level {L}: ' + '; '.join(
            f"{st} {fmt(cnt(cL, (d['set'] == st).to_numpy()))}, hard {int((hL & (d['set'] == st).to_numpy()).sum())}"
            for st in RERUN))

    # ---- waiver of G ----------------------------------------------------------------------------------------------
    print('\n== 5. G waived when F >= w (single scan, six sets) ==')
    cand = (d['nv'].to_numpy() >= 20) & (S >= 3) & (F >= 3.7) & ~(G >= 3)       # answers that a waiver can add
    lc_ = lab(d, cand)
    hS, hG, hF = (d[c].to_numpy(float) for c in ('hS', 'hG', 'hF'))
    hcand = (d['nv'].to_numpy() >= 20) & (hS >= 3) & (hF >= 3.7) & ~(hG >= 3) & inmap
    print('answers that a waiver can add (S >= 3, F >= 3.7, G < 3): ' + '; '.join(
        f"{st} {fmt(cnt(lc_, (d['set'] == st).to_numpy()))}, hard {int((hcand & (d['set'] == st).to_numpy()).sum())}"
        for st in NAME))
    neg = {}
    for st in NAME:
        mm = (d['set'] == st).to_numpy()
        f1 = F[mm & cand & np.isin(lc_, ['wrong', 'control'])]
        f2 = hF[mm & hcand]
        neg[st] = float(max(np.r_[f1, f2, -np.inf]))
        fn = F[mm & cand & (lc_ == 'near')]
        print(f"  {NAME[st]}: largest F of a false answer under the waiver: wrong or control {np.round(np.sort(f1)[-3:], 2).tolist()}, "
              f"hard {np.round(np.sort(f2)[-3:], 2).tolist()}; near answers with F >= 6.25: {int((fn >= 6.25).sum())}, largest "
              f"F of a near answer {np.round(fn.max(), 2) if len(fn) else None}")
    print('| w | found gained | near gained | wrong gained | control gained | hard gained |')
    for w in (4.0, 4.5, 5.0, 5.5, 5.75, 5.95, 6.0, 6.25, 6.5, 7.0, 8.0):
        add = cand & (F >= w)
        c = cnt(lab(d, add))
        print(f"| {w} | {c['found']} | {c['near']} | {c['wrong']} | {c['control']} | {int((hcand & (hF >= w)).sum())} |"
              + ' per set found: ' + ', '.join(str(cnt(lab(d, add), (d['set'] == st).to_numpy())['found']) for st in NAME))
    add = cand & (F >= 6.25) & (lc_ == 'found')
    print(f"found gained at 6.25: {int(add.sum())}; with F below 6.55: {int((add & (F < 6.55)).sum())}; rule of three, "
          f"upper 95 % bound of the false share of the {int((cand & (F >= 6.25)).sum())} added answers: "
          f"{1 - 0.05 ** (1 / max(int((cand & (F >= 6.25)).sum()), 1)):.3f}")
    print('leave one set out (level = largest F of a false answer of the other five sets + 0.3):')
    for st in NAME:
        w = max(v for k, v in neg.items() if k != st) + 0.3
        mm = (d['set'] == st).to_numpy()
        add = cand & (F >= w) & mm
        c = cnt(lab(d, add))
        print(f"  {NAME[st]}: level {w:.2f}; found +{c['found']}, near +{c['near']}, wrong +{c['wrong']}, control "
              f"+{c['control']}, hard +{int((hcand & (hF >= w) & mm).sum())}")
    res['waiver negatives'] = neg
    json.dump(res, open(OUT / 'recount.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
