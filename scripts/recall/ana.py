"""Recall study (docs/recall_study.md): offline decision, loss classes and decision-side variants on the rows of
rec.py. Evaluator side: reads the truth (attached by rec.py) only to label answers and classify losses; the decision
uses only the hypotheses and the map statistics from the map views.

  ana.py loss [--tag base]          loss table per development set (single scan)
  ana.py variants [--tag base]      decision-side variants: found / near / wrong / control per set
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
from ellipse_recog.core.map_statistics import tail_model, tail_p  # noqa: E402

BIG = Path('/media/leonard/T9/ellipse-recog/recall')
OBJ = Path('/home/leonard/git/ellipse-recog/data/work/demos/fp_audit/obj')
VIEWKEY = {('mxs', 'Riverside03_own'): 'ours_u_Riverside01', ('mxs', 'Riverside03_control'): 'ours_u_DCC01',
           ('nclt', 'own'): 'ours_u_2012-01-15', ('nclt', 'control'): 'ours_u_control_kitti00',
           ('rt_short', 'short'): 'rt_short_map', ('rt_glen', 'glen'): 'rt_glen_map'}
OBJKEY = {'ours_u_Riverside01': 'ours_u_Riverside01', 'ours_u_DCC01': 'ours_u_DCC01', 'ours_u_2012-01-15': 'lm_test2',
          'ours_u_control_kitti00': 'control_kitti00_lm_test2', 'rt_short_map': 'rt_short_map',
          'rt_glen_map': 'rt_glen_map'}
KITTI_CONTROL = {'07': '09', '09': '07', '13': '15', '15': '16', '16': '18', '18': '13', '03': '04', '04': '10',
                 '10': '03'}
SETNAME = {'lc_kitti': 'KITTI loop closure (dev)', 'lc_mulran': 'MulRan loop closure Riverside03',
           'mxs': 'MulRan Riverside03 -> 01', 'nclt': 'NCLT 05-26, 08-20', 'rt_short': 'Road Trip short road',
           'rt_glen': 'Road Trip city route (4 dev drives)', 'nclt_test': 'NCLT, six test sessions (locked)'}
FOUND_T, FOUND_R, NEAR_T = 2.0, 5.0, 15.0
STRATUM_MIN = 200       # views per stratum of the landmark count (option strata)


# ---- decision on a list of hypotheses ---------------------------------------------------------------------------
def simulate(sc, t, sp, drop_pos=None, drop=30.0, top=5, other=5.0, pick_on=None):
    """Vectorised count-check decision (core/lmrules.decide, test2): rows of 50 hypotheses in decision order; for map
    views the hypotheses within `drop` m of `drop_pos` are removed first. Returns pick index, s, g, o (object count at
    the pick), valid. `pick_on`: optional (N, 50) score that chooses the pick (default the count s)."""
    sc = np.asarray(sc, float)
    ok = np.isfinite(sc)
    if drop_pos is not None:
        d = np.hypot(t[..., 0] - drop_pos[:, None, 0], t[..., 1] - drop_pos[:, None, 1])
        ok &= d > drop
    rank = np.cumsum(ok, 1)
    sel = ok & (rank <= top)
    key = sc if pick_on is None else pick_on
    s_sel = np.where(sel, key, -np.inf)
    pick = np.argmax(s_sel, 1)
    valid = sel.any(1)
    r = np.arange(len(sc))
    tp = t[r, pick]
    far = np.hypot(t[..., 0] - tp[:, None, 0], t[..., 1] - tp[:, None, 1]) > other
    far &= sel
    far[r, pick] = False
    s = np.where(valid, sc[r, pick], -np.inf)
    oth = np.where(far, sc, -np.inf).max(1)
    g = np.where(valid, s - np.where(np.isfinite(oth), oth, 0.0), -np.inf)
    o = np.where(valid, sp[r, pick, 1], -np.inf)
    return pick, s, g, o, valid


def fisher(*L):
    x = np.sum(L, axis=0) * np.log(10)
    return -np.log10(np.exp(-x) * (1 + x))


def nl(x, tm):
    return -np.log10(tail_p(np.asarray(x, float), tm))


# ---- map views -----------------------------------------------------------------------------------------------------
def views_disk(key, tag='base'):
    p = BIG / 'views' / tag / f'{key}.npz'
    if tag != 'base' and not p.exists():
        raise FileNotFoundError(p)
    if p.exists():
        z = np.load(p)
        return dict(score=z['score'], t=z['t'], split=z['r_split'], pos=z['pos'], kf=z['kf'],
                    yaw=z['r_yaw'], votes=z['r_votes'], n=z['n'])
    z = np.load(OBJ / f'{OBJKEY[key]}_views.npz')
    return dict(score=z['score'], t=z['t'], split=z['split'], pos=z['pos'], kf=z['kf'], n=z['n'])


def views_lc(data, seq, upto=None):
    root = OBJ / 'lc' / data / seq
    fs = sorted(root.glob(f'ours_u_{seq}_b*_views.npz'))
    out = []
    for f in fs:
        b = int(f.name.split('_b')[-1][:3])
        if upto is not None and b > upto:
            continue
        z = np.load(f)
        out.append((b, dict(score=z['score'], t=z['t'], split=z['split'], pos=z['pos'], kf=z['kf'], n=z['n'])))
    return out


def pool(vs):
    if not vs:
        return None
    return {k: np.concatenate([v[k] for v in vs]) for k in ('score', 't', 'split', 'pos', 'n')} | {'kf': vs[-1]['kf']}


def tails(V, **proc):
    """Tail models of count, lead and object count of the map views under the decision procedure `proc`."""
    _, s, g, o, ok = simulate(V['score'], V['t'], V['split'], drop_pos=V['pos'], **proc)
    return dict(b=tail_model(s[ok]), l=tail_model(g[ok]), o=tail_model(o[ok]), n=int(ok.sum()))


# ---- query rows ----------------------------------------------------------------------------------------------------
def load_rows(tag='base', sets=None):
    """One frame per query with the hypotheses as arrays; columns set, job, own, truth, dmin, map key / views."""
    out = []
    for f in sorted((BIG / 'rows' / tag).glob('*.npz')):
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z['meta']))
        st, job = meta['set'], meta['job']
        if sets and st not in sets:
            continue
        q = meta['queries']
        if not q:
            continue
        d = pd.DataFrame(q)
        d['set'], d['job'] = st, job
        d['wall'] = z['wall']
        d['n'], d['n_obj'] = z['n'], z['n_obj']
        for k in ('fits', 'cand', 'probes', 'tuples'):
            d[k] = z[k]
        d['_i'] = np.arange(len(d))
        out.append((d, {k: z[k] for k in ('split', 't', 'yaw', 'votes', 'gcount')}))
    return out


def view_groups(d, st, job, vtag='base'):
    """(mask, views) pairs: which map views give the statistics of which queries."""
    if st in ('mxs', 'rt_short', 'rt_glen'):
        return [(np.ones(len(d), bool), views_disk(VIEWKEY[(st, job)], vtag))]
    if st in ('nclt', 'nclt_test'):
        k = 'own' if job.endswith('own') else 'control'
        return [(np.ones(len(d), bool), views_disk(VIEWKEY[('nclt', k)], vtag))]
    data = st.split('_')[1]
    out = []
    blocks = views_lc(data, job)
    for b in sorted(d.loc[d['block'] >= 0, 'block'].unique()):
        vs = [v for bb, v in blocks if bb <= b]
        out.append(((d['block'] == b).to_numpy(), pool(vs)))
    if (d['block'] < 0).any():
        cs = KITTI_CONTROL.get(job) if data == 'kitti' else None
        vs = [v for _, v in views_lc(data, cs)] if cs else []
        out.append(((d['block'] < 0).to_numpy(), pool(vs)))
    return out


def evaluate(tag='base', sets=None, procs=None, vtag=None):
    """Per query: truth errors of all hypotheses, dmin, and the decision under each procedure in `procs`
    (name -> dict(top, other, ...)). Returns a DataFrame with columns per procedure: s_, g_, S_, G_, O_, F_, pick_."""
    procs = procs or {'final': {}}
    frames = []
    for d, H in load_rows(tag, sets):
        st, job = d['set'].iloc[0], d['job'].iloc[0]
        T = np.array(d['truth'].tolist()).reshape(-1, 4, 4)
        tt = T[:, :3, 3]
        ty = np.arctan2(T[:, 1, 0], T[:, 0, 0])
        t, yaw, sp = H['t'], H['yaw'], H['split']
        te = np.linalg.norm(t - tt[:, None, :], axis=2)
        re_ = np.degrees(np.abs((yaw - ty[:, None] + np.pi) % (2 * np.pi) - np.pi))
        right = (te <= FOUND_T) & (re_ <= FOUND_R)
        right &= np.isfinite(sp[..., 0])
        d['right_any'] = right.any(1)
        d['right_rank'] = np.where(right.any(1), np.argmax(right, 1), -1)
        d['near_any'] = ((te <= NEAR_T) & np.isfinite(sp[..., 0])).any(1)
        d['dmin'] = np.nan
        d['nviews'] = 0
        for name, pr in procs.items():
            for c in ('s', 'g', 'o', 'S', 'G', 'O', 'F', 'pick'):
                d[f'{c}_{name}'] = np.nan
        for mask, V in view_groups(d, st, job, vtag or 'base'):
            if V is None:
                continue
            kf = V['kf']
            dm = np.min(np.hypot(tt[mask, None, 0] - kf[None, :, 0], tt[mask, None, 1] - kf[None, :, 1]), 1)
            d.loc[mask, 'dmin'] = dm
            for name, pr in procs.items():
                pr = dict(pr)
                strata = pr.pop('strata', 0)
                pickF = pr.pop('pickF', False)
                idx = np.flatnonzero(mask)
                kq, kv = {}, {}
                if pickF:     # pick by the combined evidence F of every hypothesis (tails of the final procedure)
                    t0 = tails(V)
                    kv['pick_on'] = fisher(nl(V['score'], t0['b']), nl(V['split'][..., 1], t0['o']))
                    kq['pick_on'] = fisher(nl(sp[mask, :, 0], t0['b']), nl(sp[mask, :, 1], t0['o']))
                vp, vs, vg, vo, vok = simulate(V['score'], V['t'], V['split'], drop_pos=V['pos'], **pr, **kv)
                pick, s, g, o, ok = simulate(sp[mask, :, 0], t[mask], sp[mask], **pr, **kq)
                _, hs, hg, ho, hok = simulate(sp[mask, :, 0], t[mask], sp[mask], drop_pos=tt[mask], **pr, **kq)
                # strata of the landmark count (option): the views split by their number of landmarks into k groups
                # of at least STRATUM_MIN views; a query takes the tails of its group (conditional calibration)
                vn = np.asarray(V['n'], float)[vok]
                k = max(1, min(int(strata), int(vok.sum()) // STRATUM_MIN)) if strata else 1
                edges = np.quantile(vn, np.linspace(0, 1, k + 1)[1:-1]) if k > 1 else np.array([])
                vb = np.searchsorted(edges, vn, 'right')
                qb = np.searchsorted(edges, d['n'].to_numpy(float)[mask], 'right')
                S, G, O = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx))
                hS, hG, hO = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx))
                for b in range(k):
                    sel = vb == b
                    tb, tl_, to = (tail_model(x[vok][sel]) for x in (vs, vg, vo))
                    q = qb == b
                    S[q], G[q], O[q] = nl(s[q], tb), nl(g[q], tl_), nl(o[q], to)
                    hS[q], hG[q], hO[q] = nl(hs[q], tb), nl(hg[q], tl_), nl(ho[q], to)
                d.loc[mask, f's_{name}'], d.loc[mask, f'g_{name}'], d.loc[mask, f'o_{name}'] = s, g, o
                d.loc[mask, f'S_{name}'], d.loc[mask, f'G_{name}'], d.loc[mask, f'O_{name}'] = S, G, O
                d.loc[mask, f'F_{name}'] = fisher(S, O)
                d.loc[mask, f'pick_{name}'] = np.where(ok, pick, -1)
                d.loc[mask, 'nviews'] = int(vok.sum())
                # hard query (docs/calibration.md section 2): the hypotheses within 30 m of the truth dropped
                d.loc[mask, f'hS_{name}'], d.loc[mask, f'hG_{name}'] = hS, hG
                d.loc[mask, f'hF_{name}'] = np.where(hok, fisher(hS, hO), 0.0)
        for name in procs:
            pk = d[f'pick_{name}'].fillna(-1).to_numpy(int)
            r = np.arange(len(d))
            ok = pk >= 0
            d[f'te_{name}'] = np.where(ok, te[r, np.maximum(pk, 0)], np.inf)
            d[f're_{name}'] = np.where(ok, re_[r, np.maximum(pk, 0)], np.inf)
        d['_te'], d['_re'] = list(te), list(re_)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def label(d, name, acc):
    te, re_ = d[f'te_{name}'].to_numpy(), d[f're_{name}'].to_numpy()
    own = d['own'].to_numpy(bool)
    lab = np.where(~acc, 'none', np.where((te <= FOUND_T) & (re_ <= FOUND_R), 'found',
                                          np.where(te <= NEAR_T, 'near', 'wrong')))
    return np.where(acc & ~own, 'control', lab)


def accept(d, name, sg=3.0, f=3.7, minv=20, hard=False, waive=None):
    """The rule: S >= 3, G >= 3, F >= 3.7 (`waive`: G is not needed when F >= waive)."""
    h = 'h' if hard else ''
    S, G, F = (d[f'{h}{c}_{name}'].to_numpy(float) for c in ('S', 'G', 'F'))
    ok = np.isfinite(d[f's_{name}'].to_numpy(float)) & (d['nviews'].to_numpy() >= minv)
    gate = (G >= sg) if waive is None else ((G >= sg) | (F >= waive))
    return ok & (S >= sg) & gate & (F >= f)


def loss_classes(d, name='final'):
    acc = accept(d, name)
    lab = label(d, name, acc)
    inmap = d['own'].to_numpy(bool) & (d['dmin'].to_numpy(float) <= 5.0)
    S, G, F = (d[f'{c}_{name}'].to_numpy(float) for c in ('S', 'G', 'F'))
    hyp = np.isfinite(d[f's_{name}'].to_numpy(float))
    pick_right = (d[f'te_{name}'] <= FOUND_T).to_numpy() & (d[f're_{name}'] <= FOUND_R).to_numpy()
    rr = d['right_rank'].to_numpy()
    cls = np.full(len(d), '', object)
    cls[lab == 'found'] = 'found'
    cls[lab == 'near'] = 'e near'
    cls[lab == 'wrong'] = 'wrong'
    m = (lab == 'none')
    cls[m & ~hyp] = 'a no hypothesis'
    m2 = m & hyp
    cls[m2 & pick_right & (S < 3)] = 'd refused: S'
    cls[m2 & pick_right & (S >= 3) & (G < 3)] = 'd refused: G'
    cls[m2 & pick_right & (S >= 3) & (G >= 3) & (F < 3.7)] = 'd refused: F'
    cls[m2 & ~pick_right & (rr >= 0) & (rr < 5)] = 'c right in first 5, other picked'
    cls[m2 & ~pick_right & (rr >= 5)] = 'c right in 6-50'
    cls[m2 & ~pick_right & (rr < 0)] = 'b no right hypothesis'
    return cls, inmap, lab


def setkey(d):
    return d['set']


def cmd_loss(a):
    d = evaluate(a.tag)
    d.to_pickle(BIG / f'eval_{a.tag}.pkl')
    cls, inmap, lab = loss_classes(d)
    d['cls'] = cls
    order = ['found', 'a no hypothesis', 'b no right hypothesis', 'c right in 6-50', 'c right in first 5, other picked',
             'd refused: S', 'd refused: G', 'd refused: F', 'e near', 'wrong']
    band = d['own'].to_numpy(bool) & (d['dmin'].to_numpy(float) > 5.0) & (d['dmin'].to_numpy(float) <= 15.0)
    for title, sel in (('map keyframe within 5 m', inmap), ('nearest map keyframe 5-15 m', band)):
        rows = []
        for st, g in d[sel].groupby('set'):
            c = g['cls'].value_counts()
            rows.append([SETNAME.get(st, st), len(g)] + [int(c.get(k, 0)) for k in order])
        print(f'Own queries, {title}:')
        print('| Set | queries | ' + ' | '.join(order) + ' |')
        print('|---|---|' + '---|' * len(order))
        for r in rows:
            print('| ' + ' | '.join(map(str, r)) + ' |')
        print()
    # landmark counts per class (within 5 m)
    print('Median landmarks (objects) per class, within 5 m:')
    for st, g in d[inmap].groupby('set'):
        print(SETNAME.get(st, st), {k: f"{int(x['n'].median())} ({int(x['n_obj'].median())})"
                                    for k, x in g.groupby('cls')})
    # false answers on all queries (own out-of-map and control)
    print()
    for st, g in d.groupby('set'):
        acc = accept(g, 'final')
        lb = label(g, 'final', acc)
        print(st, 'queries', len(g), 'found', int((lb == 'found').sum()), 'near', int((lb == 'near').sum()),
              'wrong', int((lb == 'wrong').sum()), 'control', int((lb == 'control').sum()),
              'control queries', int((~g['own']).sum()), 'out-of-map (>15 m)', int((g['own'] & (g['dmin'] > 15)).sum()))


PROCS = {'final': {}, 'top10': {'top': 10}, 'top20': {'top': 20}, 'top50': {'top': 50}, 'other15': {'other': 15.0},
         'strata3': {'strata': 3}, 'strata5': {'strata': 5}, 'strata8': {'strata': 8}, 'pickF': {'pickF': True},
         'pickF10': {'pickF': True, 'top': 10}}
RULES = {   # name -> (procedure, accept kwargs)
    'final (S, G >= 3, F >= 3.7)': ('final', {}),
    'pick among first 10': ('top10', {}),
    'pick among first 20': ('top20', {}),
    'pick among first 50': ('top50', {}),
    'lead against places > 15 m': ('other15', {}),
    'G waived when F >= 5': ('final', {'waive': 5.0}),
    'G waived when F >= 6': ('final', {'waive': 6.0}),
    'G waived when F >= 6.25 (margin policy)': ('final', {'waive': 6.25}),
    'pick by F among first 5': ('pickF', {}),
    'pick by F among first 10': ('pickF10', {}),
    'pick by F among first 5, G waived when F >= 6': ('pickF', {'waive': 6.0}),
    'tails per landmark-count stratum (up to 3)': ('strata3', {}),
    'tails per landmark-count stratum (up to 5)': ('strata5', {}),
    'tails per landmark-count stratum (up to 8)': ('strata8', {}),
}


def table(d, rules, base='final (S, G >= 3, F >= 3.7)'):
    """Per rule and set: found / near / wrong / control answers, hard-query false answers (k of n)."""
    out = {}
    for name, (proc, kw) in rules.items():
        for st, g in d.groupby('set'):
            acc = accept(g, proc, **kw)
            lb = label(g, proc, acc)
            inmap = (g['own'] & (g['dmin'] <= 5.0)).to_numpy()
            hacc = accept(g, proc, hard=True, **kw) & inmap
            out.setdefault(name, {})[st] = dict(found=int((lb == 'found').sum()), near=int((lb == 'near').sum()),
                                                wrong=int((lb == 'wrong').sum()), control=int((lb == 'control').sum()),
                                                n_control=int((~g['own']).sum()),
                                                oom=int((acc & g['own'].to_numpy() & (g['dmin'] > 15).to_numpy()).sum()),
                                                n_oom=int((g['own'] & (g['dmin'] > 15)).sum()),
                                                hard=int(hacc.sum()), n_hard=int(inmap.sum()))
    sets = sorted(next(iter(out.values())))
    print('Entries: found / near / wrong, control answers c (of control queries), hard-query false answers h (of n).')
    print('| Rule | ' + ' | '.join(SETNAME.get(x, x) for x in sets) + ' | found gained | false gained |')
    print('|---|' + '---|' * (len(sets) + 2))
    b = out[base]
    for name, r in out.items():
        gain = sum(r[x]['found'] - b[x]['found'] for x in sets)
        fg = sum((r[x]['wrong'] + r[x]['control'] + r[x]['hard']) - (b[x]['wrong'] + b[x]['control'] + b[x]['hard'])
                 for x in sets)
        print(f'| {name} | ' + ' | '.join(
            f"{r[x]['found']} / {r[x]['near']} / {r[x]['wrong']}, c {r[x]['control']}/{r[x]['n_control']}, "
            f"h {r[x]['hard']}/{r[x]['n_hard']}" for x in sets) + f' | {gain:+d} | {fg:+d} |')
    return out


def cmd_variants(a):
    d = evaluate(a.tag, procs=PROCS)
    d.to_pickle(BIG / f'evalv_{a.tag}.pkl')
    res = table(d, RULES)
    (BIG / f'variants_{a.tag}.json').write_text(json.dumps(res, indent=1))


ACCKEY = {('mxs', 'Riverside03_own'): 'ours_u_Riverside01', ('mxs', 'Riverside03_control'): 'ours_u_DCC01',
          ('nclt', 'own'): 'lm_test2', ('nclt', 'control'): 'control_kitti00_lm_test2',
          ('rt_short', 'short'): 'rt_short_map', ('rt_glen', 'glen'): 'rt_glen_map'}


def views_acc(st, job, tag='accv'):
    if st == 'nclt_test':
        st = 'nclt'
    k = ACCKEY[(st, 'own' if st == 'nclt' and job.endswith('own') else 'control' if st == 'nclt' else job)]
    p = BIG / 'views' / tag / f'{k}.npz'
    if not p.exists():
        p = OBJ / f'{k}_accviews.npz'
    z = np.load(p)
    sp = z['r_split'] if 'r_split' in z.files else z['split']
    return dict(score=z['score'], t=z['t'], split=sp, pos=z['pos'], kf=z['kf'], view=z['view'], n=z['n'])


def window_drop_pos(V):
    """Per view the positions of the keyframes of its window (map_null.acc_views), padded with the view position."""
    import map_null as MN
    kfp = V['kf']
    W = np.repeat(V['pos'][:, None, :2], 8, axis=1).copy()
    for r, j in enumerate(V['view']):
        w = kfp[[int(j)] + list(MN.acc_views(kfp, int(j)))][:, :2]
        W[r, :min(len(w), 8)] = w[:8]
    return W


def simulate_w(sc, t, sp, W, drop=30.0, **kw):
    """simulate() with the window exclusion: hypotheses within `drop` m of any position in W (N, k, 2) removed."""
    d = np.min(np.hypot(t[:, :, None, 0] - W[:, None, :, 0], t[:, :, None, 1] - W[:, None, :, 1]), axis=2)
    sc = np.where(d > drop, sc, np.nan)
    return simulate(sc, t, sp, **kw)


def evaluate_acc(tag='acc', base='base'):
    """Accumulated queries (rec.py acc): decision with the statistics of the accumulated map views (window exclusion,
    at least 100 views), columns sa_, Sa, Ga, Fa, tea, rea, hard hSa, hGa, hFa; joined to the single-scan rows."""
    e = pd.read_pickle(BIG / f'eval_{base}.pkl')
    parts = []
    for d, H in load_rows(tag):
        st, job = d['set'].iloc[0], d['job'].iloc[0]
        V = views_acc(st, job)
        W = window_drop_pos(V)
        _, vs, vg, vo, vok = simulate_w(V['score'], V['t'], V['split'], W)
        tb, tl_, to = (tail_model(x[vok]) for x in (vs, vg, vo))
        T = np.array(d['truth'].tolist()).reshape(-1, 4, 4)
        tt, ty = T[:, :3, 3], np.arctan2(T[:, 1, 0], T[:, 0, 0])
        t, yaw, sp = H['t'], H['yaw'], H['split']
        te = np.linalg.norm(t - tt[:, None, :], axis=2)
        re_ = np.degrees(np.abs((yaw - ty[:, None] + np.pi) % (2 * np.pi) - np.pi))
        pick, s, g, o, ok = simulate(sp[..., 0], t, sp)
        r = np.arange(len(d))
        d['sa'] = s
        d['Sa'], d['Ga'], Oa = nl(s, tb), nl(g, tl_), nl(o, to)
        d['Fa'] = fisher(d['Sa'].to_numpy(), Oa)
        d['tea'] = np.where(ok, te[r, pick], np.inf)
        d['rea'] = np.where(ok, re_[r, pick], np.inf)
        d['nviews_a'] = int(vok.sum())
        _, hs, hg, ho, hok = simulate(sp[..., 0], t, sp, drop_pos=tt)
        d['hSa'], d['hGa'] = nl(hs, tb), nl(hg, tl_)
        d['hFa'] = np.where(hok, fisher(d['hSa'].to_numpy(), nl(ho, to)), 0.0)
        d['wall_a'] = d['wall']
        parts.append(d[['set', 'job', 'uid', 'sa', 'Sa', 'Ga', 'Fa', 'tea', 'rea', 'nviews_a', 'hSa', 'hGa', 'hFa',
                        'wall_a']])
    a = pd.concat(parts, ignore_index=True)
    return e.merge(a, on=['set', 'job', 'uid'], how='inner')


def accept_acc(d, hard=False, minv=100):
    h = 'h' if hard else ''
    S, G, F = (d[f'{h}{c}a'].to_numpy(float) for c in ('S', 'G', 'F'))
    return np.isfinite(d['sa'].to_numpy(float)) & (d['nviews_a'].to_numpy() >= minv) & (S >= 3) & (G >= 3) & (F >= 3.7)


def label_acc(d, acc):
    te, re_ = d['tea'].to_numpy(), d['rea'].to_numpy()
    lab = np.where(~acc, 'none', np.where((te <= FOUND_T) & (re_ <= FOUND_R), 'found',
                                          np.where(te <= NEAR_T, 'near', 'wrong')))
    return np.where(acc & ~d['own'].to_numpy(bool), 'control', lab)


def cmd_second(a):
    """Second look by the accumulated query (rec.py acc rows, its own map statistics and rule S, G >= 3 and
    F >= 3.7) only when the single scan is refused."""
    d = evaluate_acc(a.tag)
    d.to_pickle(BIG / f'eval_second_{a.tag}.pkl')
    a1 = accept(d, 'final')
    l1 = label(d, 'final', a1)
    aa = accept_acc(d)
    la = label_acc(d, aa)
    comb = np.where(l1 != 'none', l1, la)
    inmap = (d['own'] & (d['dmin'] <= 5.0)).to_numpy()
    h1 = accept(d, 'final', hard=True) & inmap
    ha = accept_acc(d, hard=True) & inmap
    # loss classes of the accumulated row (its own hypotheses and statistics)
    x = d.copy()
    for c in ('s', 'S', 'G', 'F', 'te', 're'):
        x[f'{c}_acc'] = d[{'s': 'sa', 'S': 'Sa', 'G': 'Ga', 'F': 'Fa', 'te': 'tea', 're': 'rea'}[c]]
    x['nviews'] = d['nviews_a']
    x['right_rank'] = -2      # not recorded per hypothesis here: b and c are reported together
    acc_ = accept(x, 'acc', minv=100)
    lb = label(x, 'acc', acc_)
    pr = (x['te_acc'] <= FOUND_T).to_numpy() & (x['re_acc'] <= FOUND_R).to_numpy()
    hyp = np.isfinite(x['s_acc'].to_numpy(float))
    S, G, F = (x[f'{c}_acc'].to_numpy(float) for c in ('S', 'G', 'F'))
    cl = np.where(lb == 'found', 'found', np.where(lb == 'near', 'e near', np.where(lb == 'wrong', 'wrong',
         np.where(~hyp, 'a no hypothesis', np.where(~pr, 'b/c pick not right', np.where(S < 3, 'd refused: S',
         np.where(G < 3, 'd refused: G', 'd refused: F')))))))
    print('Accumulated row, own queries within 5 m:')
    for st in sorted(d['set'].unique()):
        m = (d['set'] == st).to_numpy() & inmap
        print(SETNAME.get(st, st), int(m.sum()), pd.Series(cl[m]).value_counts().to_dict())
    print()
    print('| Set | queries | refused single (acc run) | single: found / near / wrong / control, hard | acc alone | '
          'single, then acc if refused | time per query: single / acc (s) |')
    print('|---|---|---|---|---|---|---|')
    for st in sorted(d['set'].unique()):
        m = (d['set'] == st).to_numpy()
        f = lambda L, h: ' / '.join(str(int((L[m] == k).sum())) for k in ('found', 'near', 'wrong', 'control')) + \
            f', h {int(h[m].sum())}/{int(inmap[m].sum())}'
        print(f"| {SETNAME.get(st, st)} | {int(m.sum())} | {int((l1[m] == 'none').sum())} | {f(l1, h1)} | {f(la, ha)} | "
              f"{f(comb, h1 | (~h1 & ha))} | {d.loc[m, 'wall'].mean():.4f} / {d.loc[m, 'wall_a'].mean():.4f} |")


def cmd_second_opt(a):
    """Second look by a re-run with other query options (rows and map views of tag `--second`) only when the
    single scan is refused; also the option for every query ('always')."""
    e = pd.read_pickle(BIG / f'eval_{a.tag}.pkl')
    sets = sorted({json.loads(str(np.load(f)['meta']))['set'] for f in (BIG / 'rows' / a.second).glob('*.npz')})
    v = evaluate(a.second, sets=sets, vtag=a.second)
    keep = ['set', 'job', 'uid', 's_final', 'S_final', 'G_final', 'F_final', 'te_final', 're_final', 'nviews',
            'hS_final', 'hG_final', 'hF_final', 'wall']
    v = v[keep].rename(columns={k: k + '_2' for k in keep[3:]})
    d = e[e['set'].isin(sets)].merge(v, on=['set', 'job', 'uid'], how='inner')
    a1 = accept(d, 'final')
    l1 = label(d, 'final', a1)
    d2 = d.copy()
    for k in keep[3:]:
        d2[k] = d[k + '_2']
    a2 = accept(d2, 'final')
    l2 = label(d2, 'final', a2)
    comb = np.where(l1 != 'none', l1, l2)
    inmap = (d['own'] & (d['dmin'] <= 5.0)).to_numpy()
    h1 = accept(d, 'final', hard=True) & inmap
    h2 = accept(d2, 'final', hard=True) & inmap
    print(f'second look: {a.second}')
    print('| Set | queries | single refused | single: found / near / wrong / control, hard | option always | '
          'single, then option if refused | time per query: single / option (s) |')
    print('|---|---|---|---|---|---|---|')
    for st in sets:
        m = (d['set'] == st).to_numpy()
        f = lambda L, h: ' / '.join(str(int((L[m] == k).sum())) for k in ('found', 'near', 'wrong', 'control')) + \
            f', h {int(h[m].sum())}/{int(inmap[m].sum())}'
        print(f"| {SETNAME.get(st, st)} | {int(m.sum())} | {int((l1[m] == 'none').sum())} | {f(l1, h1)} | {f(l2, h2)} | "
              f"{f(comb, h1 | h2)} | {d.loc[m, 'wall'].mean():.4f} / {d.loc[m, 'wall_2'].mean():.4f} |")


def acc_rows():
    """Stored accumulated rows: dict (set, seq, frame or stamp, own) -> (accepted by S, G; label at the pick; S; G)."""
    import pickle
    out = {}
    f = pickle.load(open('/home/leonard/git/ellipse-recog/data/work/demos/fp_audit/dev.pkl', 'rb'))
    f = f[f['row'] == 'ours_ufa']
    smap = {'dev_kitti': 'lc_kitti', 'dev_mulran_lc': 'lc_mulran', 'dev_mulran_xs': 'mxs', 'dev_nclt': 'nclt'}
    for r in f.itertuples():
        lab = {'true': 'found'}.get(r.lab_dev, r.lab_dev)
        out[(smap[r.set], str(r.seq), int(r.frame), bool(r.own))] = (bool(r.acc), lab, r.S, r.G)
    for key, st in (('rt_short_map', 'rt_short'), ('rt_glen_map', 'rt_glen')):
        for fn in sorted(Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full/runs_acc').glob(f'{key}__*.jsonl')):
            for x in fn.read_text().splitlines():
                r = json.loads(x)
                te, re_ = r.get('te', np.inf), r.get('re', np.inf)
                lab = 'none' if r['est'] is None else ('found' if te <= 2 and re_ <= 5 else 'near' if te <= 15 else 'wrong')
                if r['kind'] == 'control':
                    lab = 'control' if r['est'] is not None else 'none'
                out[(st, r['seq'], int(r['stamp']), r['kind'] != 'control')] = (bool(r['accept']), lab, r['S'], r['G'])
    return out


def cmd_second_acc(a):
    """Variant 'second look by the accumulated query': the accumulated answer (stored rows, its own frozen rule
    S, G >= 3 of docs/map_null.md section 15) only for queries whose single scan is refused."""
    d = pd.read_pickle(BIG / f'eval_{a.tag}.pkl')
    A = acc_rows()
    acc1 = accept(d, 'final')
    lab1 = label(d, 'final', acc1)
    res = []
    for st, g in d.groupby('set'):
        m = (d['set'] == st).to_numpy()
        keys = [(st, str(r.seq), int(r.stamp) if st.startswith('rt') else int(r.frame), bool(r.own))
                for r in g.itertuples()]
        got = [A.get(k) for k in keys]
        miss = sum(x is None for x in got)
        l1 = lab1[m]
        l2 = np.array(['none' if x is None or not x[0] else x[1] for x in got], object)
        comb = np.where(l1 != 'none', l1, l2)
        refused = (l1 == 'none')
        c = lambda L, k: int((L == k).sum())
        res.append((st, len(g), miss, int(refused.sum()), [c(l1, k) for k in ('found', 'near', 'wrong', 'control')],
                    [c(comb, k) for k in ('found', 'near', 'wrong', 'control')],
                    [c(l2, k) for k in ('found', 'near', 'wrong', 'control')]))
    print('| Set | queries | no stored acc row | single refused (acc run) | single: found / near / wrong / control | '
          'single, then acc if refused | acc alone |')
    print('|---|---|---|---|---|---|---|')
    for r in res:
        print(f'| {SETNAME.get(r[0], r[0])} | {r[1]} | {r[2]} | {r[3]} | ' + ' / '.join(map(str, r[4])) + ' | ' +
              ' / '.join(map(str, r[5])) + ' | ' + ' / '.join(map(str, r[6])) + ' |')


def cmd_acc(a):
    """Loss classes of the accumulated row from the stored rows (no rerun): car development sets (dev.pkl of the
    false-answer audit, pick label and S, G; F not available) and Road Trip short road / city route dev drives."""
    import pickle
    e = pd.read_pickle(BIG / f'eval_{a.tag}.pkl')
    dm = {}
    for r in e[['set', 'job', 'seq', 'frame', 'dmin', 'own']].itertuples():
        dm[(r.set, str(r.seq), int(r.frame), bool(r.own))] = r.dmin
    f = pickle.load(open('/home/leonard/git/ellipse-recog/data/work/demos/fp_audit/dev.pkl', 'rb'))
    f = f[f['row'] == 'ours_ufa']
    smap = {'dev_kitti': 'lc_kitti', 'dev_mulran_lc': 'lc_mulran', 'dev_mulran_xs': 'mxs', 'dev_nclt': 'nclt'}
    rows = []
    for st, g in f.groupby('set'):
        s2 = smap[st]
        d = g['own'].to_numpy(bool)
        dmin = np.array([dm.get((s2, str(r.seq), int(r.frame), bool(r.own)), np.nan) for r in g.itertuples()])
        inmap = d & (dmin <= 5.0)
        lab, acc = g['lab_dev'].to_numpy(object), g['acc'].to_numpy(bool)
        S, G = g['S'].to_numpy(float), g['G'].to_numpy(float)
        hyp = np.isfinite(g['s'].to_numpy(float))
        c = dict(found=acc & (lab == 'true'), a=~hyp, bc=hyp & ~acc & (lab != 'true'),
                 dS=hyp & ~acc & (lab == 'true') & (S < 3), dG=hyp & ~acc & (lab == 'true') & (S >= 3) & (G < 3),
                 e=acc & (lab == 'near'), wrong=acc & (lab == 'wrong'))
        rows.append([SETNAME[s2], int(inmap.sum()), int(np.isnan(dmin[d]).sum())] + [int((v & inmap).sum()) for v in c.values()])
    for key, st in (('rt_short_map', 'rt_short'), ('rt_glen_map', 'rt_glen')):
        rs = []
        for fn in sorted(Path('/media/leonard/T9/ellipse-recog/work/boreas_rt_full/runs_acc').glob(f'{key}__*.jsonl')):
            seq = fn.stem.split('__')[1]
            if st == 'rt_glen' and seq not in ('2024-12-03-10-24', '2025-02-15-16-58', '2025-09-22-13-16',
                                               '2024-12-10-12-07'):
                continue
            rs += [json.loads(x) for x in fn.read_text().splitlines()]
        g = pd.DataFrame(rs)
        inmap = (g['kind'] != 'control').to_numpy() & (g['d_map'].to_numpy(float) <= 5.0)
        acc = g['accept'].to_numpy(bool)
        te = g['te'].to_numpy(float)
        re_ = g['re'].to_numpy(float)
        right = (te <= 2) & (re_ <= 5)
        hyp = g['est'].notna().to_numpy()
        S, G = g['S'].to_numpy(float), g['G'].to_numpy(float)
        c = dict(found=acc & right, a=~hyp, bc=hyp & ~acc & ~right, dS=hyp & ~acc & right & (S < 3),
                 dG=hyp & ~acc & right & (S >= 3) & (G < 3), e=acc & ~right & (te <= 15), wrong=acc & (te > 15))
        rows.append([SETNAME[st], int(inmap.sum()), 0] + [int((v & inmap).sum()) for v in c.values()])
    print('| Set | in-map queries | (no dmin) | found | a no hypothesis | b/c pick not right, refused | d refused: S | '
          'd refused: G | e near | wrong |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print('| ' + ' | '.join(map(str, r)) + ' |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['loss', 'variants', 'acc', 'second_acc', 'second', 'second_opt'])
    ap.add_argument('--second', default='')
    ap.add_argument('--tag', default='base')
    a = ap.parse_args()
    {'loss': cmd_loss, 'acc': cmd_acc, 'variants': cmd_variants, 'second_acc': cmd_second_acc,
     'second': cmd_second, 'second_opt': cmd_second_opt}[a.cmd](a)


if __name__ == '__main__':
    main()
