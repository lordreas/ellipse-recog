"""False-answer audit (docs/fp_audit.md): the object statistic O of candidate "second landmark type" from the
outputs of objcount.py; offline decision S >= 3, G >= 3 and O >= a_o (O = -log10 of the chance that the best wrong
place of the map reaches the object count; tail model of the frozen rule on the map views' object counts at their
simulated pick)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
import fp_frames as F  # noqa: E402
import map_null as MN  # noqa: E402

OBJ = F.OUT / 'obj'


def view_sample(key, drop=30.0, top=5):
    """Per view at its simulated pick (first `top` hypotheses beyond `drop`, best total count): b, lead, o, c."""
    z = np.load(OBJ / f'{key}_views.npz')
    out = []
    for sc, t, p, sp in zip(z['score'], z['t'], z['pos'], z['split']):
        d = np.hypot(*(t[:, :2] - p[:2]).T)
        ok = np.isfinite(sc) & (d > drop)
        s, tt, ss = sc[ok][:top], t[ok][:top], sp[ok][:top]
        if not len(s):
            continue
        i = int(np.argmax(s))
        o = np.hypot(*(tt[:, :2] - tt[i, :2]).T) > 5.0
        o[i] = False
        out.append((s[i], s[i] - (s[o].max() if o.any() else 0.0), ss[i, 1], ss[i, 2]))
    return np.array(out)


def tail(key):
    v = view_sample(key)
    return MN.tail_model(v[:, 2])


def O(o, t):
    return -np.log10(MN.tail_p(np.asarray(o, float), t))


def rt_rows(key):
    """Single-scan rows of a Road Trip route joined with the split counts (columns o, c)."""
    f = F.load()
    f = f[(f['mkey'] == key) & (f['row'] == 'ours_uf')].copy()
    parts = []
    for q, g in f.groupby('seq'):
        p = OBJ / f'{key}__{q}_q.npy'
        if not p.exists():
            continue
        a = np.load(p)
        m = pd.DataFrame(dict(frame=a[:, 0].astype(int), o=a[:, 6], c=a[:, 7], s_rerun=a[:, 3]))
        parts.append(g.merge(m, on='frame', how='left'))
    return pd.concat(parts, ignore_index=True)


def view_sample_files(paths, drop=30.0, top=5, window=False):
    """view_sample over several map-only files (pooled), with the window exclusion of the accumulated views."""
    out = []
    for p in paths:
        z = np.load(p)
        kfp = z['kf']
        for j, sc, t, pp, sp in zip(z['view'], z['score'], z['t'], z['pos'], z['split']):
            if window:
                w = kfp[[int(j)] + MN.acc_views(kfp, int(j))][:, :2]
                d = np.min(np.hypot(t[:, None, 0] - w[None, :, 0], t[:, None, 1] - w[None, :, 1]), axis=1)
            else:
                d = np.hypot(*(t[:, :2] - pp[:2]).T)
            ok = np.isfinite(sc) & (d > drop)
            s, tt, ss = sc[ok][:top], t[ok][:top], sp[ok][:top]
            if not len(s):
                continue
            i = int(np.argmax(s))
            o = np.hypot(*(tt[:, :2] - tt[i, :2]).T) > 5.0
            o[i] = False
            out.append((s[i], s[i] - (s[o].max() if o.any() else 0.0), ss[i, 1], ss[i, 2]))
    return np.array(out)


DEVQ = {'dev_mulran_xs': [('mulran_xs__runs__ours_uf__Riverside03_own.npy', 'Riverside03', True, 'ours_u_Riverside01'),
                          ('mulran_xs__runs__ours_uf__Riverside03_control.npy', 'Riverside03', False, 'ours_u_DCC01')],
        'dev_nclt': [('nclt_xs__runs__ours_uf__2012-05-26_own.npy', '2012-05-26', True, 'lm_test2'),
                     ('nclt_xs__runs__ours_uf__2012-08-20_own.npy', '2012-08-20', True, 'lm_test2'),
                     ('nclt_xs__runs__ours_uf__2012-05-26_control.npy', '2012-05-26', False, 'control_kitti00_lm_test2'),
                     ('nclt_xs__runs__ours_uf__2012-08-20_control.npy', '2012-08-20', False, 'control_kitti00_lm_test2')]}


def dev_rows(st):
    """Single-scan development rows of set st with o, c and O (object statistic of the query's map)."""
    d = F.load('dev')
    d = d[(d['set'] == st) & (d['row'] == 'ours_uf')].copy()
    d['o'], d['O'], d['c'], d['C'] = np.nan, 0.0, np.nan, 0.0
    if st in DEVQ:
        for fn, seq, own, key in DEVQ[st]:
            p = OBJ / ('dev__' + fn)
            if not p.exists():
                continue
            a = np.load(p)
            v = view_sample_files([OBJ / f'{key}_views.npz'])
            t, tc = MN.tail_model(v[:, 2]), MN.tail_model(v[:, 3])
            o = dict(zip(a[:, 0].astype(int), a[:, 6]))
            c = dict(zip(a[:, 0].astype(int), a[:, 7]))
            m = (d['seq'] == seq) & (d['own'] == own)
            d.loc[m, 'o'] = [o.get(int(x), np.nan) for x in d.loc[m, 'frame']]
            d.loc[m, 'c'] = [c.get(int(x), np.nan) for x in d.loc[m, 'frame']]
            d.loc[m, 'O'] = O(d.loc[m, 'o'].fillna(-np.inf), t)
            d.loc[m, 'C'] = O(d.loc[m, 'c'].fillna(-np.inf), tc)
        return d
    data = 'kitti' if st == 'dev_kitti' else 'mulran'
    for seq in d['seq'].unique():
        root = OBJ / 'lc' / data / str(seq)
        if not (root / 'done').exists():
            continue
        vf = sorted(root.glob('*_views.npz'))
        blk = {int(p.name.split('_b')[-1][:3]): p for p in vf}
        for qf in sorted(root.glob('q_b*.npy')):
            b = int(qf.stem[3:])
            a = np.load(qf)
            v = view_sample_files([p for k, p in blk.items() if k <= b])
            if len(v) < 20:
                continue
            t, tc = MN.tail_model(v[:, 2]), MN.tail_model(v[:, 3])
            o = dict(zip(a[:, 0].astype(int), a[:, 6]))
            c = dict(zip(a[:, 0].astype(int), a[:, 7]))
            m = (d['seq'] == seq) & d['own'] & d['frame'].isin(list(o))
            d.loc[m, 'o'] = [o[int(x)] for x in d.loc[m, 'frame']]
            d.loc[m, 'c'] = [c[int(x)] for x in d.loc[m, 'frame']]
            d.loc[m, 'O'] = O(d.loc[m, 'o'].fillna(-np.inf), t)
            d.loc[m, 'C'] = O(d.loc[m, 'c'].fillna(-np.inf), tc)
    return d


def fisher(*L):
    """Combined -log10 p of independent tests given as -log10 p values (Fisher's method for two tests:
    p = q (1 - ln q), q = product of the p values)."""
    x = np.sum(L, axis=0) * np.log(10)
    return -np.log10(np.exp(-x) * (1 + x))


def tails_of(paths, window=False):
    v = view_sample_files(paths, window=window)
    return dict(b=MN.tail_model(v[:, 0]), l=MN.tail_model(v[:, 1]), o=MN.tail_model(v[:, 2]),
                c=MN.tail_model(v[:, 3]), V=len(v))


def acc_rows(key):
    """Accumulated rows of a Road Trip route (the false answers and the sample of objcount.py accqueries) with o, c,
    O and the tails of the accumulated map views (window exclusion)."""
    f = F.load()
    f = f[(f['mkey'] == key) & (f['row'] == 'ours_ufa')]
    a = np.load(OBJ / f'{key}_accq.npy')
    m = pd.DataFrame(dict(stamp=a[:, 1].astype(np.int64), o=a[:, 6], c=a[:, 7], s_rerun=a[:, 3]))
    x = f.merge(m, on='stamp', how='inner')
    T = tails_of([OBJ / f'{key}_accviews.npz'], window=True)
    x['O'] = O(x['o'].fillna(-np.inf), T['o'])
    return x, T
