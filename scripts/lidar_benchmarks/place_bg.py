"""Place background of the count rule (docs/place_background.md; development sets of docs/unified_method.md only).

Map-only step (``bg``): every view of a map (the map landmarks that its keyframe observed, in the keyframe frame) is a
virtual query against the same map with the engine of U (list of 50, option lmrule test2 with top = 50). The
hypotheses within 30 m of the view's own pose are dropped; the test2 counts of the others are counts at wrong places.
Loop closure (block-causal maps): each view runs once, against the first block map that holds it; the background of a
block map pools the views of that map and of the earlier block maps (all are part of it). No query, no ground truth.

Evaluation (``eval``): the stored development scores of U (u_eval.py loaders) judged against the background of the
map that each query used: variant M (map level), variant P (place level), both also as shares of the landmark count.

  place_bg.py bg --data kitti|mulran|nclt|spires
  place_bg.py report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'spires'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402

OUT = Dm.OUT / 'place_bg'
DROP = 30.0          # hypotheses within this of the view's own pose are not counted (same place)
TOP = 5              # the rule's candidates
SPIRES_SITES = ('christ-church', 'keble-college', 'observatory-quarter')   # tuning sites only
SPIRES_SPEC = 'objects+topview@r03'


def key(wd: Path) -> str:
    return wd.parent.name if wd.name == 'map' else wd.name


# ---- maps --------------------------------------------------------------------------------------------------------
def views(wd: Path):
    """Views of a map: list of (landmark indices, keyframe pose) from the observations stored with the map."""
    z = np.load(wd / 'landmarks.npz')
    kf, ok, ow = z['keyframes'], z['obs_kf'], z['obs_owner']
    o = np.argsort(ok, kind='stable')
    ends = np.searchsorted(ok[o], np.arange(len(kf) + 1))
    return z, [(np.unique(ow[o[ends[j]:ends[j + 1]]]), kf[j]) for j in range(len(kf))]


def lc_block_maps(D, seq, method='ours_u'):
    """[(block, wd or None)] for every block of a loop-closure run (the reuse rule of lc.block_map)."""
    root = L.out_root(D.name)
    P = D.poses(seq)
    n = D.n(seq)
    out, prev = [], None
    for b in range((n + L.BLOCK - 1) // L.BLOCK):
        lim = L.block_limit(D, seq, b)
        if lim <= 0:
            out.append((b, None))
            continue
        nk = len(Dm.keyframes(P, np.arange(lim)))
        if prev is not None and prev[1] == nk:
            out.append((b, prev[0]))
            continue
        wd = root / 'maps' / method / f'{method}_{seq}_b{b:03d}' / 'map'
        wd = wd if (wd / '.built').exists() else None
        prev = (wd, nk)
        out.append((b, wd))
    return out


def last_block_map(D, seq, method='ours_u'):
    b = (D.n(seq) + L.BLOCK - 1) // L.BLOCK - 1
    return L.out_root(D.name) / 'maps' / method / f'{method}_{seq}_b{b:03d}' / 'map'


def map_list(data):
    """Map groups: list of lists of map folders; within a group the maps are nested (block-causal)."""
    if data in ('kitti', 'mulran'):
        import lc_eval as LE
        D = Dm.dataset(data)
        groups = []
        for s in LE.dev_seqs(D):
            groups.append([wd for _, wd in lc_block_maps(D, s) if wd is not None])
            if data == 'kitti':
                groups.append([last_block_map(D, D.CONTROL[s])])
        if data == 'mulran':
            import xs as X
            mr = X.out_root('mulran') / 'maps' / 'ours_u'
            groups.append([mr / 'ours_u_Riverside01' / 'map'])
            cd, cs = X.control_map(D, 'Riverside03')
            groups.append([mr / f'ours_u_{cs}' / 'map'])
        out, seen = [], set()
        for g in sorted(groups, key=len, reverse=True):      # a control map that is also a block map: its group
            g = list(dict.fromkeys(g))
            if not set(g) <= seen:
                seen.update(g)
                out.append(g)
        return out
    if data == 'nclt':
        r = Dm.OUT / 'nclt_diag' / 'lm_test2'
        return [[r / 'map'], [r / 'control_kitti00_lm_test2' / 'map']]
    import cand_cover as CC
    return [[CC.build_map(SPIRES_SPEC, s, 'v5sub')] for s in SPIRES_SITES]


def method(data):
    if data == 'spires':
        import tomllib
        import tls_e2e as E
        from ellipse_recog.api import make_method
        cfg = tomllib.loads(E.CONFIG.read_text())['methods'][E.TRI]
        cfg = E._deep_merge(cfg, {'engine': {'groups': 50}})
        rule = tomllib.loads((Dm.REPO / 'configs' / 'spires' / 'lmrules.toml').read_text())['rows']['r3_C']['lmrule']
        p = dict(cfg, lmrule=dict(rule, theta=-1e9, margin=-1e9, top=50))
        return make_method(p.pop('method'), p)
    m = L.unified('ours_u', data).m
    m.lmrule['top'] = 50
    return m


def cmd_bg(a):
    from ellipse_recog.landmarks.base import Landmarks
    (OUT / 'bg' / a.data).mkdir(parents=True, exist_ok=True)
    m = method(a.data)
    kind = SPIRES_SPEC if a.data == 'spires' else 'objects_topview'
    log = []
    for g in map_list(a.data):
        done = 0
        for wd in g:
            f = OUT / 'bg' / a.data / (key(wd) + '.npz')
            if f.exists():
                done = int(np.load(f)['n_views'])
                continue
            t0 = time.perf_counter()
            m.load_map(wd)
            t_load = time.perf_counter() - t0
            z, V = views(wd)
            rows = []
            t1 = time.perf_counter()
            for j in range(done, len(V)):
                idx, T = V[j]
                if len(idx) < 10:
                    continue
                x = (z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]
                tag = z['tag'][idx].astype(np.int8) if 'tag' in z.files else None
                lm = Landmarks(x.astype(np.float32), z['saliency'][idx].astype(np.float32),
                               z['size'][idx].astype(np.float32), {}, kind, 0.0, tag)
                m._frame_uid = f'bg_{wd.parent.name}_{j}'
                est = m._localize_vote(x, lm, {})
                d = est.debug
                if 'lm_score' not in d:
                    continue
                sc, t = np.asarray(d['lm_score'], float), np.asarray(d['lm_t'], float).reshape(-1, 3)
                rows.append(dict(view=j, n=len(idx), pos=T[:3, 3].copy(), score=sc, t=t))
            dt = time.perf_counter() - t1
            k = 50
            np.savez(f, n_views=len(V), view=np.array([r['view'] for r in rows], int),
                     n=np.array([r['n'] for r in rows], int), pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
                     score=np.array([np.pad(r['score'], (0, k - len(r['score'])), constant_values=np.nan)
                                     for r in rows]).reshape(-1, k),
                     t=np.array([np.pad(r['t'], ((0, k - len(r['t'])), (0, 0)), constant_values=np.nan)
                                 for r in rows]).reshape(-1, k, 3),
                     kf=z['keyframes'][:, :3, 3])
            log.append(dict(map=wd.parent.name, views=len(V), run=len(rows), load_s=t_load, query_s=dt))
            print(f'{wd.parent.name}: {len(rows)} views in {dt:.1f} s (load {t_load:.1f} s)', flush=True)
            done = len(V)
    p = OUT / f'bg_cost_{a.data}.json'
    old = json.loads(p.read_text()) if p.exists() else []
    p.write_text(json.dumps(old + log, indent=1))


# ---- background statistics ---------------------------------------------------------------------------------------
def bg_samples(data, wd):
    """Wrong-place samples of the map wd (its own views and those of the earlier maps of its group).
    Returns dict: c (all wrong counts), cn (shares), place (nearest keyframe of wd), best / lead / n per view
    (the rule simulated on the first TOP wrong hypotheses of each view), kf (keyframe positions of wd)."""
    g = next(g for g in map_list(data) if wd in g)
    zs = [np.load(OUT / 'bg' / data / (key(w) + '.npz')) for w in g[:g.index(wd) + 1]]
    kf = zs[-1]['kf']
    from scipy.spatial import cKDTree
    tree = cKDTree(kf[:, :2])
    c, cn, place, best, lead, nv = [], [], [], [], [], []
    for z in zs:
        for sc, t, p, n in zip(z['score'], z['t'], z['pos'], z['n']):
            ok = np.isfinite(sc) & (np.hypot(*(t[:, :2] - p[:2]).T) > DROP)
            s, tt = sc[ok], t[ok]
            if not len(s):
                continue
            c.append(s)
            cn.append(s / n)
            place.append(tree.query(tt[:, :2])[1])
            s5, t5 = s[:TOP], tt[:TOP]
            i = int(np.argmax(s5))
            o = np.hypot(*(t5[:, :2] - t5[i, :2]).T) > 5.0
            o[i] = False
            best.append(s5[i])
            lead.append(s5[i] - (s5[o].max() if o.any() else 0.0))
            nv.append(n)
    return dict(c=np.concatenate(c), cn=np.concatenate(cn), place=np.concatenate(place), best=np.array(best),
                lead=np.array(lead), n=np.array(nv, float), kf=kf, tree=tree)


class Background:
    """Map and place statistics of every map of the development sets (cached per map folder)."""
    MIN_PLACE = 20                    # places with fewer samples use the map values
    PLACE_R = 10.0                    # samples of a place: wrong hypotheses within this of the place (m)

    def __init__(self):
        self.cache = {}

    def get(self, data, wd):
        key = str(wd)
        if key not in self.cache:
            b = bg_samples(data, wd)
            st = dict(kf=b['kf'], tree=b['tree'])
            for form, c, best, lead in (('c', b['c'], b['best'], b['lead']),
                                        ('cn', b['cn'], b['best'] / b['n'], b['lead'] / b['n'])):
                st[form] = dict(max=float(best.max()), q99=float(np.quantile(best, 0.99)),
                                q90=float(np.quantile(best, 0.9)), lead_max=float(lead.max()),
                                lead_q99=float(np.quantile(lead, 0.99)), mean=float(c.mean()),
                                sd=float(c.std() + 1e-9), q99_all=float(np.quantile(c, 0.99)),
                                samples=len(c), views=len(best))
                # per place: samples of the wrong hypotheses within PLACE_R of the place (keyframe)
                from scipy.spatial import cKDTree
                pos = np.concatenate([b['kf'][b['place']]])            # nearest keyframe of each sample
                del pos
                cnt = np.bincount(b['place'], minlength=len(b['kf']))
                s1 = np.bincount(b['place'], weights=c, minlength=len(b['kf']))
                s2 = np.bincount(b['place'], weights=c * c, minlength=len(b['kf']))
                # pool over the places within PLACE_R (sum of the per-keyframe sums)
                nb = cKDTree(b['kf'][:, :2]).query_ball_point(b['kf'][:, :2], self.PLACE_R)
                N = np.array([cnt[i].sum() for i in nb], float)
                S1 = np.array([s1[i].sum() for i in nb])
                S2 = np.array([s2[i].sum() for i in nb])
                mu = np.where(N > 0, S1 / np.maximum(N, 1), 0.0)
                sd = np.sqrt(np.maximum(S2 / np.maximum(N, 1) - mu * mu, 0.0))
                mx = np.full(len(b['kf']), -np.inf)
                np.maximum.at(mx, b['place'], c)
                MX = np.array([mx[i].max() for i in nb])
                few = N < self.MIN_PLACE
                st[form + '_place'] = dict(mean=np.where(few, st[form]['mean'], mu),
                                           sd=np.where(few, st[form]['sd'], np.maximum(sd, 0.5 if form == 'c' else 0.005)),
                                           max=np.where(few, st[form]['q99_all'], MX), few=few)
            self.cache[key] = st
        return self.cache[key]


# ---- the development rows with the map of every query --------------------------------------------------------------
def dev_rows():
    import lc_eval as LE
    import u_eval as U
    import xs as X
    import xs_eval as XE
    out = {}
    for name in ('kitti', 'mulran'):
        D = Dm.dataset(name)
        root = L.out_root(name)
        parts = []
        for s in LE.dev_seqs(D):
            bm = dict(lc_block_maps(D, s))
            d = LE.load(root, 'ours_u', s, 'lc', 'main')
            d = LE.score_rows(D, d)
            f = U._frame_rows(d, LE.classes(d), 'lc', float(d['R'].iloc[0]))
            f['wd'] = [bm.get(int(b)) for b in d['block']]
            f['est'] = list(d['est'])
            parts.append(f)
            c = LE.control_run(D, root, 'ours_u', s)
            c = LE.score_rows(D, c, 'main')
            f = U._frame_rows(c, LE.classes(c), 'control')
            if name == 'kitti':
                f['wd'] = [last_block_map(D, mq) for mq in c['map']]
            else:
                cd, cs = X.control_map(D, s)
                f['wd'] = X.out_root('mulran') / 'maps' / 'ours_u' / f'ours_u_{cs}' / 'map'
            f['est'] = list(c['est'])
            parts.append(f)
        if name == 'mulran':
            d = XE.score_rows(D, XE.load(X.out_root('mulran'), 'ours_u', 'Riverside03', 'own'))
            f = U._frame_rows(d, XE.classes(d, None), 'xs')
            f['wd'] = X.out_root('mulran') / 'maps' / 'ours_u' / 'ours_u_Riverside01' / 'map'
            f['est'] = list(d['est'])
            parts.append(f)
        out[name] = pd.concat(parts, ignore_index=True)
    # NCLT: lm_test2 rows (u_eval.nclt_data order: own, then control)
    import nclt_lmeval as NE
    repo, Dm.REPO = Dm.REPO, Dm.MAIN          # the landmark cache of the NCLT runs is in the main checkout
    try:
        f = U.nclt_data()
    finally:
        Dm.REPO = repo
    raw = [dict(json.loads(x), kind=k) for k in ('own', 'control')
           for x in open(NE.ROOT / 'lm_test2' / f'2012-05-26_2012-08-20_{k}.jsonl')]
    r = NE.ROOT / 'lm_test2'
    f['wd'] = [r / 'map' if q['kind'] == 'own' else r / 'control_kitti00_lm_test2' / 'map' for q in raw]
    f['est'] = [q['est'] for q in raw]
    out['nclt'] = f
    # Spires tuning (variant C, list of 50): the position of the picked hypothesis; the map of the site
    import cand_cover as CC
    import tls_lmrules as T
    Ls = T.lists('C')
    S = pd.read_pickle(T.D.DENSE / 'r10_C.pkl')
    s, g, lab, pick = T.candidates_t2(Ls, S, ('excess', '03'), 'b')
    f = U.spires_data()
    f['wd'] = [CC.build_map(SPIRES_SPEC, ms, 'v5sub') for ms in Ls['map_site']]
    f['est'] = [None if p < 0 else np.asarray(q['t'])[p] for q, p in zip(Ls.to_dict('records'), pick)]
    out['spires'] = f
    for k, f in out.items():
        f['n'] = f['n'].astype(float)
        f['wd'] = ['None' if (w is None or isinstance(w, float)) else str(w) for w in f['wd']]
    return out


def pos_of(e):
    if e is None or (isinstance(e, float) and np.isnan(e)):
        return None
    e = np.asarray(e, float)
    return e.reshape(4, 4)[:3, 3] if e.size == 16 else e[:3]


def normalise(data, f, bg: Background):
    """Columns of every variant: score and lead relative to the background of the query's map."""
    cols = {k: np.full(len(f), -np.inf) for k in
            ('Ma_s', 'Ma_g', 'Mr_s', 'Mr_g', 'Man_s', 'Man_g', 'Pz_s', 'Pz_g', 'Pq_s', 'Pq_g', 'Pzn_s', 'Pzn_g')}
    for wd, idx in f.groupby(f['wd'].astype(str)).groups.items():
        if wd == 'None':
            continue
        st = bg.get(data, Path(wd))
        sub = f.loc[idx]
        s, g, n = sub['s'].to_numpy(float), sub['g'].to_numpy(float), sub['n'].to_numpy(float)
        sn, gn = s / n, g / n
        M, Mn = st['c'], st['cn']
        ii = np.asarray(idx)
        cols['Ma_s'][ii], cols['Ma_g'][ii] = s - M['max'], g - M['lead_max']
        cols['Mr_s'][ii], cols['Mr_g'][ii] = s / max(M['max'], 1.0), g / max(M['lead_max'], 1.0)
        cols['Man_s'][ii], cols['Man_g'][ii] = sn - Mn['max'], gn - Mn['lead_max']
        k = np.array([st['tree'].query(p[:2])[1] if p is not None else 0
                      for p in map(pos_of, sub['est'])])
        P, Pn = st['c_place'], st['cn_place']
        cols['Pz_s'][ii] = (s - P['mean'][k]) / P['sd'][k]
        cols['Pz_g'][ii] = g / P['sd'][k]
        cols['Pq_s'][ii] = s / np.maximum(P['max'][k], 1.0)
        cols['Pq_g'][ii] = g / np.maximum(P['max'][k], 1.0)
        cols['Pzn_s'][ii] = (sn - Pn['mean'][k]) / Pn['sd'][k]
        cols['Pzn_g'][ii] = gn / Pn['sd'][k]
    for k, v in cols.items():
        v[~np.isfinite(f['s'].to_numpy(float))] = -np.inf
        f[k] = v
    return f


# variant: (score col, lead col, lead grid, theta margin)
VARIANTS = {
    'M add (c - B_max, g - L_max)': ('Ma_s', 'Ma_g', (-40, -30, -20, -10, -5, 0, 5), 2.0),
    'M ratio (c / B_max, g / L_max)': ('Mr_s', 'Mr_g', (0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0), 0.05),
    'M share (c/n - B_max/n, g/n - L/n)': ('Man_s', 'Man_g', (-0.2, -0.1, -0.05, 0, 0.02, 0.05), 0.01),
    'P z ((c - mean_k) / sd_k, g / sd_k)': ('Pz_s', 'Pz_g', (0, 0.5, 1, 2, 3, 5, 8), 0.5),
    'P quantile (c / max_k, g / max_k)': ('Pq_s', 'Pq_g', (0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0), 0.05),
    'P z share (c/n, g/n per place)': ('Pzn_s', 'Pzn_g', (0, 0.5, 1, 2, 3, 5, 8), 0.5),
}
NAMES = {'kitti': 'KITTI', 'mulran': 'MulRan', 'nclt': 'NCLT', 'spires': 'Spires'}


def calibrate(f, sc, gc, grid, margin):
    import tls_lmrules as T
    th, de, _, _ = T.calibrate(f[sc].to_numpy(float), f[gc].to_numpy(float), f['lab'].to_numpy(object), grid,
                               margin, np.ones(len(f), bool))
    return float(th), float(de)


def apply(f, sc, gc, th, de):
    import u_eval as U
    d = f.copy()
    d['s'], d['g'] = f[sc], f[gc]
    return U.evaluate(d, th, de)


def short(o):
    p = o['p']
    return (f"{p['tp_place'] if p['tp_place'] is not None else '-'} / {p['tp_pose']} ({p['wrong']}); "
            f"{o['true']} / {o['near']} / {o['wrong']}, {o['control']}")


def cmd_eval(a):
    import u_eval as U
    bg = Background()
    rows = dev_rows()
    for k in rows:
        rows[k] = normalise(k, rows[k], bg)
    res = dict(background={}, reference={}, variants={})
    for k, f in rows.items():                      # background table (counts c of wrong places, per map group)
        maps = sorted(set(f['wd']) - {'None'})
        own = [m for m in maps if 'control' not in m and 'DCC' not in m]
        best = np.concatenate([bg_samples(k, Path(m))['best'] for m in own[-1:]] if k in ('kitti',) else
                              [bg_samples(k, Path(m))['best'] for m in own])
        st = [bg.get(k, Path(m))['c'] for m in own]
        res['background'][k] = dict(maps=len(maps), best_q50=float(np.median(best)), best_q90=float(np.quantile(best, .9)),
                                    best_q99=float(np.quantile(best, .99)), best_max=float(best.max()),
                                    B_max_range=[min(s['max'] for s in st), max(s['max'] for s in st)],
                                    L_max_range=[min(s['lead_max'] for s in st), max(s['lead_max'] for s in st)],
                                    n_view_median=float(np.median(np.concatenate([bg_samples(k, Path(m))['n'] for m in own]))),
                                    n_query_median=float(f.loc[f['own'], 'n'].median()))
        th, de = U.calibrate(f)
        res['reference'][k] = dict(theta=th, delta=de, result=short(U.evaluate(f, th, de)))
    for v, (sc, gc, grid, mg) in VARIANTS.items():
        allf = pd.concat(rows.values(), ignore_index=True)
        th, de = calibrate(allf, sc, gc, grid, mg)
        r = dict(theta=th, delta=de, per={NAMES[k]: short(apply(f, sc, gc, th, de)) for k, f in rows.items()},
                 lodo={})
        for k, f in rows.items():
            rest = pd.concat([x for kk, x in rows.items() if kk != k], ignore_index=True)
            t2, d2 = calibrate(rest, sc, gc, grid, mg)
            o = apply(f, sc, gc, t2, d2)
            r['lodo'][NAMES[k]] = dict(theta=t2, delta=d2, result=short(o),
                                       passed=o['wrong'] == 0 and o['control'] == 0)
        res['variants'][v] = r
    print(json.dumps(res, indent=1))
    (OUT / 'eval.json').write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('bg')
    b.add_argument('--data', required=True, choices=('kitti', 'mulran', 'nclt', 'spires'))
    sp.add_parser('report')
    a = ap.parse_args()
    {'bg': cmd_bg, 'report': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
