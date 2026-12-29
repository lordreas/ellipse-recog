"""Indoor funnel audit (ORACLE; round 2 of the Spires front-end study, agent indoor): why the true place of the indoor
tuning queries of candidate mb_g3o23sv does not reach the hypothesis list and the answer.

Reads the ground truth (an audit, nothing is chosen on it). Changes no engine value: the engine rules are replayed on
the processor with the values of ours_uf_car (configs/lidar_benchmarks/unified.toml, read through
final_spires.method_params) and the stored map tuples of the engine cache of mb_g3o23sv.

Per query (stored landmarks of the runner, levelled by the candidate's vertical; stored maps of mb_g3o23sv):
  1. landmarks: per tag; repeatable at the true pose (map landmark of the same tag within 0.3 m, 3D and horizontal);
     the test-2 score s of the count check at the true pose (core/lmrules rule: one-to-one assignment within the gate,
     count within 0.3 m minus the mean over the 8 moved copies) beside the level of s of the map.
  2. triples: the query triples of the engine rule (core.tuples.query_pool, largest span first, query_cap); true
     triples (three landmarks repeatable in 3D, three distinct map partners); their map triple formed by the map rule
     (core.tuples.map_tuples over the map views), kept by the selection (engine cache = map_select cap_random 0.2);
     keys within hash_radius (5-D Euclidean, any valid ordering of the query triple: core.triples.variants rule).
  3. votes: every key match of every query triple (lookup radius), 3-pair rigid fit (rms <= fit_radius), bins of
     (x, y, z, heading) of vote_cell and vote_angle on two grids (shift 0 and 0.5), distinct-pair votes, bin selection
     with suppression (core/votes.select_bins) with a long list (LONG); rank of the first selected bin within one step
     of the true pose.
  4. classes and tables (report).

  run    [--limit N] [--workers 3]     -> <OUT>/funnel.pkl
  check  (stored run against the replay: in-list flag, s at the stored pick)
  report -> tables on stdout
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fe_run as R  # noqa: E402

CAND = 'mb_g3o23sv'
OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/r2_indoor')
LONG = 1000
N_OUT = 300
SITE = {'christ-church': 'CC', 'keble-college': 'KC', 'observatory-quarter': 'OQ'}
G = {}          # per site structures (filled by load_site in each worker)


def ecfg():
    from ellipse_recog.core.engine import config_from_dict
    return config_from_dict(R.FS.method_params()['engine'])


def lmrule_opts():
    from ellipse_recog.core.lmrules import parse
    return parse(dict(R.FS.method_params()['lmrule']))


def tkey(t, n):
    t = np.sort(np.asarray(t, np.int64), axis=1)
    return (t[:, 0] * n + t[:, 1]) * n + t[:, 2]


def load_site(site):
    from scipy.spatial import cKDTree
    from ellipse_recog.core.tuples import map_tuples
    from ellipse_recog.methods.ours_gpu import engine_cache_file
    FS = R.FS
    cfg = ecfg()
    wd = FS.map_dir(site, 'sub')
    z = np.load(wd / 'landmarks.npz')
    xm, tag = z['xyz'].astype(np.float64), z['tag'].astype(int)
    e = np.load(engine_cache_file(wd, cfg, {'rule': 'cap_random', 'drop': 0.2}), allow_pickle=True)
    if not np.array_equal(e['x'], xm):
        raise ValueError('engine cache and landmarks differ')
    tup, hsh = e['tuples'].astype(np.int64), e['hashes'].astype(np.float64)
    vl = e['views_len']
    vf = e['views_flat']
    ends = np.cumsum(vl)
    views = [vf[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends)]
    full, _ = map_tuples(xm, views, cfg)
    n = len(xm)
    G[site] = dict(xm=xm, tag=tag, tup=tup, hsh=hsh, htree=cKDTree(hsh), sel_keys=np.sort(tkey(tup, n)),
                   full_keys=np.sort(tkey(full, n)), n_full=len(full),
                   trees={t: (cKDTree(xm[tag == t]), np.flatnonzero(tag == t)) for t in (0, 1)},
                   trees2={t: cKDTree(xm[tag == t][:, :2]) for t in (0, 1)})
    return G[site]


def isin(keys, sorted_keys):
    i = np.searchsorted(sorted_keys, keys).clip(max=len(sorted_keys) - 1)
    return sorted_keys[i] == keys


# ---- engine rules replayed on the processor --------------------------------------------------------------------
def variants_np(P, slack):
    """core.triples.variants on numpy: descriptors of every valid ordering of query triples P (T, 3, 3)."""
    from ellipse_recog.core.triples import PERM3, _descriptor, _hdist
    pp = P[:, PERM3]
    hd = _hdist(pp, np)
    good = hd[..., 0, 1] >= hd.max((-1, -2)) - slack - 1e-10
    good &= hd[..., 0, 2] <= hd[..., 1, 2] + 3 * slack + 1e-10
    h, L = _descriptor(pp, np)
    good &= (L > 1e-6) & np.isfinite(h).all(-1)
    ti, oi = np.nonzero(good)
    return h[ti, oi], ti, oi


def kabsch_np(S, T):
    """Rigid fits T ~ S R^T + t of (C, k, 3) point sets; R, t, rms."""
    sc, tc = S.mean(1), T.mean(1)
    a, b = S - sc[:, None], T - tc[:, None]
    H = np.einsum('cki,ckj->cij', a, b)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum('cij,cjk->cik', Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))))
    D = np.tile(np.eye(3), (len(S), 1, 1))
    D[:, 2, 2] = d
    Rm = Vt.transpose(0, 2, 1) @ D @ U.transpose(0, 2, 1)
    t = tc - np.einsum('cij,cj->ci', Rm, sc)
    err = np.einsum('cij,ckj->cki', Rm, S) + t[:, None] - T
    return Rm, t, np.sqrt((err ** 2).sum(-1).mean(-1))


def test2(x, qt, site, R_, t_, opts):
    """core.lmrules test 2 at pose (R_, t_) of the levelled query: (s, count at the pose, object excess)."""
    from ellipse_recog.core.lmrules import poses
    g = G[site]
    P = poses(R_[None], t_[None], True)
    c, co = [], []
    for Pk in P:
        xs = x @ Pk[:, :3].T + Pk[:, 3]
        j = np.full(len(x), -1)
        d = np.full(len(x), np.inf)
        for tg in (0, 1):
            k = qt == tg
            if k.any():
                dd, ii = g['trees'][tg][0].query(xs[k], k=1, distance_upper_bound=opts['gate'])
                ok = np.isfinite(dd)
                jj = np.full(k.sum(), -1)
                jj[ok] = g['trees'][tg][1][ii[ok]]
                j[k], d[k] = jj, dd
        a = np.full(len(x), np.inf)                    # one-to-one: the closest query landmark keeps the map landmark
        o = np.lexsort((np.arange(len(x)), d))
        seen = set()
        for i in o:
            if j[i] >= 0 and j[i] not in seen:
                seen.add(j[i])
                a[i] = d[i]
        hit = a <= opts['radius']
        c.append(hit.sum())
        co.append((hit & (qt == 0)).sum())
    c, co = np.array(c, float), np.array(co, float)
    return c[0] - c[1:].mean(), c[0], co[0] - co[1:].mean()


def select_bins_np(grids, groups, steps, per):
    """core.votes.select_bins on numpy: kept bins (grid, centre, votes) largest first."""
    cand = []
    for g, (votes, center) in enumerate(grids):
        k = min(4 * groups, len(votes))
        top = np.argsort(-votes, kind='stable')[:k]       # (torch.topk tie order is not reproduced)
        cand.append((np.full(k, g), votes[top], center[top]))
    gi, v, c = (np.concatenate(z) for z in zip(*cand))
    o = np.argsort(-v, kind='stable')
    gi, v, c = gi[o], v[o], c[o]
    keep = []
    kc = np.empty((0, c.shape[1]))
    st = np.asarray(steps)
    pm = np.asarray(per)
    for i in range(len(v)):
        if len(keep) == groups:
            break
        if len(keep):
            dd = np.abs(kc - c[i])
            dd[:, pm] = np.minimum(dd[:, pm], 2 * np.pi - dd[:, pm])
            if (dd < st - 1e-9).all(1).any():
                continue
        keep.append(i)
        kc = np.vstack([kc, c[i]])
    keep = np.array(keep, int)
    return gi[keep], c[keep], v[keep]


def bins(coords, pair, steps, per, shift):
    st = np.asarray(steps)
    nb = np.array([int(round(2 * np.pi / s)) if p else 0 for s, p in zip(steps, per)])
    st = np.where(per, 2 * np.pi / np.maximum(nb, 1), st)
    k = np.floor(coords / st + shift).astype(np.int64)
    for j in range(len(steps)):
        if per[j]:
            k[:, j] %= nb[j]
    uk, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    both = np.unique(inv.astype(np.int64) * (int(pair.max()) + 1) + pair)
    votes = np.bincount(both // (int(pair.max()) + 1), minlength=len(uk))
    center = (uk + 0.5 - shift) * st
    return votes, center, st


def audit_query(uid, site, truthT, cfg, opts):
    FS = R.FS
    g = G[site]
    xr, _, _, qt = FS.lm_raw('sub', uid)
    qt = qt.astype(int)
    Rq = FS.up_rotation(uid)
    x = xr @ Rq.T
    Rt, tt = truthT[:3, :3] @ Rq.T, truthT[:3, 3]
    yaw_t = np.arctan2(Rt[1, 0], Rt[0, 0])
    rec = dict(uid=uid, n=len(x), n_obj=int((qt == 0).sum()), n_cor=int((qt == 1).sum()),
               tilt_true_deg=float(np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))), z_true=float(tt[2]))
    # 1. repeatability at the true pose
    xs = x @ Rt.T + tt
    m3 = np.full(len(x), -1)
    rep3 = np.zeros(len(x), bool)
    rep2 = np.zeros(len(x), bool)
    for tg in (0, 1):
        k = np.flatnonzero(qt == tg)
        if len(k):
            d3, i3 = g['trees'][tg][0].query(xs[k], k=1)
            d2, _ = g['trees2'][tg].query(xs[k, :2], k=1)
            rep3[k], rep2[k] = d3 <= opts['radius'], d2 <= opts['radius']
            m3[k] = np.where(d3 <= opts['radius'], g['trees'][tg][1][i3], -1)
    for tg, nm in ((0, 'obj'), (1, 'cor')):
        rec[f'rep3_{nm}'] = int((rep3 & (qt == tg)).sum())
        rec[f'rep2_{nm}'] = int((rep2 & (qt == tg)).sum())
    rec['rep3'], rec['rep2'] = int(rep3.sum()), int(rep2.sum())
    rec['s_true'], rec['c_true'], rec['o_true'] = test2(x, qt, site, Rt, tt, opts)
    # 2. triples of the engine rule
    from ellipse_recog.core.tuples import query_pool
    from ellipse_recog.core.triples import canonical
    pool = np.asarray(query_pool(x, cfg), np.int64).reshape(-1, 3)
    rec['triples'] = len(pool)
    nM = len(g['xm'])
    if len(pool):
        tri_true = rep3[pool].all(1)
        mt = m3[pool]
        tri_true &= (mt[:, 0] != mt[:, 1]) & (mt[:, 0] != mt[:, 2]) & (mt[:, 1] != mt[:, 2])
    else:
        tri_true = np.zeros(0, bool)
    rec['tri_true'] = int(tri_true.sum())
    h, ti, oi = variants_np(x[pool], cfg.order_slack) if len(pool) else (np.zeros((0, 5)), np.zeros(0, int),
                                                                        np.zeros(0, int))
    tp = np.flatnonzero(tri_true)
    if len(tp):
        keys = tkey(m3[pool[tp]], nM)
        formed = isin(keys, g['full_keys'])
        kept = isin(keys, g['sel_keys'])
        hm, _, valid = canonical(g['xm'][m3[pool[tp]]])
        # key match: any valid ordering of the query triple within hash_radius of the map triple's canonical key
        km = np.zeros(len(tp), bool)
        for a, t in enumerate(tp):
            hv = h[ti == t]
            if len(hv) and valid[a]:
                km[a] = (np.linalg.norm(hv - hm[a], axis=1) <= cfg.hash_radius).any()
        rec.update(tri_formed=int(formed.sum()), tri_kept=int(kept.sum()), tri_key_any=int(km.sum()),
                   tri_kept_key=int((kept & km).sum()))
        # descriptor error of the true triples (nearest ordering), metres
        err = []
        for a, t in enumerate(tp):
            hv = h[ti == t]
            if len(hv) and valid[a]:
                err.append(np.linalg.norm(hv - hm[a], axis=1).min())
        rec['key_err_med'] = float(np.median(err)) if err else np.nan
    else:
        rec.update(tri_formed=0, tri_kept=0, tri_key_any=0, tri_kept_key=0, key_err_med=np.nan)
    # 3. votes: every key match of every probe
    rec.update(cands=0, fits=0, v_true=0, v_near=0, rank=-1, v50=0, v_wrong=0, v1=0, nbins=0)
    if len(h) and len(x) >= int(cfg.extra.get('min_landmarks', 8)):
        lists = g['htree'].query_ball_point(h, cfg.hash_radius)
        nn = np.fromiter((len(l_) for l_ in lists), np.int64, len(lists))
        if nn.sum():
            probe = np.repeat(np.arange(len(h)), nn)
            row = np.fromiter((r_ for l_ in lists for r_ in l_), np.int64, int(nn.sum()))
            from ellipse_recog.core.triples import PERM3
            qidx = pool[ti[probe]][np.arange(len(probe))[:, None], PERM3[oi[probe]]]     # ordered query ids
            S, T = x[qidx], g['xm'][g['tup'][row]]
            rec['cands'] = len(row)
            ok = np.zeros(len(row), bool)
            Rm = np.zeros((len(row), 3, 3))
            tm = np.zeros((len(row), 3))
            for a in range(0, len(row), 200000):
                r_, t_, rms = kabsch_np(S[a:a + 200000], T[a:a + 200000])
                Rm[a:a + 200000], tm[a:a + 200000], ok[a:a + 200000] = r_, t_, rms <= cfg.fit_radius
            rec['fits'] = int(ok.sum())
            if ok.any():
                Rm, tm = Rm[ok], tm[ok]
                pair = ti[probe[ok]] * np.int64(len(g['tup'])) + row[ok]
                _, pair = np.unique(pair, return_inverse=True)
                pair = pair.reshape(-1)
                yaw = np.arctan2(Rm[:, 1, 0], Rm[:, 0, 0])
                C = np.c_[tm, yaw]
                steps = [cfg.vote_cell] * 3 + [np.radians(cfg.vote_angle_deg)]
                per = np.array([False, False, False, True])
                grids, sts = [], None
                ct = np.r_[tt, yaw_t]
                vt = 0
                for sh in (0.0, 0.5):
                    v, c, sts = bins(C, pair, steps, per, sh)
                    grids.append((v, c))
                    dd = np.abs(c - ct)
                    dd[:, 3] = np.minimum(dd[:, 3], 2 * np.pi - dd[:, 3])
                    inb = (dd <= sts / 2 + 1e-9).all(1)
                    if inb.any():
                        vt = max(vt, int(v[inb].max()))
                rec['v_true'] = vt
                rec['nbins'] = int(len(grids[0][0]))
                dp = np.linalg.norm(tm - tt, axis=1)
                dy = np.abs(np.angle(np.exp(1j * (yaw - yaw_t))))
                rec['v_near'] = int(len(np.unique(pair[(dp <= 2.0) & (dy <= np.radians(5))])))
                gi, cen, vv = select_bins_np(grids, LONG, sts, per)
                dd = np.abs(cen - ct)
                dd[:, 3] = np.minimum(dd[:, 3], 2 * np.pi - dd[:, 3])
                near = (dd < sts - 1e-9).all(1)
                rec['rank'] = int(np.argmax(near)) + 1 if near.any() else -1
                rec['v1'] = int(vv[0])
                rec['v50'] = int(vv[min(49, len(vv) - 1)])
                rec['v200'] = int(vv[min(199, len(vv) - 1)])
                rec['nsel'] = len(vv)
                far = np.hypot(cen[:, 0] - tt[0], cen[:, 1] - tt[1]) > 5.0
                rec['v_wrong'] = int(vv[far].max()) if far.any() else 0
    return rec


def worker(args):
    rows, wid = args
    R.setup(CAND)
    cfg, opts = ecfg(), lmrule_opts()
    T = R.B.truth()
    out = []
    t0 = time.time()
    for k, r in enumerate(rows):
        if r['site'] not in G:
            load_site(r['site'])
        rec = audit_query(r['uid'], r['site'], T[r['uid']], cfg, opts)
        rec.update(site=r['site'], env=r['env'], sequence=r['sequence'])
        out.append(rec)
        if k % 25 == 0:
            print(f'w{wid} {k}/{len(rows)} {time.time() - t0:.0f}s', flush=True)
    return out


def query_rows(limit=0):
    Q = R.E.queries('tune')
    ind = Q[Q.env == 'indoor']
    outd = Q[Q.env == 'outdoor'].sample(n=N_OUT, random_state=0)
    Q = pd.concat([ind, outd])
    if limit:
        Q = Q.groupby(['site', 'env'], group_keys=False).head(limit)
    return Q


def cmd_run(a):
    from multiprocessing import get_context
    Q = query_rows(a.limit)
    rows = Q[['uid', 'site', 'env', 'sequence']].to_dict('records')
    # sorted by site so each worker loads few site structures
    rows.sort(key=lambda r: r['site'])
    W = a.workers
    parts = [(rows[i::W], i) for i in range(W)]
    with get_context('spawn').Pool(W) as p:
        res = p.map(worker, parts)
    df = pd.DataFrame([r for part in res for r in part])
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ('funnel.pkl' if not a.limit else f'funnel_limit{a.limit}.pkl')
    df.to_pickle(f)
    print(f, len(df))


# ---- stored run, levels, classes ---------------------------------------------------------------------------------
def stored():
    R.setup(CAND)
    from ellipse_recog.geometry import pose_errors
    d = R.EV.decide(pd.read_pickle(R.FS.RES / 'tune_sub_single.pkl'))   # (EV.load would read the truth file of fair/)
    own = d[d['form'] == 'own'].copy()
    T = R.B.truth()
    er = [pose_errors(r.T, T[r.uid]) if r.T is not None else (np.nan, np.nan) for r in own.itertuples()]
    own['te'], own['re'] = [e[0] for e in er], [e[1] for e in er]
    own['tp_pose'] = (own['te'] <= 2.0) & (own['re'] <= 5.0)
    own['in50'] = [bool(r.group_t is not None and (np.linalg.norm(np.asarray(r.group_t) - T[r.uid][:3, 3], axis=1)
                                                    <= 2.0).any()) for r in own.itertuples()]
    own['in5'] = [bool(r.lm_t is not None and (np.linalg.norm(np.asarray(r.lm_t) - T[r.uid][:3, 3], axis=1)
                                                <= 2.0).any()) for r in own.itertuples()]
    return own


def levels():
    out = {}
    for site in R.DEV:
        x = R.EV.mapstat(site, 'sub', 'single').summary()
        out[site] = x
    return out


def classify(f, lv):
    """Exclusive classes (in this order). (i) s at the true pose below the level of s; (ii) no vote in the bin of the
    true pose; (iii) not used as a class (the keys of the true triples always meet, see the triple table); (iv) votes,
    true pose outside the first 50 selected bins; (v) in the list (replay rank <= 50 or a stored group within 2 m),
    not answered; (vi) answered (stored run, TP)."""
    cl = []
    for r in f.itertuples():
        L = lv[r.site]['level_s']
        if r.ans and r.tp_pose:
            c = 'vi answered'
        elif r.s_true < L:
            c = 'i s at true pose < level'
        elif r.v_true == 0 and not r.in50:
            c = 'ii no vote at true pose'
        elif r.in50 or 0 < r.rank <= 50:
            if not r.in5:
                c = 'v-a in list, not in top 5 by count'
            elif not r.tp_pose:
                c = 'v-b in top 5, other pick'
            elif r.S < 3:
                c = 'v-c right pick, S fails'
            elif r.G < 3:
                c = 'v-d right pick, G fails'
            else:
                c = 'v-e right pick, Fc fails'
        elif 0 < r.rank <= 200:
            c = 'iv rank 51-200'
        elif 0 < r.rank <= 1000:
            c = 'iv rank 201-1000'
        else:
            c = 'iv rank > 1000'
        cl.append(c)
    return cl


def engine_count(x, site, Rl, tl, radius=0.8):
    """Count of the engine (approximation): query landmarks with a distinct map landmark (any tag) within radius."""
    g = G[site]
    if 'tree_all' not in g:
        from scipy.spatial import cKDTree
        g['tree_all'] = cKDTree(g['xm'])
    d, j = g['tree_all'].query(x @ Rl.T + tl, k=1, distance_upper_bound=radius)
    ok = np.isfinite(d)
    return len(np.unique(j[ok]))


def merged():
    f = pd.read_pickle(OUT / 'funnel.pkl')
    own = stored()
    keep = ['uid', 'ans', 'tp_pose', 's', 'S', 'G', 'Fc', 'in50', 'in5', 'te', 'pick', 'T', 'group_count', 'lm_score',
            'lm_t']
    f = f.merge(own[keep], on='uid', how='left')
    lv = levels()
    f['level_s'] = f.site.map({k: v['level_s'] for k, v in lv.items()})
    f['level_g'] = f.site.map({k: v['level_g'] for k, v in lv.items()})
    f['cls'] = classify(f, lv)
    # engine count (0.8 m, any tag) at the true pose and at the stored pick; 5th largest stored group count
    ec_t, ec_p, c5, cmax, s_oth = [], [], [], [], []
    T = R.B.truth()
    for r in f.itertuples():
        if r.site not in G:
            load_site(r.site)
        xr, _, _, qt = R.FS.lm_raw('sub', r.uid)
        Rq = R.FS.up_rotation(r.uid)
        x = xr @ Rq.T
        Tt = T[r.uid]
        ec_t.append(engine_count(x, r.site, Tt[:3, :3] @ Rq.T, Tt[:3, 3]))
        if r.T is not None:
            Tm = np.asarray(r.T)
            ec_p.append(engine_count(x, r.site, Tm[:3, :3] @ Rq.T, Tm[:3, 3]))
        else:
            ec_p.append(-1)
        gc = np.sort(np.asarray(r.group_count if r.group_count is not None else [], float))[::-1]
        c5.append(gc[min(4, len(gc) - 1)] if len(gc) else 0)
        cmax.append(gc[0] if len(gc) else 0)
        # best stored s at a place more than 5 m from the truth (the competitor of the lead test G)
        if r.lm_t is not None:
            far = np.hypot(*(np.asarray(r.lm_t)[:, :2] - Tt[:2, 3]).T) > 5.0
            sc = np.asarray(r.lm_score, float)
            s_oth.append(sc[far].max() if far.any() else 0.0)
        else:
            s_oth.append(0.0)
    f['ec_true'], f['ec_pick'], f['gc5'], f['gcmax'], f['s_other'] = ec_t, ec_p, c5, cmax, s_oth
    return f, lv


def cmd_check(a):
    """Replay against the stored run: (a) s at the stored pick by the replayed test 2 equals the stored s;
    (b) in-list flag of the stored run (group within 2 m) against the replayed rank <= 50."""
    f, lv = merged()
    R.setup(CAND)
    opts = lmrule_opts()
    sm = f[np.isfinite(f.s)].sample(n=min(40, int(np.isfinite(f.s).sum())), random_state=1)
    dif = []
    for r in sm.itertuples():
        if r.site not in G:
            load_site(r.site)
        xr, _, _, qt = R.FS.lm_raw('sub', r.uid)
        Rq = R.FS.up_rotation(r.uid)
        x = xr @ Rq.T
        Tm = np.asarray(r.T)
        Rl, tl = Tm[:3, :3] @ Rq.T, Tm[:3, 3]
        s_, _, _ = test2(x, qt.astype(int), r.site, Rl, tl, opts)
        dif.append(abs(s_ - r.s))
    dif = np.array(dif)
    print(f'(a) s at stored pick: {len(dif)} queries, |diff| max {dif.max():.4f}, equal (<1e-6) {int((dif < 1e-6).sum())}')
    inl = [int(r.ec_pick in set(np.asarray(r.group_count).astype(int).tolist())) for r in f.itertuples()
           if r.T is not None]
    print(f'(c) approximate engine count at the stored pick found among the stored group counts: {sum(inl)} of {len(inl)}')
    ok = f[f.rank != 0]
    for env, g in ok.groupby('env'):
        mine = (g['rank'] > 0) & (g['rank'] <= 50)
        print(f'(b) {env}: stored in50 {int(g.in50.sum())}, replay rank<=50 {int(mine.sum())}, both '
              f'{int((g.in50 & mine).sum())}, stored only {int((g.in50 & ~mine).sum())}, replay only '
              f'{int((~g.in50 & mine).sum())} of {len(g)}')


def cmd_report(a):
    f, lv = merged()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    f['grp'] = f.env + ' ' + f.site.map(SITE)
    print('levels:', {SITE[k]: (v['level_s'], v['level_g'], v['level_F']) for k, v in lv.items()})
    # 1. landmarks
    agg = dict(q=('uid', 'size'), n_obj=('n_obj', 'median'), n_cor=('n_cor', 'median'), rep3_obj=('rep3_obj', 'median'),
               rep3_cor=('rep3_cor', 'median'), rep2_obj=('rep2_obj', 'median'), rep2_cor=('rep2_cor', 'median'),
               s_true=('s_true', 'median'), c_true=('c_true', 'median'), level_s=('level_s', 'first'))
    print('\n1. landmarks (median per query)')
    print(f.groupby('grp').agg(**agg).to_string())
    f['s_ok'] = f.s_true >= f.level_s
    print(f.groupby('grp').s_ok.agg(['sum', 'size']).to_string())
    # 2. triples
    print('\n2. triples (median per query; and share of queries with >= 1)')
    tcols = ['triples', 'tri_true', 'tri_formed', 'tri_kept', 'tri_key_any', 'tri_kept_key', 'key_err_med']
    print(f.groupby('grp')[tcols].median().to_string())
    print(f.groupby('grp')[tcols[:-1]].agg(lambda v: int((v > 0).sum())).to_string())
    print(f.groupby('grp')[tcols[1:-1]].sum().to_string())
    # 3. votes
    print('\n3. votes (median per query)')
    print(f.groupby('grp')[['cands', 'fits', 'v_true', 'v_near', 'v1', 'v50', 'v200', 'v_wrong']].median().to_string())
    for lim in (5, 50, 200, 1000):
        f[f'r{lim}'] = (f['rank'] > 0) & (f['rank'] <= lim)
    print(f.groupby('grp')[['r5', 'r50', 'r200', 'r1000', 'in50', 'in5']].sum().to_string())
    # 4. classes
    print('\n4. classes')
    tab = f.groupby(['cls', 'grp']).size().unstack(fill_value=0)
    print(tab.to_string())
    print(f[f.env == 'indoor'].groupby(['cls', 'site']).size().unstack(fill_value=0).to_string())
    # floor proxy: z of the true pose per site (indoor)
    for site, g in f[f.env == 'indoor'].groupby('site'):
        zb = pd.cut(g.z_true, bins=np.quantile(g.z_true, [0, .33, .66, 1.0]), include_lowest=True)
        print(SITE[site], 'indoor by true z band')
        print(g.groupby([zb, 'cls'], observed=True).size().unstack(fill_value=0).to_string())
    # 5. lever estimates
    print('\n5. lever estimates (indoor)')
    ind = f[f.env == 'indoor']
    notans = ind[ind.cls != 'vi answered']
    sok = notans.s_true >= notans.level_s
    print(f'not answered {len(notans)}; s at true pose >= level {int(sok.sum())}')
    for lim in (200, 1000):
        print(f'  L1 list {lim}: rank 51-{lim} and s_true >= level: '
              f'{int((sok & (notans["rank"] > 50) & (notans["rank"] <= lim)).sum())}')
    ratio = notans.s_true / notans.level_s
    for q in (0.25, 0.5, 0.75, 1.0):
        print(f'  s_true / level >= {q}: {int((ratio >= q).sum())}')
    for lim in (200, 1000):
        k = sok & (notans['rank'] > 50) & (notans['rank'] <= lim)
        k5 = k & (notans.ec_true >= notans.gc5)
        kg = k5 & (notans.s_true - notans.s_other >= notans.level_g)
        print(f'  L1 list {lim}: + engine count at truth >= 5th stored group count {int(k5.sum())}; + lead over the '
              f'best stored s elsewhere >= level of g {int(kg.sum())}')
    mm = notans.tri_kept - notans.tri_kept_key
    print(f'  L3: s ok, true triples kept but no key match: {int((sok & (notans.tri_kept > 0) & (notans.tri_kept_key == 0)).sum())}; '
          f'median kept-not-matched per query {mm.median()}')
    f.drop(columns=['T', 'group_count', 'lm_score', 'lm_t']).to_csv(OUT / 'funnel_merged.csv', index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'check', 'report'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    {'run': cmd_run, 'check': cmd_check, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
