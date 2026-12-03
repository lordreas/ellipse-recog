"""Round 12 of the TLS bench (tuning only, offline): the look-alike place as the null of the likelihood-ratio rule,
with its statistics from the map alone (docs/spires_tls_bench.md, section 21).

  lookalike            map-only: the landmarks of the virtual 1 s submaps of every TLS viewpoint (5 m grid) as
                       queries against the map of their own site and of the other sites (objects + top-view
                       corners, 50 groups, top 10); at the hypotheses at other places (more than 5 m or 30 deg from
                       the viewpoint pose; every hypothesis against another site) the offsets of the landmarks
                       (same model as round 11); per view the strongest look-alike (most landmarks within 0.5 m)
  stats                look-alike statistics p_L, sigma_L per landmark type: per map site and per viewpoint;
                       compared with real queries at false places (evaluation only); storage
  partners --variant C offsets at the partner poses (round 9 part 3) of the viewpoint nearest to each of the top 5
  table                rule, calibration, leave-one-out (e2e/r12report_tune.md)
"""
from __future__ import annotations

import argparse
import gc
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
SPEC = 'objects+topview@r03'
SITES = (B.CC, B.KC, B.OQ)
EPS = (1e-2, 1e-3, 1e-4)
VP_RADIUS = 10.0              # look-alikes pooled per viewpoint within this distance (m)
MIN_LM = 50                   # fewer pooled landmarks of a type: the site-wide value


def _yaw(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def cmd_lookalike(a):
    import torch
    from ellipse_recog.api import make_method
    import cand_cover as CC
    CC.register(SPEC)
    cfg = tomllib.loads(E.CONFIG.read_text())['methods']
    p0 = E._deep_merge(cfg[E.TRI], {'engine': {'groups': 50}})
    out = D.DENSE / 'r12_lookalike.pkl'
    rows = []
    views = {}
    for s in SITES:
        eyes = np.load(CC.grid_file(s, 'v5sub'))
        parts = [(CC.tls_map(part, s, 'v5sub'), 0 if tag is None else tag) for part, tag in CC.parts(SPEC)]
        views[s] = (eyes, parts)
    for ms in SITES:
        t0 = time.perf_counter()
        p = dict(p0)
        m = make_method(p.pop('method'), p)
        m.load_map(CC.build_map(SPEC, ms, 'v5sub'))
        maps = LL._maps(SPEC, ms)
        for qs in SITES:
            eyes, parts = views[qs]
            for i, eye in enumerate(eyes):
                xs, ss, zs, tg = [], [], [], []
                for z, tag in parts:
                    k = z['view'] == i
                    xs.append(z['xyz'][k] - eye)
                    ss.append(np.abs(z['score'][k]))
                    zs.append(z['size'][k])
                    tg.append(np.full(int(k.sum()), tag, np.int8))
                x, tg = np.concatenate(xs), np.concatenate(tg).astype(int)
                lm = CC.to_landmarks(SPEC, x, np.concatenate(ss), np.concatenate(zs), tg)
                m._set_query_tag(lm)
                rec = D._hyp_record(m, lm.xyz.astype(np.float64), dict(view=i), k=10)
                if not isinstance(rec.get('t'), np.ndarray):
                    continue
                best = None
                for j in range(len(rec['t'])):
                    R, t = rec['R'][j], rec['t'][j]
                    if qs == ms:
                        dpos = float(np.hypot(*(t[:2] - eye[:2])))
                        dyaw = abs((_yaw(R) + 180.0) % 360.0 - 180.0)
                        if dpos <= 5.0 and dyaw <= 30.0:
                            continue                                    # the viewpoint pose itself
                    pdat = LL._pose_data(maps, {0: 0, 1: 1}, x, tg, R, t)
                    n05 = int((pdat['d3'] <= 0.5).sum())
                    if best is None or n05 > best[0]:
                        best = (n05, j, pdat, R, t)
                if best is not None:
                    rows.append(dict(map_site=ms, view_site=qs, view=i, rank=best[1], n05=best[0], ty=tg.astype(np.int8),
                                     R=best[3], t=best[4], **{k: v for k, v in best[2].items()}))
        print(f'map {ms}: {time.perf_counter() - t0:.0f} s', flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    pd.to_pickle(rows, out)
    print(f'{out.name}: {len(rows)} look-alikes', flush=True)


def _stats_of(dd, nn, two_d=False):
    """p and sigma from assigned offsets and local counts (the formulas of round 11)."""
    if not len(dd):
        return None
    d = np.concatenate(dd)
    lam = np.concatenate(nn).astype(float) / (4 / 3 * np.pi * LL.RHO ** 3)
    near = d[d <= 1.0]
    if len(near) < 10:
        return None
    sig = float(np.median(near) / LL.CHI3)
    g = 3 * sig
    clutter = float(np.mean(1 - np.exp(-lam * 4 / 3 * np.pi * g ** 3)))
    share = float(np.mean(d <= g))
    return dict(sigma=sig, p_d=float(np.clip((share - clutter) / (1 - clutter), 0.01, 0.99)), share=share,
                clutter=clutter, n=len(d))


def lookalike_stats(rows=None):
    """Site-wide and per-viewpoint look-alike statistics per landmark type (map only)."""
    import cand_cover as CC
    rows = rows if rows is not None else pd.read_pickle(D.DENSE / 'r12_lookalike.pkl')
    site, vp = {}, {}
    for ms in SITES:
        rs = [r for r in rows if r['map_site'] == ms]
        site[ms] = {}
        for typ in (0, 1):
            st = _stats_of([r['d3'][r['ty'] == typ] for r in rs], [r['n3'][r['ty'] == typ] for r in rs])
            if st:
                site[ms][typ] = st
        eyes = np.load(CC.grid_file(ms, 'v5sub'))
        pos = np.array([r['t'][:2] for r in rs]) if rs else np.zeros((0, 2))
        vp[ms] = []
        for e in eyes:
            near = np.flatnonzero(np.hypot(*(pos - e[:2]).T) <= VP_RADIUS) if len(pos) else []
            out = {}
            for typ in (0, 1):
                dd = [rs[k]['d3'][rs[k]['ty'] == typ] for k in near]
                nn = [rs[k]['n3'][rs[k]['ty'] == typ] for k in near]
                st = _stats_of(dd, nn) if sum(len(x) for x in dd) >= MIN_LM else None
                out[typ] = st if st else site[ms].get(typ)
            vp[ms].append((e, out))
    return site, vp


def cmd_stats(a):
    rows = pd.read_pickle(D.DENSE / 'r12_lookalike.pkl')
    site, vp = lookalike_stats(rows)
    L = ['## Look-alike statistics from the map (strongest look-alike per view; 3-D)', '',
         '| map site | look-alikes (own site / other sites) | objects: sigma_L, p_L | corners: sigma_L, p_L | '
         'per viewpoint: p_L objects, corners (median, p90) |', '|---|---|---|---|---|']
    for ms in SITES:
        rs = [r for r in rows if r['map_site'] == ms]
        own = sum(1 for r in rs if r['view_site'] == ms)
        cells = []
        for typ in (0, 1):
            st = site[ms].get(typ)
            cells.append(f"{st['sigma']:.3f} m, {st['p_d']:.2f}" if st else '-')
        pv = {typ: np.array([o[typ]['p_d'] for _, o in vp[ms] if o.get(typ)]) for typ in (0, 1)}
        L.append(f"| {ms} | {own} / {len(rs) - own} | {cells[0]} | {cells[1]} | "
                 + ', '.join(f"{np.median(v):.2f} ({np.percentile(v, 90):.2f})" if len(v) else '-' for v in pv.values())
                 + ' |')
    # strongest look-alikes: Christ Church turns
    cc = [r for r in rows if r['map_site'] == B.CC and r['view_site'] == B.CC]
    turn = [r for r in cc if 60 <= abs((_yaw(r['R']) + 180) % 360 - 180)]
    st_t = {typ: _stats_of([r['d3'][r['ty'] == typ] for r in turn], [r['n3'][r['ty'] == typ] for r in turn])
            for typ in (0, 1)}
    L += ['', f"Christ Church turns (strongest look-alike turned by 60 deg or more; {len(turn)} views): " + '; '.join(
        f"{['objects', 'corners'][t]} sigma_L {s['sigma']:.3f} m, p_L {s['p_d']:.2f}" for t, s in st_t.items() if s)]
    # real queries at false places (evaluation only; round 11 offsets of variant C)
    P = pd.read_pickle(D.DENSE / 'r11_C.pkl')
    Ls = LR.lists('C').set_index(['form', 'uid'])
    false_own, false_ctl = {0: ([], []), 1: ([], [])}, {0: ([], []), 1: ([], [])}
    for r in P:
        q = Ls.loc[(r['form'], r['uid'])]
        for i, h in enumerate(r['hyp']):
            lab = q['lab'][i] if r['form'] == 'B' else 'control'
            if lab not in ('wrong', 'control'):
                continue
            tgt = false_own if lab == 'wrong' else false_ctl
            for typ in (0, 1):
                m = r['ty'] == typ
                tgt[typ][0].append(h['d3'][m])
                tgt[typ][1].append(h['n3'][m])
    L += ['', 'Real queries at false places (evaluation only; top 5 of variant C): ' + '; '.join(
        f"{name} {['objects', 'corners'][t]}: sigma {s['sigma']:.3f} m, p {s['p_d']:.2f}"
        for name, src in (('own site', false_own), ('control', false_ctl)) for t in (0, 1)
        for s in [_stats_of(*src[t])] if s)]
    n_vp = sum(len(vp[ms]) for ms in SITES)
    L += ['', f'Storage: site-wide 2 types x (p_L, sigma_L) = 16 bytes per site (float32); per viewpoint 16 bytes x '
          f'{n_vp} viewpoints = {16 * n_vp} bytes for the 3 sites (with the viewpoint positions: {28 * n_vp} bytes).']
    txt = '\n'.join(L)
    (E.E2E / 'r12_lookalike.md').write_text(txt)
    print(txt)


def cmd_partners(a):
    """Offsets at the partner poses S T_j of the viewpoint nearest to each of the top 5 (within 10 m)."""
    spec, groups, grow, suf = LR.VARIANTS[a.variant]
    Ls = LR.lists(a.variant)
    Q = E.queries('tune')
    QI = Q.set_index('uid')
    odo = {s: B.odometry(s) for s in Q['sequence'].unique()} if grow else {}
    hz = E._horizon_grow(Q, B.views_items('tune'), 60.0, 10.0) if grow else {}
    mtag = {0: 0, 1: 1} if '+' in spec else ({1: 0} if spec.startswith('topview') else {0: 0})
    PA = {s: pd.read_pickle(D.DENSE / f'partners_{SPEC}_{s}.pkl')['rows'] for s in SITES}
    cache, maps, rows = {}, {}, []
    for r in Ls.to_dict('records'):
        if not r['k']:
            continue
        pr = PA[r['map_site']]
        if not len(pr):
            continue
        eyes = np.stack(pr['eye'].to_numpy())
        views = pr['view'].to_numpy()
        if r['map_site'] not in maps:
            maps[r['map_site']] = LL._maps(spec, r['map_site'])
        x, tg = LR._query(spec, grow, r, cache, odo, hz, QI)
        ty = LL.types_of(a.variant, tg)
        poses = []
        for j in range(min(5, r['k'])):
            dv = np.hypot(*(eyes[:, :2] - r['t'][j][:2]).T)
            if dv.min() > 10.0:
                continue
            v = views[int(np.argmin(dv))]
            for q in np.flatnonzero(views == v):
                S = pr['S'].iloc[q]
                Rn, tn = S[:3, :3] @ r['R'][j], S[:3, :3] @ r['t'][j] + S[:3, 3]
                if any(np.hypot(*(tn[:2] - p_[1][:2])) < 2.0 for p_ in poses):
                    continue
                poses.append((Rn, tn))
        if poses:
            rows.append(dict(uid=r['uid'], form=r['form'], t=np.array([p_[1] for p_ in poses]),
                             hyp=[LL._pose_data(maps[r['map_site']], mtag, x, ty, R, t) for R, t in poses]))
    pd.to_pickle(rows, D.DENSE / f'r12_partners_{a.variant}.pkl')
    print(f'r12_partners_{a.variant}.pkl: {len(rows)} queries with partners', flush=True)


def score_ll(pdat, ty, st_d, st_l, cells=None):
    """S against the look-alike null; st_l: per type (p_L, sigma_L) (site-wide or per viewpoint)."""
    li = np.zeros(len(ty))
    known = np.zeros(len(ty), bool)
    for typ, sd in st_d.items():
        sl = st_l.get(typ)
        m = ty == typ
        if not m.any() or sl is None:
            continue
        known |= m
        d = pdat['d3'][m].astype(float)
        lam = np.maximum(pdat['n3'][m].astype(float), 1.0) / (4 / 3 * np.pi * LL.RHO ** 3)

        def g(st):
            s, p = st['sigma'], st['p_d']
            f = np.exp(-d ** 2 / (2 * s ** 2)) / (2 * np.pi * s ** 2) ** 1.5
            return np.where(d <= 3 * s, (1 - p) + p * f / lam, 1 - p)
        li[m] = np.log(g(sd)) - np.log(g(sl))
    if cells is not None:
        _, inv = np.unique(cells[known], return_inverse=True)
        return float(np.sum(np.bincount(inv, li[known]) / np.bincount(inv)))
    return float(li[known].sum())


def cmd_table(a):
    from ellipse_recog.core.decision import log10_nfa
    site, vp = lookalike_stats()
    vp_pos = {ms: np.array([e[:2] for e, _ in vp[ms]]) for ms in SITES}
    out = ['# Round 12: look-alike null from the map (tuning, 1,294 queries)', '',
           Path(E.E2E / 'r12_lookalike.md').read_text(), '',
           '| variant | p_L | partners | rule | eps | found / near / wrong | indoor / outdoor | control | leave-one-out: '
           'found / near / wrong, control | false answers per fold | strongest negatives (margin) | ms per query |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    cal = []
    for var in ('A', 'B', 'C', 'D'):
        Ls = LR.lists(var).set_index(['form', 'uid'])
        P = pd.read_pickle(D.DENSE / f'r11_{var}.pkl')
        PP = {(r['form'], r['uid']): r for r in pd.read_pickle(D.DENSE / f'r12_partners_{var}.pkl')}
        spec, groups, grow, suf = LR.VARIANTS[var]
        Hs = {}
        for form in LR.FORMS:
            Hd = pd.read_pickle(D.DENSE / f"{D.stem('tune', spec, groups)}_{form}_hyps{'_grow' if grow else ''}{suf}.pkl")
            for h in Hd.to_dict('records'):
                if isinstance(h.get('t'), np.ndarray):
                    Hs[(form, h['uid'])] = (float(h['bound'][0]) - log10_nfa(int(h['count'][0]), int(h['n']),
                                                                             float(h['p'][0]), 1)) * np.log(10)
        seq_of = {}
        for r in P:
            q = Ls.loc[(r['form'], r['uid'])]
            r.update(lab=q['lab'], t=q['t'], env=q['env'], site=q['site'], map_site=q['map_site'],
                     first_true=r['form'] == 'B' and q['lab'][0] == 'true', logH=Hs[(r['form'], r['uid'])])
            seq_of[r['uid']] = q['sequence']
        cells = {}
        if grow:                                            # structure cells of round 11 for the growing horizon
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
        seqs = sorted(set(seq_of.values()))

        def st_l_of(r, t, mode):
            if mode == 'site':
                return site[r['map_site']]
            k = int(np.argmin(np.hypot(*(vp_pos[r['map_site']] - t[:2]).T)))
            return vp[r['map_site']][k][1]

        for mode in ('site', 'viewpoint'):
            for use_p in (False, True):
                for rule in ('a', 'b'):
                    t0 = time.perf_counter()

                    def margins(st_d, keep=None):
                        res = {}
                        for k, r in enumerate(P):
                            if keep is not None and not keep(seq_of[r['uid']]):
                                continue
                            cl = cells.get(r['uid'])
                            Sv = np.array([score_ll(h, r['ty'], st_d, st_l_of(r, r['t'][i], mode), cl)
                                           for i, h in enumerate(r['hyp'])])
                            i = 0 if rule == 'a' else int(np.argmax(Sv))
                            dist = np.hypot(*(r['t'][:len(Sv), :2] - r['t'][i, :2]).T)
                            oth = [Sv[j] for j in range(len(Sv)) if j != i and dist[j] > 5.0]
                            pp = PP.get((r['form'], r['uid'])) if use_p else None
                            if pp is not None:
                                for h, tp in zip(pp['hyp'], pp['t']):
                                    if np.hypot(*(tp[:2] - r['t'][i, :2])) > 5.0:
                                        oth.append(score_ll(h, r['ty'], st_d, st_l_of(r, tp, mode), cl))
                            res[k] = (i, Sv[i] - np.logaddexp.reduce(np.array(oth + [r['logH']])))
                        return res
                    st_all = LL.detector_stats(P, where='tru')
                    M_all = margins(st_all)
                    t_q = (time.perf_counter() - t0) / len(P)
                    M_lo = {}
                    for s in seqs:
                        st_f = LL.detector_stats(P, keep_seq=lambda x, s=s: x != s, seq_of=seq_of, where='tru')
                        M_lo.update(margins(st_f, keep=lambda x, s=s: x == s))
                    for eps in EPS:
                        thr = np.log((1 - eps) / eps)

                        def tally(MM):
                            o = dict(true=0, near=0, wrong=0, control=0, tin=0, tout=0, fold={})
                            for k, (i, M) in MM.items():
                                if M < thr:
                                    continue
                                r = P[k]
                                lab = r['lab'][i] if r['form'] == 'B' else 'control'
                                o[lab] += 1
                                if lab == 'true':
                                    o['tin' if r['env'] == 'indoor' else 'tout'] += 1
                                if lab in ('wrong', 'control'):
                                    s_ = seq_of[r['uid']][11:]
                                    o['fold'][s_] = o['fold'].get(s_, 0) + 1
                            return o
                        o, lo = tally(M_all), tally(M_lo)
                        negs = sorted(((M, k) for k, (i, M) in M_all.items()
                                       if P[k]['form'] != 'B' or P[k]['lab'][i] == 'wrong'), reverse=True)[:3]
                        nt = []
                        for M, k in negs:
                            r = P[k]
                            if r['form'] == 'B':
                                typ = 'Christ Church turn' if r['site'] == B.CC else f"own site {r['site'][:6]}"
                            else:
                                typ = 'Keble look-alike' if (r['site'] == B.CC and r['map_site'] == B.KC) else \
                                    f"control {r['site'][:6]} on {r['map_site'][:6]}"
                            nt.append(f'{M:.1f} {typ}')
                        out.append(f"| {LR.NAMES[var]}{', cells' if grow else ''} | {mode} | {'yes' if use_p else 'no'} | "
                                   f"{rule} | {eps:g} | {o['true']} / {o['near']} / {o['wrong']} | {o['tin']} / "
                                   f"{o['tout']} | {o['control']} | {lo['true']} / {lo['near']} / {lo['wrong']}, "
                                   f"{lo['control']} | {', '.join(f'{s} {n}' for s, n in lo['fold'].items()) or 'none'} | "
                                   f"{'; '.join(nt)} | {1000 * t_q:.2f} |")
                        cal.append(f"| {var} | {mode} | {'yes' if use_p else 'no'} | {rule} | {eps:g} | "
                                   f"{o['wrong'] / 1294:.4f} | {o['control'] / 2588:.4f} |")
    out += ['', '## Calibration: observed false-answer shares against eps', '',
            '| variant | p_L | partners | rule | eps | wrong / 1,294 | control / 2,588 |', '|---|---|---|---|---|---|---|']
    out += cal
    txt = '\n'.join(out)
    (E.E2E / 'r12report_tune.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['lookalike', 'stats', 'partners', 'table'])
    ap.add_argument('--variant', default='C')
    a = ap.parse_args()
    {'lookalike': cmd_lookalike, 'stats': cmd_stats, 'partners': cmd_partners, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
