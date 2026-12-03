"""Round 11 of the TLS bench (tuning only, offline): a likelihood-ratio decision rule from the landmark map and the
engine's hypothesis list (docs/spires_tls_bench.md, section 20). No TLS points.

Model per query landmark i at a pose T: d_i = offset to the nearest map landmark of the same type (each map landmark
used once: the closest query landmark keeps it), inlier with probability p_d and offset density N(0, sigma^2 I)
(3-D; top-view corners also 2-D), else clutter (Poisson, local density lambda_i of the type at T q_i, from the map).
l_i = log((1 - p_d) + p_d f(d_i) / lambda_i) inside a gate of 3 sigma, else log(1 - p_d); S(T) = sum l_i.
Decision: accept the candidate if S_c - logsumexp(S of the top-5 hypotheses at other places, log H) >= log((1 - eps)
/ eps); H = the number of tests of the engine's present bound. Rule a: candidate = the first hypothesis; rule b: the
best S of the top 5. p_d and sigma per type: detector statistics at the true pose (tuning; leave-one-sequence-out).

  ratios                 part 0: found / chance counts of round 10
  prep --variant C       offsets and densities of every query landmark at the top 5 poses and at the true pose
  table                  statistics, rule, calibration, leave-one-out (e2e/r11report_tune.md)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_dense as D  # noqa: E402
import tls_lmrules as LR  # noqa: E402

E, B = D.E, D.B
GATE, RHO = 1.5, 3.0          # assignment gate (m); radius of the local density (m)
EPS = (1e-2, 1e-3, 1e-4)
CHI3, RAY2 = 1.5382, 1.1774   # median of |d| / sigma: 3-D Maxwell, 2-D Rayleigh


def types_of(var, tg):
    """Landmark type per query landmark: 0 objects, 1 top-view corners."""
    spec = LR.VARIANTS[var][0]
    if '+' in spec:
        return tg.astype(int)
    return np.full(len(tg), 1 if spec.startswith('topview') else 0)


def cmd_ratios(a):
    L = ['## Part 0: count c at the first hypothesis (median), chance count (8 moved copies), ratio', '',
         '| variant | r (m) | c, true first | chance, true first | ratio | c, wrong own site | c, control |',
         '|---|---|---|---|---|---|---|']
    for var in ('A', 'B', 'C', 'D'):
        Ls = LR.lists(var)
        S = pd.read_pickle(D.DENSE / f'r10_{var}.pkl')
        S = S[S['i'] == 0].set_index(['form', 'uid'])
        lab = {(q['form'], q['uid']): q['lab'][0] for q in Ls.to_dict('records') if q['k']}
        S['lab'] = [lab.get(k, 'none') for k in S.index]
        for rr in ('03', '05', '10'):
            t = S[S['lab'] == 'true']
            c, ch = t[f'c{rr}'].median(), t[f'ch{rr}'].median()
            L.append(f"| {LR.NAMES[var]} | {LR.RLAB[rr]} | {c:.0f} | {ch:.2f} | {c / max(ch, 1e-9):.1f} | "
                     f"{S.loc[S['lab'] == 'wrong', f'c{rr}'].median():.0f} | "
                     f"{S.loc[S['lab'] == 'control', f'c{rr}'].median():.0f} |")
    txt = '\n'.join(L)
    (E.E2E / 'r11_ratios.md').write_text(txt)
    print(txt)


# ---- preparation ----------------------------------------------------------------------------------------------------
def _maps(spec, site):
    import cand_cover as CC
    from scipy.spatial import cKDTree
    z = np.load(CC.build_map(spec, site, 'v5sub') / 'landmarks.npz')
    tag = z['tag'] if 'tag' in z.files else np.zeros(len(z['xyz']), np.int8)
    out = {}
    for t in np.unique(tag):
        x = z['xyz'][tag == t]
        out[int(t)] = (cKDTree(x), cKDTree(x[:, :2]))
    return out


def _assign(tree, q, dim):
    """Offsets of one-to-one nearest neighbours within GATE (the closest query landmark keeps a map landmark)."""
    d, j = tree.query(q[:, :dim], distance_upper_bound=GATE)
    ok = np.isfinite(d)
    out = np.full(len(q), np.inf, np.float32)
    idx = np.flatnonzero(ok)
    if len(idx):
        order = idx[np.argsort(d[idx], kind='stable')]
        _, first = np.unique(j[order], return_index=True)
        keep = order[first]
        out[keep] = d[keep]
    return out


def _pose_data(maps, mtag, x, ty, R, t):
    q = x @ R.T + t
    d3 = np.full(len(q), np.inf, np.float32)
    d2 = np.full(len(q), np.inf, np.float32)
    n3 = np.zeros(len(q), np.int16)
    n2 = np.zeros(len(q), np.int16)
    for typ in np.unique(ty):
        m = ty == typ
        if mtag.get(typ) is None:
            continue
        t3, t2 = maps[mtag[typ]]
        d3[m] = _assign(t3, q[m], 3)
        d2[m] = _assign(t2, q[m], 2)
        n3[m] = t3.query_ball_point(q[m], RHO, return_length=True)
        n2[m] = t2.query_ball_point(q[m][:, :2], RHO, return_length=True)
    return dict(d3=d3, d2=d2, n3=n3, n2=n2)


def _dedup(x, ty, r=0.5):
    """Effective landmarks: one per cluster of query landmarks of the same type within r (growing horizon: the
    same landmark seen from several views)."""
    from scipy.spatial import cKDTree
    keep = np.zeros(len(x), bool)
    for typ in np.unique(ty):
        idx = np.flatnonzero(ty == typ)
        tree = cKDTree(x[idx])
        taken = np.zeros(len(idx), bool)
        for k in range(len(idx)):
            if taken[k]:
                continue
            keep[idx[k]] = True
            taken[tree.query_ball_point(x[idx[k]], r)] = True
    return keep


def cmd_prep(a):
    spec, groups, grow, suf = LR.VARIANTS[a.variant]
    Ls = LR.lists(a.variant)
    T = B.truth()
    Q = E.queries('tune')
    QI = Q.set_index('uid')
    odo = {s: B.odometry(s) for s in Q['sequence'].unique()} if grow else {}
    hz = E._horizon_grow(Q, B.views_items('tune'), 60.0, 10.0) if grow else {}
    mtag = {0: 0, 1: 1} if '+' in spec else ({1: 0} if spec.startswith('topview') else {0: 0})
    cache, maps, rows = {}, {}, []
    for r in Ls.to_dict('records'):
        if not r['k']:
            continue
        t0 = time.perf_counter()
        if r['map_site'] not in maps:
            maps[r['map_site']] = _maps(spec, r['map_site'])
        x, tg = LR._query(spec, grow, r, cache, odo, hz, QI)
        ty = types_of(a.variant, tg)
        k = min(5, r['k'])
        hyp = [_pose_data(maps[r['map_site']], mtag, x, ty, r['R'][i], r['t'][i]) for i in range(k)]
        tru = None
        if r['form'] == 'B':                                 # detector statistics only (evaluation)
            Tl = T[r['uid']] @ np.block([[r['Rlev'].T, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
            tru = _pose_data(maps[r['map_site']], mtag, x, ty, Tl[:3, :3], Tl[:3, 3])
        rows.append(dict(uid=r['uid'], form=r['form'], ty=ty.astype(np.int8), keep=_dedup(x, ty) if grow else None,
                         hyp=hyp, tru=tru, t_prep=time.perf_counter() - t0))
    pd.to_pickle(rows, D.DENSE / f'r11_{a.variant}.pkl')
    print(f'r11_{a.variant}.pkl: {len(rows)} queries', flush=True)


# ---- statistics and rule ------------------------------------------------------------------------------------------
def detector_stats(P, keep_seq=None, seq_of=None, where='tru', two_d=False):
    """p_d and sigma per type from the offsets at the true pose (or at the engine pose of true first hypotheses)."""
    out = {}
    two_all = two_d
    for typ in (0, 1):
        two_d = two_all and typ == 1           # the 2-D form applies to the top-view corners only
        dd, lam, n_all = [], [], 0
        for r in P:
            if keep_seq is not None and not keep_seq(seq_of[r['uid']]):
                continue
            src = r['tru'] if where == 'tru' else (r['hyp'][0] if r.get('first_true') else None)
            if src is None:
                continue
            m = r['ty'] == typ
            if not m.any():
                continue
            d = src['d2' if two_d else 'd3'][m]
            n_all += int(m.sum())
            dd.append(d)
            lam.append(src['n2' if two_d else 'n3'][m])
        if not n_all:
            continue
        d = np.concatenate(dd)
        lam = np.concatenate(lam).astype(float) / (np.pi * RHO ** 2 if two_d else 4 / 3 * np.pi * RHO ** 3)
        sig = float(np.median(d[d <= 1.0]) / (RAY2 if two_d else CHI3))
        g = 3 * sig
        vol = np.pi * g ** 2 if two_d else 4 / 3 * np.pi * g ** 3
        clutter = float(np.mean(1 - np.exp(-lam * vol)))
        share = float(np.mean(d <= g))
        pd_ = float(np.clip((share - clutter) / (1 - clutter), 0.01, 0.99))
        out[typ] = dict(sigma=sig, p_d=pd_, share=share, clutter=clutter, n=n_all)
    return out


def score(pdat, ty, stats, keep=None, two_d_corners=False, cells=None):
    """S = sum of l_i over the query landmarks (keep: effective landmarks; cells: one mean l per structure cell)."""
    if cells is not None:
        li = np.zeros(len(ty))
        for typ, st in stats.items():
            m = ty == typ
            if m.any():
                li[m] = _li(pdat, m, st, two_d_corners and typ == 1)
        known = np.isin(ty, list(stats))
        _, inv = np.unique(cells[known], return_inverse=True)
        return float(np.sum(np.bincount(inv, li[known]) / np.bincount(inv)))
    S = 0.0
    for typ, st in stats.items():
        m = ty == typ
        if keep is not None:
            m &= keep
        if not m.any():
            continue
        two = two_d_corners and typ == 1
        d = pdat['d2' if two else 'd3'][m].astype(float)
        lam = pdat['n2' if two else 'n3'][m].astype(float) / (np.pi * RHO ** 2 if two else 4 / 3 * np.pi * RHO ** 3)
        lam = np.maximum(lam, 1.0 / (np.pi * RHO ** 2 if two else 4 / 3 * np.pi * RHO ** 3))
        sig, p = st['sigma'], st['p_d']
        f = np.exp(-d ** 2 / (2 * sig ** 2)) / ((2 * np.pi * sig ** 2) ** (1.0 if two else 1.5))
        inside = d <= 3 * sig
        S += float(np.sum(np.where(inside, np.log((1 - p) + p * f / lam), np.log(1 - p))))
    return S


def _li(pdat, m, st, two):
    d = pdat['d2' if two else 'd3'][m].astype(float)
    lam = pdat['n2' if two else 'n3'][m].astype(float) / (np.pi * RHO ** 2 if two else 4 / 3 * np.pi * RHO ** 3)
    lam = np.maximum(lam, 1.0 / (np.pi * RHO ** 2 if two else 4 / 3 * np.pi * RHO ** 3))
    sig, p = st['sigma'], st['p_d']
    f = np.exp(-d ** 2 / (2 * sig ** 2)) / ((2 * np.pi * sig ** 2) ** (1.0 if two else 1.5))
    return np.where(d <= 3 * sig, np.log((1 - p) + p * f / lam), np.log(1 - p))


CELL = 2.0                    # structure cell of the correction (m)


def decide(Sv, t, rule, logH):
    """(candidate index, posterior margin M)."""
    i = 0 if rule == 'a' else int(np.argmax(Sv))
    dist = np.hypot(*(t[:len(Sv), :2] - t[i, :2]).T)
    oth = [Sv[j] for j in range(len(Sv)) if j != i and dist[j] > 5.0]
    den = np.logaddexp.reduce(np.array(oth + [logH]))
    return i, Sv[i] - den


def cmd_table(a):
    from ellipse_recog.core.decision import log10_nfa
    out = ['# Round 11: likelihood-ratio rule (tuning, 1,294 queries)', '']
    out += [Path(E.E2E / 'r11_ratios.md').read_text(), '']
    rows, stat_rows, cal_rows, lam_rows = [], [], [], []
    for var in ('A', 'B', 'C', 'D'):
        Ls = LR.lists(var).set_index(['form', 'uid'])
        P = pd.read_pickle(D.DENSE / f'r11_{var}.pkl')
        seq_of = {r['uid']: Ls.loc[(r['form'], r['uid']), 'sequence'] for r in P}
        for r in P:
            q = Ls.loc[(r['form'], r['uid'])]
            r['lab'], r['t'], r['env'], r['n'] = q['lab'], q['t'], q['env'], q['n']
            r['first_true'] = r['form'] == 'B' and q['lab'][0] == 'true'
        # H of the present bound from the stored lists: log10 H = bound - log10 P(Binomial(n, p) >= k)
        Hs = {}
        spec, groups, grow, suf = LR.VARIANTS[var]
        for form in LR.FORMS:
            Hd = pd.read_pickle(D.DENSE / f"{D.stem('tune', spec, groups)}_{form}_hyps{'_grow' if grow else ''}{suf}.pkl")
            for h in Hd.to_dict('records'):
                if isinstance(h.get('t'), np.ndarray):
                    lh = float(h['bound'][0]) - log10_nfa(int(h['count'][0]), int(h['n']), float(h['p'][0]), 1)
                    Hs[(form, h['uid'])] = lh * np.log(10)
        for r in P:
            r['logH'] = Hs[(r['form'], r['uid'])]
        seqs = sorted(set(seq_of.values()))
        # structure cells of the query landmarks (levelled query frame)
        spec_, _, grow_, _ = LR.VARIANTS[var]
        Q = E.queries('tune')
        QI = Q.set_index('uid')
        odo = {s: B.odometry(s) for s in Q['sequence'].unique()} if grow_ else {}
        hz = E._horizon_grow(Q, B.views_items('tune'), 60.0, 10.0) if grow_ else {}
        cache, cells = {}, {}
        for r in P:
            if r['uid'] not in cells:
                q = Ls.loc[(r['form'], r['uid'])].to_dict()
                q['uid'] = r['uid']
                x, _ = LR._query(spec_, grow_, q, cache, odo, hz, QI)
                c = np.floor(x / CELL).astype(np.int64)
                cells[r['uid']] = (c[:, 0] * 100003 + c[:, 1]) * 100003 + c[:, 2]
            r['cells'] = cells[r['uid']]
        t_prep = float(np.median([r['t_prep'] for r in P]))
        variants_stats = [('true pose', 'tru', False), ('engine pose', 'eng', False)]
        if var in ('B', 'C', 'D'):
            variants_stats.append(('true pose, corners 2-D', 'tru', True))
        for sname, where, two in variants_stats:
            st_all = detector_stats(P, where=where, two_d=two)
            stat_rows.append(f"| {LR.NAMES[var]} | {sname} | " + ' | '.join(
                f"{['objects', 'corners'][t]}: sigma {s['sigma']:.3f} m, p_d {s['p_d']:.2f} (share {s['share']:.2f}, "
                f"clutter {s['clutter']:.3f}, n {s['n']})" for t, s in st_all.items()) + ' |')
            for corr in (['none', 'dedup', 'cells'] if grow else ['none', 'cells']):
                for rule in ('a', 'b'):
                    t0 = time.perf_counter()
                    M_all = []
                    for r in P:
                        Sv = np.array([score(h, r['ty'], st_all, r['keep'] if corr == 'dedup' else None, two,
                                             r['cells'] if corr == 'cells' else None) for h in r['hyp']])
                        i, M = decide(Sv, r['t'], rule, r['logH'])
                        M_all.append((i, M))
                    t_q = (time.perf_counter() - t0) / len(P)
                    # leave-one-sequence-out: statistics from the other 5 sequences
                    M_lo = {}
                    for s in seqs:
                        st_f = detector_stats(P, keep_seq=lambda x, s=s: x != s, seq_of=seq_of, where=where, two_d=two)
                        for k, r in enumerate(P):
                            if seq_of[r['uid']] != s:
                                continue
                            Sv = np.array([score(h, r['ty'], st_f, r['keep'] if corr == 'dedup' else None, two,
                                                 r['cells'] if corr == 'cells' else None) for h in r['hyp']])
                            M_lo[k] = decide(Sv, r['t'], rule, r['logH'])
                    for eps in EPS:
                        thr = np.log((1 - eps) / eps)

                        def tally(MM, sel=None):
                            o = dict(true=0, near=0, wrong=0, control=0, tin=0, tout=0, fold={})
                            for k, r in enumerate(P):
                                i, M = MM[k]
                                if M < thr:
                                    continue
                                lab = r['lab'][i] if r['form'] == 'B' else 'control'
                                o[lab] += 1
                                if lab == 'true':
                                    o['tin' if r['env'] == 'indoor' else 'tout'] += 1
                                if lab in ('wrong', 'control'):
                                    s = seq_of[r['uid']]
                                    o['fold'][s] = o['fold'].get(s, 0) + 1
                            return o
                        o = tally(M_all)
                        lo = tally(M_lo)
                        negs = sorted(((M_all[k][1], k) for k, r in enumerate(P)
                                       if (r['form'] != 'B' or r['lab'][M_all[k][0]] == 'wrong')), reverse=True)[:3]
                        nt = []
                        for M, k in negs:
                            r = P[k]
                            q = Ls.loc[(r['form'], r['uid'])]
                            if r['form'] == 'B':
                                typ = 'Christ Church turn' if q['site'] == B.CC else f"own site {q['site'][:6]}"
                            else:
                                typ = 'Keble look-alike' if (q['site'] == B.CC and q['map_site'] == B.KC) else \
                                    f"control {q['site'][:6]} on {q['map_site'][:6]}"
                            nt.append(f'{M:.1f} {typ}')
                        lab = sname + {'none': '', 'dedup': ', effective landmarks (0.5 m)',
                                       'cells': ', structure cells (2 m)'}[corr]
                        rows.append(f"| {LR.NAMES[var]} | {lab} | {rule} | {eps:g} | {o['true']} / {o['near']} / "
                                    f"{o['wrong']} | {o['tin']} / {o['tout']} | {o['control']} | {lo['true']} / "
                                    f"{lo['near']} / {lo['wrong']}, {lo['control']} | "
                                    f"{', '.join(f'{s[11:]} {n}' for s, n in lo['fold'].items()) or 'none'} | "
                                    f"{'; '.join(nt)} | {1000 * t_q:.2f} + {1000 * t_prep:.1f} |")
                        cal_rows.append((var, lab, rule, eps, o['wrong'] / 1294, o['control'] / 2588))
        # density estimates: local (map within 3 m) against the moved copies (round 10, r = 1 m)
        S10 = pd.read_pickle(D.DENSE / f'r10_{var}.pkl')
        S10 = S10[S10['i'] == 0]
        lam_copy = -np.log(np.clip(1 - S10['ch10'] / S10['n'], 1e-6, 1)) / (4 / 3 * np.pi)
        lam_loc = np.array([np.median(r['hyp'][0]['n3'] / (4 / 3 * np.pi * RHO ** 3)) for r in P])
        lam_rows.append(f'| {LR.NAMES[var]} | {np.median(lam_loc):.4f} | {np.median(lam_copy):.4f} |')
    out += ['## Detector statistics (tuning)', '', '| variant | measured at | statistics |', '|---|---|---|'] + stat_rows
    out += ['', '## Local density of map landmarks per m^3 (median per query, first hypothesis)', '',
            '| variant | map within 3 m | moved copies (round 10, r = 1 m) |', '|---|---|---|'] + lam_rows
    out += ['', '## Rule (posterior margin >= log((1 - eps) / eps))', '',
            '| variant | statistics | rule | eps | found / near / wrong | indoor / outdoor | control | leave-one-out: '
            'found / near / wrong, control | false answers per fold | strongest negatives (margin) | ms per query: '
            'rule + offsets and densities |',
            '|---|---|---|---|---|---|---|---|---|---|---|'] + rows
    out += ['', '## Calibration: observed false-answer shares against eps', '',
            '| variant | statistics | rule | eps | wrong / 1,294 | control / 2,588 |', '|---|---|---|---|---|---|']
    out += [f'| {v} | {l} | {r} | {e:g} | {w:.4f} | {c:.4f} |' for v, l, r, e, w, c in cal_rows]
    txt = '\n'.join(out)
    (E.E2E / 'r11report_tune.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['ratios', 'prep', 'table'])
    ap.add_argument('--variant', default='C')
    a = ap.parse_args()
    {'ratios': cmd_ratios, 'prep': cmd_prep, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
