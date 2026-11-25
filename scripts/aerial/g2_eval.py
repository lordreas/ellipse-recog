"""Second geometric check (agent geo2): order and decision on the stored statistics of ``g2_check.py``, evaluated
with the protocol of the image check (docs/sat_imgcheck.md sections 1-3; tune part only).

    env -u PYTHONPATH uv run python scripts/aerial/g2_eval.py --name tk2460-t12-s0-rts --scores t2 llr ... \
        [--N 100 300] [--csv SCORE] [--write-list SCORE]

Per score (a column of the statistics or an expression of them, ``SCORES``): the N first hypotheses of the list are
ordered by the score (ties by list order); the first is the answer (its refined pose). Rules, each with the threshold
from one half of the queries (even / odd query index) applied to the other half: ``abs`` = the score of the answer
above the largest score of a chosen wrong place (beyond 50 m) and of a chosen control answer of the calibration half;
``gap`` = the same with the margin to the best hypothesis farther than 10 m from the answer; ``tail`` = the
exponential tail of the scores of all wrong hypotheses of the half (1e-3 false acceptances per query with N wrong
hypotheses, the frozen rule of the image check). Labels (evaluation only): found = 10 m and 5 deg, wrong place =
beyond 50 m (truth of the pieces run). ``--csv``: per-query files results/g2-<name>-<score>-n<N>-<rule>.csv and the
control's -nim file; ``--write-list``: results/pc-hyp1000-g2-<name>.npz (and -nim) sorted by the score.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

RES = f'{OUT}/results'
RUNS = f'{OUT}/pieces_runs'
TRUTH = {0: f'{RUNS}/ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512/s0/queries.npz',
         3: f'{RUNS}/tk_h24800_p5o200_s3q8k_t12_kbL_b512/s3/queries.npz',
         'tk625': f'{RUNS}/ky_h12500_p5_dircd12k_h25_kbL_t12q4k_b512/s0/queries.npz'}
FOUND_M, FOUND_DEG, WRONG_M, GAP_M = 10.0, 5.0, 50.0, 10.0

# named scores: expressions of the statistics (arrays queries x N)
SCORES = {
    'list': '-k',                                     # the list order itself
    'tmax': 'np.maximum(np.maximum(t2, t1p5), np.maximum(t1, t0p7))',
    'tsum': 't2 + t1p5 + t1 + t0p7',
    'llr_sym': 'llr + llr_rev',
    'llr_tmax': 'llr + tmax',
    'lsd': 'llr_dd + llr_rev_dd',                    # soft count both ways with the local direction density
}


def ang_diff(a, b):
    return np.degrees(np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi))


def load(name: str, truth_t=None, truth_h=None, truth: bool = True):
    """Statistics of ``g2_check.py`` with the list poses; ``truth=False`` (a held-out part): no truth is read and no
    label is made (enough for ``write_list``)."""
    z = np.load(f'{RES}/g2-stats-{name}.npz')
    d = {k: z[k] for k in z.files}
    lst = np.load(f'{RES}/{str(d["list"])}.npz')
    N = int(d['N'])
    d['k'] = np.broadcast_to(np.arange(N), d['c2'].shape).astype(float)
    d['valid'] = np.isfinite(d['c2'])
    d['lt'] = lst['t'][:len(d['frame']), :N, :2]
    d['lh'] = lst['head'][:len(d['frame']), :N]
    d['lcount'] = lst['count'][:len(d['frame']), :N]
    d['lscore'] = lst['score'][:len(d['frame']), :N]
    d['lvotes'] = lst['votes'][:len(d['frame']), :N]
    d['lpiece'] = lst['piece'][:len(d['frame']), :N]
    rp = f'{RES}/g2-ring-{name}.npz'
    if os.path.exists(rp):                            # ring uniqueness of the best hypotheses (g2_ring.py)
        r = np.load(rp)
        d['ring'] = {k: r[k] for k in r.files}
    # refined pose (no refit: the list pose)
    d['rt'] = np.stack([d['tx'], d['ty']], -1)
    d['rh'] = d['head']
    if not truth:
        return d
    qz = np.load(TRUTH['tk625' if name.startswith('tk625') else int(d['strip'])])
    assert np.array_equal(qz['frame'][:len(d['frame'])], d['frame'])
    tt, th = qz['t'][:len(d['frame'])], np.arctan2(qz['R'][:, 1, 0], qz['R'][:, 0, 0])[:len(d['frame'])]
    for pre, t, h in (('l', d['lt'], d['lh']), ('r', d['rt'], d['rh'])):
        d[f'{pre}dist'] = np.hypot(*(t - tt[:, None, :]).transpose(2, 0, 1))
        d[f'{pre}dang'] = ang_diff(h, th[:, None])
        d[f'{pre}true'] = (d[f'{pre}dist'] <= FOUND_M) & (d[f'{pre}dang'] <= FOUND_DEG)
    return d


def score_of(d, expr: str):
    env = dict(np=np, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)})
    for k, e in SCORES.items():
        if k in expr and k not in d:
            env[k] = eval(e, env)
    s = np.asarray(eval(SCORES.get(expr, expr), env), np.float64)
    return np.where(d['valid'] & np.isfinite(s), s, -np.inf)


def choose(d, score, N: int):
    """Per query: the answer (index), its score, the margin to the best hypothesis farther than GAP_M from it."""
    Qn = score.shape[0]
    j = np.full(Qn, -1)
    s1 = np.full(Qn, -np.inf)
    gap = np.full(Qn, -np.inf)
    for q in range(Qn):
        sc = score[q, :N]
        if not np.isfinite(sc).any():
            continue
        k = int(np.argmax(sc))                         # ties: the first in list order
        j[q], s1[q] = k, sc[k]
        far = np.hypot(*(d['rt'][q, :N] - d['rt'][q, k]).T) > GAP_M
        far &= np.isfinite(sc)
        gap[q] = sc[k] - (sc[far].max() if far.any() else 0.0)
    return j, s1, gap


def post(d, score, j, N: int, kappa: float, tau: float):
    """Margin of the answer against every other place AND against 'none of them' (score kappa): s1 - tau *
    logsumexp({s_i / tau: hypotheses farther than GAP_M} + {kappa / tau}). With tau -> 0 it is min(gap, s1 - kappa)."""
    from scipy.special import logsumexp
    out = np.full(len(j), -np.inf)
    for q in range(len(j)):
        if j[q] < 0:
            continue
        sc = score[q, :N]
        far = (np.hypot(*(d['rt'][q, :N] - d['rt'][q, j[q]]).T) > GAP_M) & np.isfinite(sc)
        v = np.r_[sc[far], kappa]
        out[q] = sc[j[q]] - (tau * logsumexp(v / tau) if tau > 0 else v.max())
    return out


def ring_value(d, j, rule: str):
    """Ring uniqueness of the answer: z = (value - ring mean) / ring std, or value - ring maximum; -inf when the
    answer is not among the hypotheses of the ring file."""
    out = np.full(len(j), -np.inf)
    R = d.get('ring')
    if R is None:
        return out
    for q in range(len(j)):
        r = np.flatnonzero(R['index'][q] == j[q])
        if j[q] >= 0 and len(r):
            r = r[0]
            out[q] = ((R['v0'][q, r] - R['ring_mean'][q, r]) / max(R['ring_std'][q, r], 1e-9) if rule == 'rz'
                      else R['v0'][q, r] - R['ring_max'][q, r])
    return out


def zq(score, j, N: int):
    """(score of the answer - mean of the others) / their standard deviation, per query."""
    out = np.full(len(j), -np.inf)
    for q in range(len(j)):
        sc = score[q, :N]
        ok = np.isfinite(sc)
        ok[j[q]] = False
        if j[q] >= 0 and ok.sum() > 2:
            out[q] = (score[q, j[q]] - sc[ok].mean()) / max(sc[ok].std(), 1e-9)
    return out


def outcome(d, q, j, in_map=True):
    if j < 0:
        return 'none'
    if not in_map:
        return 'wrong_place'
    if d['rdist'][q, j] <= FOUND_M and d['rdang'][q, j] <= FOUND_DEG:
        return 'found'
    if d['rdist'][q, j] > WRONG_M:
        return 'wrong_place'
    return 'near'


def tail_threshold(score, d, rows, N, p_query=1e-3, q_u=0.99):
    v = []
    for q in rows:
        sc = score[q, :N]
        v.append(sc[np.isfinite(sc) & (d['rdist'][q, :N] > WRONG_M)])
    v = np.concatenate(v)
    u = float(np.quantile(v, q_u))
    beta = float((v[v > u] - u).mean())
    return u + beta * math.log(N * (1 - q_u) / p_query)


def dvalue(x, sc, j, s1, g1, rule: str, N: int):
    """The value of the answer that a rule tests against its threshold."""
    if rule == 'abs' or rule.startswith('tail'):
        return s1
    if rule == 'gap':
        return g1
    if rule.startswith('mix'):                         # mix<l>: margin + l * score (a line between gap and abs)
        return g1 + float(rule[3:]) * s1
    if rule == 'zq':                                   # the answer against the other hypotheses of its query
        return zq(sc, j, N)
    if rule in ('rz', 'rmax'):                         # ring uniqueness of the answer (soft count)
        return ring_value(x, j, rule)
    if rule.startswith('post'):                        # post<kappa>_<tau>: margin to the others and to 'none'
        kappa, tau = (float(v) for v in rule[4:].split('_'))
        return post(x, sc, j, N, kappa, tau)
    raise ValueError(rule)


def evaluate(d, c, expr: str, N: int, rule: str):
    """Counts of one score, N and rule (thresholds from the other half). ``c``: the control statistics. A rule name
    ending in '+o' also takes the own control into its calibration: the best hypothesis of each in-map query of the
    half after every hypothesis within 50 m of the truth is removed (evaluation only, as the image check's own
    control); its acceptances on the counted half are reported as 'own'."""
    own = rule.endswith('+o')
    rule = rule[:-2] if own else rule
    sc, scc = score_of(d, expr), score_of(c, expr)
    j, s1, g1 = choose(d, sc, N)
    jc, s1c, g1c = choose(c, scc, N)
    v, vc = dvalue(d, sc, j, s1, g1, rule, N), dvalue(c, scc, jc, s1c, g1c, rule, N)
    sco = np.where((d['rdist'] <= WRONG_M) | (d['ldist'] <= WRONG_M), -np.inf, sc)
    jo, s1o, g1o = choose(d, sco, N)
    vo = dvalue(d, sco, jo, s1o, g1o, rule, N)
    Qn = len(j)
    halves = {'even': np.arange(0, Qn, 2), 'odd': np.arange(1, Qn, 2)}
    thr = {}
    for h, rows in halves.items():
        if rule.startswith('tail'):                    # tail[<p>]: false acceptances per query (default 1e-3)
            pq = float(rule[4:]) if len(rule) > 4 else 1e-3
            thr[h] = max(tail_threshold(sc, d, rows, N, pq), tail_threshold(scc, c, rows, N, pq))
        else:
            w = [v[q] for q in rows if j[q] >= 0 and d['rdist'][q, j[q]] > WRONG_M]
            w += [vc[q] for q in rows if jc[q] >= 0]
            if own:
                w += [vo[q] for q in rows if jo[q] >= 0]
            thr[h] = max(w) if w else -np.inf
    rows, crow = [], []
    for q in range(Qn):
        half = 'even' if q % 2 == 0 else 'odd'
        th = thr['odd' if half == 'even' else 'even']
        acc = bool(j[q] >= 0 and v[q] > th)
        o = outcome(d, q, j[q]) if j[q] >= 0 else 'none'
        k = j[q]
        rows.append(dict(frame=int(d['frame'][q]), half=half, N=N, rule=rule, thr=th, chosen=int(k), score2=s1[q],
                         margin=g1[q], accepted=acc, te=d['rdist'][q, k] if k >= 0 else np.nan,
                         re=d['rdang'][q, k] if k >= 0 else np.nan, found=acc and o == 'found',
                         near=acc and o == 'near', wrong_place=acc and o == 'wrong_place',
                         true_in_N=bool(d['ltrue'][q, :N].any()), true_first=bool(k >= 0 and o == 'found'),
                         list_first_true=bool(d['ltrue'][q, 0]), scale=d['scale'][q, k] if k >= 0 else np.nan,
                         count2=d['c2'][q, k] if k >= 0 else np.nan, own_accepted=bool(jo[q] >= 0 and vo[q] > th)))
        kc = jc[q]
        acc_c = bool(kc >= 0 and vc[q] > th)
        crow.append(dict(frame=int(c['frame'][q]), half=half, N=N, rule=rule, thr=th, chosen=int(kc), score2=s1c[q],
                         margin=g1c[q], accepted=acc_c, te=c['rdist'][q, kc] if kc >= 0 else np.nan,
                         re=c['rdang'][q, kc] if kc >= 0 else np.nan, found=False, near=False, wrong_place=acc_c,
                         true_in_N=bool(c['ltrue'][q, :N].any()), true_first=False, list_first_true=False,
                         scale=c['scale'][q, kc] if kc >= 0 else np.nan, count2=c['c2'][q, kc] if kc >= 0 else np.nan))
    df, cf = pd.DataFrame(rows), pd.DataFrame(crow)
    assert not cf.true_in_N.any(), 'the control holds a true hypothesis'
    return df, cf, thr


def summary(df, cf):
    return dict(true_in_N=int(df.true_in_N.sum()), first=int(df.true_first.sum()), found=int(df.found.sum()),
                near=int(df.near.sum()), wrong=int(df.wrong_place.sum()), ctrl=int(cf.accepted.sum()),
                own=int(df.own_accepted.sum()))


def write_list(d, c, expr, name, N):
    """Re-scored lists: the first N hypotheses sorted by the score, refined pose, score2, scale, old index."""
    for dd, nm in ((d, name), (c, name.replace('-s0-', '-s0-nim-').replace('-s3-', '-s3-nim-'))):
        sc = score_of(dd, expr)[:, :N]
        Qn = sc.shape[0]
        o = np.argsort(-sc, axis=1, kind='stable')
        g = lambda a: np.take_along_axis(a[:, :N], o, 1)  # noqa: E731
        t = np.concatenate([np.stack([dd['tx'], dd['ty']], -1)[:, :N], np.zeros((Qn, N, 1))], -1)
        t = np.take_along_axis(t, o[:, :, None], 1)
        valid = np.take_along_axis(np.isfinite(sc), o, 1)
        out = dict(frame=dd['frame'], count=np.where(valid, g(dd['c2']), -1).astype(np.int32),
                   votes=g(dd['lvotes']).astype(np.int32), t=np.where(valid[:, :, None], t, np.nan),
                   head=np.where(valid, g(dd['head']), np.nan), piece=g(dd['lpiece']).astype(np.int32),
                   score=np.where(valid, g(dd['lscore']), np.nan), score2=np.where(valid, g(sc), np.nan),
                   scale=np.where(valid, g(dd['scale']), np.nan), old_index=o.astype(np.int32),
                   count_list=g(dd['lcount']).astype(np.int32))
        path = f'{RES}/pc-hyp1000-g2-{nm}.npz'
        np.savez(path + '.tmp.npz', score2_expr=expr, **out)
        os.replace(path + '.tmp.npz', path)
        print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True, help='statistics g2-stats-<name>.npz; the control is <name> with -nim')
    ap.add_argument('--scores', nargs='+', default=['list', 'c2', 't2', 'tmax'])
    ap.add_argument('--N', type=int, nargs='+', default=[100, 300])
    ap.add_argument('--rules', nargs='+', default=['abs', 'gap', 'tail'])
    ap.add_argument('--csv', default=None, help='score whose per-query files are written')
    ap.add_argument('--write-list', default=None, help='score of the re-scored lists')
    ap.add_argument('--json', default=None, help='write all summaries to results/g2-<json>.json')
    ap.add_argument('--no-truth', action='store_true', help='a held-out part: read no truth, evaluate nothing, '
                    'only write the re-scored lists (--write-list, N = the largest --N)')
    a = ap.parse_args()
    cname = a.name.replace('-s0-', '-s0-nim-').replace('-s3-', '-s3-nim-')
    if a.no_truth:
        assert a.write_list, '--no-truth only writes the re-scored lists'
        write_list(load(a.name, truth=False), load(cname, truth=False), a.write_list, a.name, max(a.N))
        return
    d, c = load(a.name), load(cname)
    allsum = {}
    print(f'{a.name}: queries {len(d["frame"])}; list first true {int(d["ltrue"][:, 0].sum())}')
    for expr in a.scores:
        for N in a.N:
            line = f'{expr:>10s} N={N}:'
            for rule in a.rules:
                df, cf, thr = evaluate(d, c, expr, N, rule)
                s = summary(df, cf)
                allsum[f'{expr}|{N}|{rule}'] = dict(s, thr_even_cal=thr['even'], thr_odd_cal=thr['odd'])
                if rule == a.rules[0]:
                    line += f' inN {s["true_in_N"]} first {s["first"]} |'
                line += f' {rule} {s["found"]}/{s["near"]}/{s["wrong"]}/{s["ctrl"]}({s["own"]})'
                if a.csv == expr:
                    base = f'{RES}/g2-{a.name}-{expr}-n{N}-{rule}'
                    df.to_csv(base + '.csv', index=False)
                    cf.to_csv(f'{RES}/g2-{cname}-{expr}-n{N}-{rule}.csv', index=False)
            print(line, flush=True)
    if a.json:
        json.dump(allsum, open(f'{RES}/g2-{a.json}.json', 'w'), indent=1)
    if a.write_list:
        write_list(d, c, a.write_list, a.name, max(a.N))


if __name__ == '__main__':
    main()
