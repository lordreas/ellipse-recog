"""Evaluation of the literature studies (agent "litideas"): order and one-view decision on statistics arrays
(queries x N hypotheses), with the protocol of ``g2_eval.py`` (labels: found = 10 m and 5 deg, wrong place = beyond
50 m; tail rule 1e-3 with the threshold of each half from the other half, the larger of the in-map and the control
values) and the frozen form (threshold from all 204 queries, in-sample). The truth enters only here.

    M="scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python"
    $M scripts/aerial/li_eval.py ref                         # the present check: 178 first, 139 / 138 one view
    $M scripts/aerial/li_eval.py l2 --name r1                # L2 statistics li-l2-stats-s0[-nim]-r1.npz
    $M scripts/aerial/li_eval.py g2 --name li-scan-a100-s0-rts   # L1 lists after the second check (g2_check.py)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import g2_eval as G
import li_common as LC

RES = LC.RES


def labelled(d, nq, N, truth=True):
    """Add the label arrays of ``g2_eval.load`` (rdist, rdang, rtrue; ldist, ldang, ltrue) to a statistics dict."""
    if not truth:
        return d
    tt, th = LC.truth(0)
    tt, th = tt[:nq], th[:nq]
    for pre, t, h in (('l', d['lt'], d['lh']), ('r', d['rt'], d['rh'])):
        d[f'{pre}dist'] = np.hypot(*(t - tt[:, None, :]).transpose(2, 0, 1))
        d[f'{pre}dang'] = G.ang_diff(h, th[:, None])
        d[f'{pre}true'] = (d[f'{pre}dist'] <= G.FOUND_M) & (d[f'{pre}dang'] <= G.FOUND_DEG)
    return d


def load_stats(path: str, valid_key: str, truth: bool = True):
    """A statistics file with per-hypothesis arrays (queries, N) in list order, the refined pose (head, tx, ty) and
    the list name (``list``) for the list poses."""
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    lst = np.load(f'{RES}/{str(d["list"])}.npz')
    N = int(d['N'])
    nq = len(d['frame'])
    d['k'] = np.broadcast_to(np.arange(N), d[valid_key].shape).astype(float)
    d['valid'] = np.isfinite(d[valid_key])
    d['lt'] = lst['t'][:nq, :N, :2]
    d['lh'] = lst['head'][:nq, :N]
    d['rt'] = np.stack([d['tx'], d['ty']], -1)
    d['rh'] = d['head']
    if 'lsd' in d and 'llr_dd' not in d:              # g2_eval names lsd = llr_dd + llr_rev_dd
        d['llr_dd'], d['llr_rev_dd'] = d['lsd'], np.zeros_like(d['lsd'])
    d.setdefault('scale', np.ones_like(d['head']))
    d.setdefault('c2', d.get('kmax', np.full_like(d['head'], np.nan)))
    return labelled(d, nq, N, truth)


def frozen(d, c, expr: str, N: int, thr: float | None = None, p_query: float = 1e-3):
    """One-view rule with one threshold for all queries: ``thr`` given, or the tail rule from ALL queries of the
    in-map and the control statistics (the larger value; in-sample)."""
    sc, scc = G.score_of(d, expr), G.score_of(c, expr)
    rows = np.arange(sc.shape[0])
    if thr is None:
        thr = max(G.tail_threshold(sc, d, rows, N, p_query), G.tail_threshold(scc, c, rows, N, p_query))
    j, s1, g1 = G.choose(d, sc, N)
    jc, s1c, g1c = G.choose(c, scc, N)
    out, cout = [], []
    for q in range(len(j)):
        k = j[q]
        o = G.outcome(d, q, k) if k >= 0 else 'none'
        acc = bool(k >= 0 and s1[q] > thr)
        out.append(dict(frame=int(d['frame'][q]), N=N, rule='frozen', thr=thr, chosen=int(k), score=s1[q],
                        margin=g1[q], accepted=acc, te=d['rdist'][q, k] if k >= 0 else np.nan,
                        re=d['rdang'][q, k] if k >= 0 else np.nan, found=acc and o == 'found',
                        near=acc and o == 'near', wrong_place=acc and o == 'wrong_place',
                        true_in_N=bool(d['ltrue'][q, :N].any()), true_first=bool(k >= 0 and o == 'found')))
        kc = jc[q]
        acc_c = bool(kc >= 0 and s1c[q] > thr)
        cout.append(dict(frame=int(c['frame'][q]), N=N, rule='frozen', thr=thr, chosen=int(kc), score=s1c[q],
                         margin=g1c[q], accepted=acc_c, te=c['rdist'][q, kc] if kc >= 0 else np.nan,
                         re=c['rdang'][q, kc] if kc >= 0 else np.nan, found=False, near=False, wrong_place=acc_c,
                         true_in_N=bool(c['ltrue'][q, :N].any()), true_first=False))
    df, cf = pd.DataFrame(out), pd.DataFrame(cout)
    assert not cf.true_in_N.any(), 'the control holds a true hypothesis'
    return df, cf, thr


def summ(df, cf):
    return dict(true_in_N=int(df.true_in_N.sum()), first=int(df.true_first.sum()), found=int(df.found.sum()),
                near=int(df.near.sum()), wrong=int(df.wrong_place.sum()), ctrl=int(cf.accepted.sum()))


def report(tag: str, d, c, scores, N: int, fixed: dict | None = None, write=True):
    """Half-split tail rule and frozen tail rule (and fixed thresholds) for each score; per-query CSV files
    results/li-<tag>-<score>-<rule>.csv and the control's -nim file; returns the summaries."""
    out = {}
    for expr in scores:
        df, cf, thr = G.evaluate(d, c, expr, N, 'tail')
        s = summ(df.rename(columns={'score2': 'score'}), cf)
        s.update(thr_even_cal=thr['even'], thr_odd_cal=thr['odd'])
        out[f'{expr}|tail-halves'] = s
        if write:
            df.to_csv(f'{RES}/li-{tag}-{expr}-tailhalves.csv', index=False)
            cf.to_csv(f'{RES}/li-{tag}-nim-{expr}-tailhalves.csv', index=False)
        df2, cf2, thr2 = frozen(d, c, expr, N)
        s2 = summ(df2, cf2)
        s2['thr'] = thr2
        out[f'{expr}|tail-frozen'] = s2
        if write:
            df2.to_csv(f'{RES}/li-{tag}-{expr}-tailfrozen.csv', index=False)
            cf2.to_csv(f'{RES}/li-{tag}-nim-{expr}-tailfrozen.csv', index=False)
        for name, v in (fixed or {}).get(expr, {}).items():
            df3, cf3, _ = frozen(d, c, expr, N, thr=v)
            s3 = summ(df3, cf3)
            s3['thr'] = v
            out[f'{expr}|{name}'] = s3
            if write:
                df3.to_csv(f'{RES}/li-{tag}-{expr}-{name}.csv', index=False)
                cf3.to_csv(f'{RES}/li-{tag}-nim-{expr}-{name}.csv', index=False)
        line = f'{tag} {expr:>8s} N={N}: in N {s["true_in_N"]}, first {s["first"]}'
        for k, v in out.items():
            if k.startswith(expr + '|'):
                line += f' | {k.split("|")[1]} {v["found"]}/{v["near"]}/{v["wrong"]}/{v["ctrl"]} (thr {v.get("thr", v.get("thr_even_cal")):.2f})'
        print(line, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['ref', 'l2', 'g2'])
    ap.add_argument('--name', default='')
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--scores', nargs='+', default=None)
    a = ap.parse_args()
    fixed = {'lsd': {'thr88': LC.FROZEN_THR[0]}}
    if a.what == 'ref':
        d, c = G.load(LC.STATS[0]), G.load(LC.STATS[0].replace('-s0-', '-s0-nim-'))
        out = report('ref-g2', d, c, a.scores or ['lsd'], a.N, fixed)
        tag = 'ref-g2'
    elif a.what == 'l2':
        d = load_stats(f'{RES}/li-l2-stats-s0-{a.name}.npz', 'kmax')
        c = load_stats(f'{RES}/li-l2-stats-s0-nim-{a.name}.npz', 'kmax')
        tag = f'l2-{a.name}'
        out = report(tag, d, c, a.scores or ['lsd', 'tail_d', 'tail_t', 'kmax'], a.N, fixed)
    else:
        d, c = G.load(a.name), G.load(a.name.replace('-s0-', '-s0-nim-'))
        tag = a.name[3:] if a.name.startswith('li-') else a.name
        tag += '' if a.N == 300 else f'-n{a.N}'
        out = report(tag, d, c, a.scores or ['lsd'], a.N, fixed)
    json.dump(out, open(f'{RES}/li-{tag}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
