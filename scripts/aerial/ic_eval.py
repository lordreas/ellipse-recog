"""Image check, step 2: labels, separation, the decision rule with a threshold from the other half of the tune queries,
the not-in-map control and the per-query result files (brief "imgcheck", docs/sat_imgcheck.md).

    env -u PYTHONPATH uv run python scripts/aerial/ic_eval.py --scores ic-scores-<run>.npz [...] --field goc --stat z
        [--N 5 20 100] [--thr-from <scores npz> ...]

Labels (evaluation only): a hypothesis is true within 10 m and 5 deg of the truth, a wrong place beyond 50 m (truth:
the queries.npz of the pieces run that wrote the hypotheses).

Rule: among the N first hypotheses by count, take the one with the best image score; accept it if its score is above
the threshold. Threshold of a half: the largest score of a chosen wrong place on that half (0 accepted wrong places;
queries whose true hypothesis is absent included); it is applied to the other half (even query index -> odd and back).
With ``--thr-from`` the thresholds are not calibrated here but read from the result files of another run (same
field, statistic and N; each half keeps the threshold it had there): the check whether thresholds of one map size
hold on another.
Not-in-map control: the same queries with every hypothesis within 50 m of the truth removed; the first N of the rest.

Output: results/ic-<run>-<field>_<stat>-n<N>.csv (one row per query), results/ic-<run>-<field>_<stat>.json (counts).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'
RES = f'{OUT}/results'
FOUND_M, FOUND_DEG, WRONG_M = 10.0, 5.0, 50.0


def ang_diff_deg(a, b):
    return np.degrees(np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi))


def truth_of(meta_hyp: str):
    """(frame, R, t) of the queries of the pieces run that wrote the hypothesis file."""
    b = os.path.basename(meta_hyp)                     # pc-hyp-<run id>.npz or pc-hyp1000-<run id>.npz
    rid = b[len('pc-hyp1000-'):-4] if b.startswith('pc-hyp1000-') else b[len('pc-hyp-'):-4]
    if not os.path.exists(f'{RES}/{rid}.json') and rid.endswith('-ordnfa'):
        rid = rid[:-len('-ordnfa')]                    # the same queries in another order: truth and geometry of the base run
    in_map = None
    if not os.path.exists(f'{RES}/{rid}.json') and rid.endswith('-nim'):
        # a control list without its own run file: the queries (truth) of the in-map run, every hypothesis wrong
        rid, in_map = rid[:-len('-nim')], False
        js = json.load(open(f'{RES}/{rid}.json'))
        rid = None                                     # no geometry file of the control
    else:
        js = json.load(open(f'{RES}/{rid}.json'))
    st = int(js['strip'])
    tag = js['tag']
    qz = np.load(f'{OUT}/pieces_runs/{tag}/s{st}/queries.npz')
    return qz['frame'], qz['R'], qz['t'], rid, bool(js.get('in_map', True)) if in_map is None else in_map


def load(scores_path: str):
    p = scores_path if os.path.isabs(scores_path) else f'{RES}/{scores_path}'
    z = np.load(p)
    meta = json.loads(str(z['meta']))
    d = {k: z[k] for k in z.files if k != 'meta'}
    fr, R, t, pc_rid, in_map = truth_of(meta['hyp'])
    Qn = len(d['frame'])
    assert np.array_equal(fr[:Qn], d['frame'])
    h_true = np.arctan2(R[:Qn, 1, 0], R[:Qn, 0, 0])
    dist = np.hypot(*(d['t'][:, :, :2] - t[:Qn, None, :]).transpose(2, 0, 1))
    ang = ang_diff_deg(d['head'], h_true[:, None])
    valid = d['count'] >= 0
    d.update(dist=dist, ang=ang, valid=valid, is_true=valid & (dist <= FOUND_M) & (ang <= FOUND_DEG),
             is_wrong=valid & (dist > WRONG_M), pc_rid=pc_rid, meta=meta, in_map=in_map)
    if not in_map:                                     # the pieces agent's control: the place is not in the map
        d['is_true'] = np.zeros_like(valid)
        d['is_wrong'] = valid.copy()
    return d


def score_of(d, field: str, stat: str):
    """``field``: one of the stored fields, or ``mean`` (the mean of all stored fields)."""
    a = (d['peak'] if stat == 'peak' else d['z']).astype(np.float64)
    s = a.mean(2) if field == 'mean' else a[:, :, d['meta']['fields'].index(field)]
    return np.where(d['valid'], s, -np.inf)


GAP_M = 10.0          # another place for the gap rule: farther than this from the chosen hypothesis


def choose(score, keep, N: int, gap_t=None):
    """Per query: index of the best score among the first N kept hypotheses (by count order), -1 if none, and the
    value tested against the threshold: the best score, or with ``gap_t`` (positions of the hypotheses, Q x N x 2)
    the best score minus the best score of a hypothesis farther than GAP_M from it (no ground truth)."""
    Qn = score.shape[0]
    out = np.full(Qn, -1)
    sc = np.full(Qn, -np.inf)
    for k in range(Qn):
        idx = np.flatnonzero(keep[k])[:N]
        if len(idx):
            j = idx[int(np.argmax(score[k, idx]))]
            out[k], sc[k] = j, score[k, j]
            if gap_t is not None:
                far = idx[np.hypot(*(gap_t[k, idx] - gap_t[k, j]).T) > GAP_M]
                sc[k] = score[k, j] - (float(score[k, far].max()) if len(far) else 0.0)
    return out, sc


def outcome(d, k, j, accepted, in_map=True):
    if not accepted or j < 0:
        return 'refused'
    if not in_map:
        return 'wrong_place'
    if d['is_true'][k, j]:
        return 'found'
    if d['dist'][k, j] > WRONG_M:
        return 'wrong_place'
    return 'near'


def calibrate(sc, j, d, rows):
    """Largest score of a chosen wrong place (dist > 50 m) on the given rows; -inf if there is none."""
    w = [sc[k] for k in rows if j[k] >= 0 and d['dist'][k, j[k]] > WRONG_M]
    return max(w) if w else -np.inf


def tail_threshold(score, d, rows, N: int, p_query: float, q_u: float = 0.99):
    """Threshold with a stated false-acceptance probability per query: the scores of all wrong places (beyond 50 m)
    among all stored hypotheses of the calibration rows (the score of one wrong hypothesis does not depend on N);
    above their ``q_u`` quantile u an exponential tail P(s > x) = (1 - q_u) exp(-(x - u) / beta) (beta = mean
    excess); a query with N wrong hypotheses then accepts one with probability about N P(s > thr) = ``p_query``."""
    v = []
    for k in rows:
        idx = np.flatnonzero(d['valid'][k])
        idx = idx[d['is_wrong'][k, idx]]
        v.append(score[k, idx])
    v = np.concatenate(v)
    v = v[np.isfinite(v)]
    u = float(np.quantile(v, q_u))
    beta = float((v[v > u] - u).mean())
    return u + beta * math.log(N * (1 - q_u) / p_query), dict(u=u, beta=beta, n=int(len(v)))


def evaluate(d, field, stat, N, thr_ext=None, cal_nim=False, gap=False, p_tail=None):
    """``cal_nim``: the calibration half also includes its not-in-map controls (0 acceptances there too).
    ``gap``: the tested value is the best score minus the best score at another place (``choose``).
    ``p_tail``: threshold from the tail of the wrong scores of the half (``tail_threshold``) instead of their maximum."""
    score = score_of(d, field, stat)
    Qn = score.shape[0]
    keep = d['valid']
    gt = d['t'][:, :, :2] if gap else None
    j, sc = choose(score, keep, N, gt)
    keep_nim = keep & (d['dist'] > WRONG_M)
    jn, scn = choose(score, keep_nim, N, gt)
    even, odd = np.arange(0, Qn, 2), np.arange(1, Qn, 2)
    if thr_ext is None and p_tail is not None:
        assert not gap, 'the tail threshold is for the best score'
        thr = {'even': tail_threshold(score, d, even, N, p_tail)[0], 'odd': tail_threshold(score, d, odd, N, p_tail)[0]}
    elif thr_ext is None:
        thr = {'even': calibrate(sc, j, d, even), 'odd': calibrate(sc, j, d, odd)}
        if cal_nim:
            for h, rows in (('even', even), ('odd', odd)):
                v = scn[rows][jn[rows] >= 0]
                thr[h] = max(thr[h], float(v.max()) if len(v) else -np.inf)
    else:
        thr = dict(thr_ext)
    rows = []
    for k in range(Qn):
        half = 'even' if k % 2 == 0 else 'odd'
        other = 'odd' if half == 'even' else 'even'
        th = thr[other] if thr_ext is None else thr[half]
        first = np.flatnonzero(keep[k])[:N]
        tr = first[d['is_true'][k, first]]
        wr = first[d['is_wrong'][k, first]]
        acc = bool(j[k] >= 0 and sc[k] > th)
        accn = bool(jn[k] >= 0 and scn[k] > th)
        o = outcome(d, k, j[k], acc, d['in_map'])
        rows.append(dict(frame=int(d['frame'][k]), half=half, N=N, thr=th, chosen=int(j[k]), score=sc[k],
                         best_score=float(score[k, j[k]]) if j[k] >= 0 else np.nan,
                         accepted=acc, te=float(d['dist'][k, j[k]]) if j[k] >= 0 else np.nan,
                         re=float(d['ang'][k, j[k]]) if j[k] >= 0 else np.nan,
                         found=o == 'found', near=o == 'near', wrong_place=o == 'wrong_place',
                         chosen_count=int(d['count'][k, j[k]]) if j[k] >= 0 else -1,
                         true_in_N=len(tr) > 0, true_first=bool(len(tr) and tr[0] == first[0]),
                         true_score=float(score[k, tr].max()) if len(tr) else np.nan,
                         wrong_score=float(score[k, wr].max()) if len(wr) else np.nan,
                         nim_chosen=int(jn[k]), nim_score=scn[k], nim_accepted=accn))
    df = pd.DataFrame(rows)
    return df, thr


def separation(df):
    t = df[df.true_in_N]
    return dict(true_in_N=int(len(t)), true_above_wrong=int((t.true_score > t.wrong_score.fillna(-np.inf)).sum()),
                min_true=float(t.true_score.min()) if len(t) else np.nan,
                max_wrong=float(df.wrong_score.max()),
                true_below_max_wrong=int((t.true_score <= df.wrong_score.max()).sum()))


def counts(df):
    out = {}
    for h in ('even', 'odd'):
        x = df[df.half == h]
        out[h] = dict(queries=int(len(x)), found=int(x.found.sum()), near=int(x.near.sum()),
                      wrong_place=int(x.wrong_place.sum()), nim_accepted=int(x.nim_accepted.sum()),
                      thr=float(x.thr.iloc[0]) if len(x) else np.nan)
    out['sum'] = {k: out['even'][k] + out['odd'][k] for k in ('queries', 'found', 'near', 'wrong_place', 'nim_accepted')}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', nargs='+', required=True)
    ap.add_argument('--field', default='goc')
    ap.add_argument('--stat', default='z', choices=['z', 'peak'])
    ap.add_argument('--N', type=int, nargs='+', default=[5, 20, 100])
    ap.add_argument('--thr-from', nargs='*', default=None, help='result json(s) of another run: its thresholds')
    ap.add_argument('--thr-mode', default='half', choices=['half', 'all', 'all100', 'formula'],
                    help="with --thr-from: 'half' = each half keeps its threshold of the other run; 'all' = the "
                         "threshold fitted on all queries of the other run (the frozen rule; needs --tail there); "
                         "'all100' = its threshold for N = 100 at every N; 'formula' = u + beta ln(N 0.01 / p) with "
                         "u, beta, p of its N = 100 fit (the tail formula at this N)")
    ap.add_argument('--suffix', default='')
    ap.add_argument('--cal-nim', action='store_true', help='calibrate on the in-map queries and the not-in-map '
                    'controls of the half (0 accepted wrong places in both)')
    ap.add_argument('--gap', action='store_true', help='test the best score minus the best score at another place '
                    f'(farther than {GAP_M:.0f} m from the chosen hypothesis)')
    ap.add_argument('--tail', type=float, default=None, help='threshold from the exponential tail of the wrong scores '
                    'of the calibration half, for this false-acceptance probability per query (e.g. 1e-3)')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    for sp in a.scores:
        d = load(sp)
        rid = d['meta']['run'] + a.suffix
        name = (f'{rid}-{a.field}_{a.stat}' + ('-gap' if a.gap else '') + ('-cn' if a.cal_nim else '')
                + (f'-tail{a.tail:g}' if a.tail else '') + (f'-thr{a.thr_mode}' if a.thr_from else ''))
        if d['pc_rid'] is not None:
            geo = pd.read_csv(f"{RES}/{d['pc_rid']}.csv")
        else:                                          # a control list without a geometry file: nothing answered
            geo = pd.DataFrame(dict(frame=d['frame'], found=False, near=False, wrong_place=False, true_rank=-1))
        summ = dict(run=name, scores=sp, field=a.field, stat=a.stat, pc_run=d['pc_rid'], cal_nim=a.cal_nim, gap=a.gap,
                    tail=a.tail,
                    geometry=dict(found=int(geo.found.sum()), near=int(geo.near.sum()),
                                  wrong_place=int(geo.wrong_place.sum()), true_first=int((geo.true_rank == 0).sum()),
                                  true_any=int((geo.true_rank >= 0).sum())),
                    ms_hyp_median=float(np.nanmedian(d['ms_hyp'])), ms_query_median_N100=float(np.median(d['ms_query'])),
                    meta=d['meta'], N={})
        thr_src = None
        if a.thr_from:
            thr_src = {}
            for f in a.thr_from:
                js = json.load(open(f if os.path.isabs(f) else f'{RES}/{f}'))
                if js['field'] == a.field and js['stat'] == a.stat:
                    thr_src = js
            assert thr_src, 'no threshold file with this field and statistic'
        for N in a.N:
            ext = None
            if thr_src is not None and a.thr_mode in ('all', 'all100', 'formula'):
                if a.thr_mode == 'all':
                    v = float(thr_src['N'][str(N)]['thr_all'])
                elif a.thr_mode == 'all100':
                    v = float(thr_src['N']['100']['thr_all'])
                else:
                    tf = thr_src['N']['100']['tail_fit_all']
                    v = tf['u'] + tf['beta'] * math.log(N * 0.01 / tf['p_query'])
                ext = {'even': v, 'odd': v}
            elif thr_src is not None:    # thresholds of the other run, applied to the same half as there
                c = thr_src['N'][str(N)]['counts']   # (the even queries keep the threshold calibrated on odd)
                ext = {'even': c['even']['thr'], 'odd': c['odd']['thr']}
            df, thr = evaluate(d, a.field, a.stat, N, ext, a.cal_nim, a.gap, None if ext else a.tail)
            df.insert(0, 'run', f'{name}-n{N}')
            gf = geo.set_index('frame').loc[df.frame]
            df['geo_found'] = gf.found.values
            df['geo_wrong_place'] = gf.wrong_place.values
            df.to_csv(f'{RES}/{name}-n{N}.csv', index=False)
            c = counts(df)
            sep = separation(df)
            both = int((df.found | df.geo_found).sum())
            summ['N'][str(N)] = dict(counts=c, separation=sep, found_or_geometry=both,
                                     thr={'even_cal': thr['even'], 'odd_cal': thr['odd']})
            # tail of the wrong scores of this run (all queries): how it moves with the map size
            sco = score_of(d, a.field, a.stat)
            p_fit = a.tail if a.tail else 1e-3
            ta, fit = tail_threshold(sco, d, np.arange(len(df)), N, p_fit)
            wv = sco[d['is_wrong'] & np.isfinite(sco)]
            summ['N'][str(N)].update(thr_all=ta, tail_fit_all=dict(fit, p_query=p_fit),
                                     wrong_scores=dict(n=int(wv.size), q99=float(np.quantile(wv, 0.99)),
                                                       q999=float(np.quantile(wv, 0.999)), max=float(wv.max())))
            if ext is not None:
                summ['N'][str(N)]['thr_from'] = dict(files=a.thr_from, mode=a.thr_mode, even=ext['even'], odd=ext['odd'])
            if not a.quiet:
                print(f"{name} N={N}: thr even {thr['even']:.3f} odd {thr['odd']:.3f} | found {c['even']['found']}+"
                      f"{c['odd']['found']}={c['sum']['found']} near {c['sum']['near']} wrong {c['sum']['wrong_place']} "
                      f"nim acc {c['sum']['nim_accepted']} | sep: true in N {sep['true_in_N']}, true>wrong "
                      f"{sep['true_above_wrong']}, min true {sep['min_true']:.3f}, max wrong {sep['max_wrong']:.3f}, "
                      f"true<=max wrong {sep['true_below_max_wrong']} | geometry found {summ['geometry']['found']}, "
                      f"union {both}")
        json.dump(summ, open(f'{RES}/{name}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
