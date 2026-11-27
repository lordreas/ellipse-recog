"""Tables of the agent "speed" (docs/sat_scaling.md section 9; TUNE PART ONLY; CPU).

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    $M scripts/aerial/sp_tables.py ident                           # identity of the after-mode groups and lists
    $M scripts/aerial/sp_tables.py time                            # before / after times per map size
    $M scripts/aerial/sp_tables.py prefix --tag sp_b128_s0 --B 128 --strip 0   # groups = first B of the stored run
    $M scripts/aerial/sp_tables.py decide --tag sp_b128_s0 --B 128 --strip 0   # decision, thresholds A and B
    $M scripts/aerial/sp_tables.py listcmp --tag sp_b512_s3 --B 512 --strip 3  # lists of a 512-bin run = stored
    $M scripts/aerial/sp_tables.py summary                         # the bins table (all runs and the stored 512)

Files (results/): sp-ident-<tag>.csv, <tag>-queries.csv, <tag>-maps.csv, <tag>-stages.csv (tag sp-time, sp-time2),
sp-prefix-<tag>.csv, sp-listcmp-<tag>.csv,
sp-p2-queries.csv (one row per run, threshold kind and query), sp-p2-summary.csv. The truth enters only the labels.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_eval as G  # noqa: E402
from pc_eval import ang_diff, heading  # noqa: E402
from sc_global import nested  # noqa: E402
from sc_run import REF  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

RES = f'{OUT}/results'
RUNS = f'{OUT}/pieces_runs'
SPEED = f'{OUT}/speed'
REF3 = 'tk_h24800_p5o200_s3q8k_t12_kbL_b512'          # stored tune run of the strips of 7
STORED = {0: dict(stats='tk2460-t12-s0-rts', list='pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa',
                  rescored='pc-hyp1000-g2-tk2460-t12-s0-rts', run=REF),
          3: dict(stats='tk2460s-t12-s3-rts', list='pc-hyp1000-pc-tk2460s-t12-g512-s3-ordnfa',
                  rescored='pc-hyp1000-g2-tk2460s-t12-s3-rts', run=REF3)}
GKEYS = ('g_count', 'g_votes', 'g_pairs', 'g_t', 'g_head', 'g_bvotes', 'g_key', 'g_count_geo')
LKEYS = ('count', 'votes', 't', 'head', 'piece', 'score')
SIZES = (1, 25, 100)
RULES = ('past', 'both', 'one')


def eq(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == 'f')


# ---------------------------------------------------------------- identity of the after mode (sp_time.py)
def cmd_ident(a):
    files = sorted(glob.glob(f'{SPEED}/{a.tag}/[0-9][0-9][0-9][0-9].npz'))
    sb = sa = None
    for f in files:
        z = np.load(f)
        sb = z['same_before'].astype(int) if sb is None else sb + z['same_before']
        sa = z['same_after'].astype(int) if sa is None else sa + z['same_after']
    nq = len(sb)
    print(f'{a.tag}: {len(files)} pieces; piece-queries equal to the stored run: before {int(sb.sum())} of '
          f'{len(files) * nq}, after {int(sa.sum())} of {len(files) * nq}')
    rows = dict(q=np.arange(nq), pieces_same_before=sb, pieces_same_after=sa)
    rows.update(list_compare(a.tag, 512, 0))
    pd.DataFrame(rows).to_csv(f'{RES}/sp-ident-{a.tag}.csv', index=False)


def list_compare(tag: str, B: int, strip: int) -> dict:
    """The merged lists of 1,000 (tail order) of a run and of its control against the stored lists, per query."""
    rows = {}
    for c in ('', '-nim'):
        mine = np.load(f'{RES}/pc-hyp1000-{tag}-g{B}-s{strip}{c}-ordnfa.npz')
        st = STORED[strip]['list']
        ref = np.load(f'{RES}/{st.replace("-ordnfa", "")}{c}-ordnfa.npz')
        assert eq(mine['frame'], ref['frame'])
        nq = len(ref['frame'])
        same = np.array([all(eq(mine[k][q], ref[k][q]) for k in LKEYS) for q in range(nq)])
        rows['frame'] = mine['frame']
        rows['list_same' if not c else 'control_list_same'] = same
        print(f'{tag}: merged list of 1,000 (tail order){" control" if c else ""}: {int(same.sum())} of {nq} queries '
              f'equal to {st.replace("-ordnfa", "")}{c}-ordnfa')
    return rows


def cmd_listcmp(a):
    rows = list_compare(a.tag, a.B, a.strip)
    pd.DataFrame(rows).to_csv(f'{RES}/sp-listcmp-{a.tag}.csv', index=False)


# ---------------------------------------------------------------- groups of a run = first B groups of the stored run
def cmd_prefix(a):
    ref = STORED[a.strip]['run']
    files = sorted(glob.glob(f'{RUNS}/{a.tag}/s{a.strip}/[0-9][0-9][0-9][0-9].npz'))
    tot = None
    for f in files:
        p = os.path.basename(f)
        z, r = np.load(f), np.load(f'{RUNS}/{ref}/s{a.strip}/{p}')
        assert eq(z['frame'], r['frame'])
        same = np.array([all(eq(z[k][q, :a.B], r[k][q, :a.B]) for k in GKEYS) for q in range(len(z['frame']))])
        tot = same.astype(int) if tot is None else tot + same
    print(f'{a.tag}: {len(files)} pieces; piece-queries whose {a.B} groups equal the first {a.B} of {ref}: '
          f'{int(tot.sum())} of {len(files) * len(tot)}')
    pd.DataFrame(dict(q=np.arange(len(tot)), pieces_same=tot)).to_csv(f'{RES}/sp-prefix-{a.tag}.csv', index=False)


# ---------------------------------------------------------------- times (sp_time.py)
def load_time(tag: str):
    meta = json.load(open(f'{SPEED}/{tag}/meta.json'))
    P = {}
    for f in sorted(glob.glob(f'{SPEED}/{tag}/[0-9][0-9][0-9][0-9].npz')):
        z = np.load(f)
        P[int(os.path.basename(f)[:4])] = {k: z[k] for k in z.files}
        P[int(os.path.basename(f)[:4])]['L'] = json.loads(str(z['load']))
    qs = np.load(f'{SPEED}/{tag}/query_side_0044.npz')
    return meta, P, qs


def cmd_time(a):
    meta, P, qsz = load_time(a.tag)
    stages = [str(s) for s in meta['stages']]
    sub = np.array(meta['subset'])
    frames = np.array(meta['frames'])
    qs_min, qs_med = np.min(qsz['ms'], 1), np.median(qsz['ms'], 1)
    rows, maps, st_rows = [], [], []
    p0 = next(iter(P.values()))
    modes = [str(m) for m in p0['modes']] if 'modes' in p0 else ['before', 'after']
    for size in SIZES:
        pcs = nested(size) if size < 100 else sorted(P)
        assert all(p in P for p in pcs), f'pieces missing for {size}'
        for mode in modes:
            tmin = sum(np.min(P[p][f'tot_{mode}'][sub], 1) for p in pcs)          # (51,) sum of per-piece minima
            tmed = sum(np.median(P[p][f'tot_{mode}'][sub], 1) for p in pcs)
            smin = sum(np.min(P[p][f'stage_{mode}'][sub], 1) for p in pcs)        # (51, S)
            tA = sum(P[p][f'tot_{mode}'][:, 0] for p in pcs)                        # pass A, one run (NaN: not run)
            if mode != 'before':
                tmin, tmed, tA = tmin + qs_min[sub], tmed + qs_med[sub], tA + qsz['ms'][:, 0]
            for i, q in enumerate(sub):
                r = dict(P=size, area_km2=size * 25 if size < 100 else 2460, mode=mode, q=int(q), frame=int(frames[q]),
                         total_min_ms=tmin[i], total_median_ms=tmed[i],
                         query_once_ms=qs_min[q] if mode != 'before' else 0.0)
                for k, s in enumerate(stages):
                    r[f'stage_{s}_ms'] = smin[i, k]
                rows.append(r)
            work = np.concatenate([P[p][f'work_{mode}'] for p in pcs])
            la = np.array([P[p]['L']['loadavg'][0] for p in pcs])
            load_parts = {k: sum(P[p]['L'][k] for p in pcs) for k in P[pcs[0]]['L'] if k.endswith('_s')
                          and k != 'warmup_s'}
            load_all = sum(load_parts.values())
            maps.append(dict(P=size, area_km2=size * 25 if size < 100 else 2460, mode=mode,
                             total_min_ms=float(np.median(tmin)), total_median_ms=float(np.median(tmed)),
                             passA_one_run_ms=float(np.nanmedian(tA)),
                             stage_sum_min_ms=float(np.median(smin.sum(1) + (qs_min[sub] if mode != 'before' else 0))),
                             query_once_ms=float(np.median(qs_min[sub])) if mode != 'before' else 0.0,
                             load_s=load_all - (load_parts['chance_s'] if mode != 'before' else 0.0),
                             chance_s=load_parts['chance_s'],
                             gpu_map_gb=sum(P[p]['L']['gpu_alloc_bytes'] for p in pcs) / 2 ** 30,
                             gpu_map_piece_mb_max=max(P[p]['L']['gpu_alloc_bytes'] for p in pcs) / 2 ** 20,
                             work_mb_median=float(np.nanmedian(work)), work_mb_max=float(np.nanmax(work)),
                             query_side_mb_all=float(qsz['bytes'].sum() / 2 ** 20),
                             loadavg_min=float(la.min()), loadavg_median=float(np.median(la)), loadavg_max=float(la.max()),
                             same_as_stored=int(sum(P[p][f'same_{mode}'].sum() for p in pcs)),
                             piece_queries=int(sum(np.isfinite(P[p][f'tot_{mode}'][:, 0]).sum() for p in pcs))))
            st = dict(P=size, mode=mode)
            for k, s in enumerate(stages):
                st[s] = float(np.median(smin[:, k]))
            st['query_once'] = float(np.median(qs_min[sub])) if mode != 'before' else 0.0
            st_rows.append(st)
    Q, M, S = pd.DataFrame(rows), pd.DataFrame(maps), pd.DataFrame(st_rows)
    Q.to_csv(f'{RES}/{a.tag}-queries.csv', index=False)
    M.to_csv(f'{RES}/{a.tag}-maps.csv', index=False)
    S.to_csv(f'{RES}/{a.tag}-stages.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(M.round(2).to_string())
        print(S.round(2).to_string())


# ---------------------------------------------------------------- decision without images (thresholds A and B)
def thresholds(stats: str):
    d, c = G.load(stats), G.load(stats.replace('-s0-', '-s0-nim-').replace('-s3-', '-s3-nim-'))
    rows = np.arange(len(d['frame']))
    return (G.tail_threshold(G.score_of(d, 'lsd'), d, rows, 300, 1e-3),
            G.tail_threshold(G.score_of(c, 'lsd'), c, rows, 300, 1e-3))


def run_times(tag: str, strip: int):
    """Time per query of a piece run: the query side once (ms_query) plus the sum over the pieces of run_piece's ms."""
    files = sorted(glob.glob(f'{RUNS}/{tag}/s{strip}/[0-9][0-9][0-9][0-9].npz'))
    ms = sum(np.load(f)['ms'] for f in files)
    qz = np.load(f'{RUNS}/{tag}/s{strip}/queries.npz')
    mq = qz['ms_query'] if 'ms_query' in qz.files else np.zeros(len(ms))
    return ms + mq, mq, len(files)


def decide_one(label: str, B: int, strip: int, stats: str, source: str, rescored: str, times):
    frozen = json.load(open(f'{RES}/ni-thresholds.json'))[STORED[strip]['stats']]['thr']
    t_in, t_c = thresholds(stats)
    qz = np.load(G.TRUTH[strip])                       # truth: labels only
    L = np.load(f'{RES}/{source}.npz')
    assert np.array_equal(L['frame'], qz['frame'])
    first_count = (np.hypot(*(L['t'][:, 0, :2] - qz['t']).T) <= 10.0) & \
        (ang_diff(L['head'][:, 0], np.array([heading(R) for R in qz['R']])) <= 5.0)
    st = np.load(f'{RES}/g2-stats-{stats}.npz')
    rows, summ = [], []
    # A: the value frozen on 2026-11-25 from the 512-bin lists; B: fitted on the control of this variant; F: this
    # variant's own freeze (the rule of ni_decide.py freeze: the larger of the in-map and the control value)
    for kind, thr in (('A', frozen), ('B', t_c), ('F', max(t_in, t_c))):
        tag = f'sp-{label}-{kind}'
        cmd = ['env', '-u', 'PYTHONPATH', 'uv', 'run', 'python', 'scripts/aerial/ni_decide.py', 'decide', '--list',
               f'{rescored}.npz', '--strip', str(strip), '--source', f'{source}.npz', '--thr', repr(float(thr)),
               '--tag', tag]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        D = {r: pd.read_csv(f'{RES}/ni-{tag}-{r}.csv') for r in ('past', 'both')}
        C = {r: pd.read_csv(f'{RES}/ni-{tag}-{r}-nim.csv') for r in ('past', 'both')}
        df = D['past']
        assert np.array_equal(df.frame.to_numpy(), qz['frame'])
        acc = dict(past=D['past'].accepted.to_numpy(bool), both=D['both'].accepted.to_numpy(bool),
                   one=df.one_view.to_numpy(bool))
        cacc = dict(past=C['past'].accepted.to_numpy(bool), both=C['both'].accepted.to_numpy(bool),
                    one=C['past'].one_view.to_numpy(bool))
        tf = df.true_first.to_numpy(bool)
        wrong = (df.te > 50.0).to_numpy()
        n = len(df)
        for q in range(n):
            r = dict(run=label, B=B, strip=strip, thr_kind=kind, thr=float(thr), q=q, frame=int(df.frame[q]),
                     first_after_count=bool(first_count[q]), true_in_300=bool(df.true_in_300[q]),
                     first_after_check=bool(tf[q]), score2=float(df.score2[q]), te=float(df.te[q]),
                     re=float(df.re[q]), partner_past=int(D['past'].partner[q]), partner_both=int(D['both'].partner[q]),
                     ms_query_total=float(times[0][q]) if times is not None else np.nan,
                     ms_query_side=float(times[1][q]) if times is not None else np.nan)
            for rule in RULES:
                x = bool(acc[rule][q])
                r[f'{rule}_answer'] = x
                r[f'{rule}_found'] = x and bool(tf[q])
                r[f'{rule}_wrong'] = x and bool(wrong[q])
                r[f'{rule}_near'] = x and not tf[q] and not wrong[q]
                r[f'{rule}_control_answer'] = bool(cacc[rule][q])
            rows.append(r)
        s = dict(run=label, B=B, strip=strip, thr_kind=kind, thr=float(thr), thr_control=float(t_c),
                 thr_in_map=float(t_in), queries=n, first_after_count=int(first_count.sum()),
                 in300=int(df.true_in_300.sum()), first_after_check=int(tf.sum()),
                 ms_per_query_median=float(np.median(times[0])) if times is not None else np.nan,
                 ms_query_side_median=float(np.median(times[1])) if times is not None else np.nan,
                 pieces=times[2] if times is not None else 0,
                 check2_ms_per_hyp_median=float(np.median(st['ms'])))
        for rule in RULES:
            x = acc[rule]
            f, w = int((x & tf).sum()), int((x & wrong).sum())
            s[f'{rule}_found'], s[f'{rule}_wrong'], s[f'{rule}_near'] = f, w, int(x.sum()) - f - w
            s[f'{rule}_no_answer'] = int(n - x.sum())
            s[f'{rule}_control'] = int(cacc[rule].sum())
        summ.append(s)
        print(f"{label} {kind} thr {thr:.3f}: first after count {s['first_after_count']}, in 300 {s['in300']}, first "
              f"after check {s['first_after_check']} | causal {s['past_found']}/{s['past_near']}/{s['past_wrong']}/"
              f"{s['past_no_answer']} ctrl {s['past_control']} | later {s['both_found']}/{s['both_near']}/"
              f"{s['both_wrong']}/{s['both_no_answer']} ctrl {s['both_control']} | one {s['one_found']}/"
              f"{s['one_near']}/{s['one_wrong']}/{s['one_no_answer']} ctrl {s['one_control']} | ms/query "
              f"{s['ms_per_query_median']:.0f}", flush=True)
    path = f'{RES}/sp-p2-{label}.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame(summ).to_csv(path.replace('.csv', '-summary.csv'), index=False)


def cmd_decide(a):
    if a.tag == 'stored':                              # the stored 512-bin lists (same code, for the comparison)
        s = STORED[a.strip]
        times = None                                   # the time of the full 512-bin run with the speed options
        if len(glob.glob(f'{RUNS}/sp_b512_s{a.strip}/s{a.strip}/[0-9]*.npz')) == 100:
            times = run_times(f'sp_b512_s{a.strip}', a.strip)
        decide_one(f'stored512-s{a.strip}', 512, a.strip, s['stats'], s['list'], s['rescored'], times)
        return
    S = f's{a.strip}'
    decide_one(a.tag, a.B, a.strip, f'{a.tag}-{S}-rts', f'pc-hyp1000-{a.tag}-g{a.B}-s{a.strip}-ordnfa',
               f'pc-hyp1000-g2-{a.tag}-{S}-rts', run_times(a.tag, a.strip))


def cmd_summary(a):
    parts = sorted(glob.glob(f'{RES}/sp-p2-*-summary.csv'))
    S = pd.concat([pd.read_csv(p) for p in parts]).sort_values(['strip', 'B', 'thr_kind'], ascending=[True, False, True])
    S.to_csv(f'{RES}/sp-p2-summary.csv', index=False)
    Q = pd.concat([pd.read_csv(p.replace('-summary', '')) for p in parts])
    Q.to_csv(f'{RES}/sp-p2-queries.csv', index=False)
    cols = ['run', 'B', 'strip', 'thr_kind', 'thr', 'first_after_count', 'in300', 'first_after_check']
    for r in RULES:
        cols += [f'{r}_found', f'{r}_near', f'{r}_wrong', f'{r}_no_answer', f'{r}_control']
    cols += ['ms_per_query_median', 'ms_query_side_median', 'check2_ms_per_hyp_median']
    with pd.option_context('display.width', 300, 'display.max_columns', 40):
        print(S[cols].round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('ident')
    i.add_argument('--tag', default='sp-time')
    t = sub.add_parser('time')
    t.add_argument('--tag', default='sp-time')
    for name in ('prefix', 'decide', 'listcmp'):
        p = sub.add_parser(name)
        p.add_argument('--tag', required=True)
        p.add_argument('--B', type=int, default=512)
        p.add_argument('--strip', type=int, default=0)
    sub.add_parser('summary')
    a = ap.parse_args()
    dict(ident=cmd_ident, time=cmd_time, prefix=cmd_prefix, decide=cmd_decide, summary=cmd_summary,
         listcmp=cmd_listcmp)[a.cmd](a)


if __name__ == '__main__':
    main()
