"""Decision without images on a list ordered by the descriptor count (agent "desc", docs/sat_desc.md).

Input: a list of 1,000 hypotheses (``pc_order --write`` format) and its not-in-map control (``-nim``), both re-scored
by ``ds_rescore.py``. The list is re-ordered by ``tail_desc`` (the binomial tail of the descriptor count) and
written in the format of ``sq_eval.load_list`` (field ``score2`` = tail_desc), so that ``ni_decide.py decide`` runs
unchanged on it: one view (the first hypothesis, accepted above the threshold), two views (the partner's first
hypothesis agrees; earlier views only = causal, or also later ones), union.

Threshold: the tail rule 1e-3 of ``g2_eval.tail_threshold`` (exponential tail above the 99th percentile of the scores of
the false hypotheses, N per query) on (a) the control lists and (b) the in-map hypotheses more than 50 m from the truth,
the larger value; ``--halves``: per query from the other half of the queries (as the tune validation of
``g2_eval.evaluate``), else from all tune queries (in-sample, as the frozen threshold of docs/sat_scaling.md).
The truth enters only this calibration and the labels.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_decide.py --list pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa \
        --keep 16 --tag ds-desc2460
Output: results/ds-hyp1000-<tag>[-nim]-rts.npz (the re-ordered lists), then ni_decide.py's files ni-<tag>-*.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402
import g2_eval as G  # noqa: E402


def reorder(lst, rs, N):
    L = np.load(f'{D.RES}/{lst}.npz')
    S = np.load(f'{D.RES}/{rs}.npz')
    sc = np.where(np.isfinite(S['tail_desc']), S['tail_desc'], -np.inf)
    n = sc.shape[1]
    o = np.argsort(-sc, axis=1, kind='stable')[:, :N]
    out = dict(frame=L['frame'])
    for k in ('count', 'votes', 'head', 'piece'):
        out[k] = np.take_along_axis(L[k][:, :n], o, 1)
    out['t'] = np.take_along_axis(L['t'][:, :n], o[..., None], 1)
    out['score'] = np.take_along_axis(sc, o, 1)
    out['score2'] = out['score']
    out['c_desc'] = np.take_along_axis(S['c_desc'], o, 1)
    out['c_geo'] = np.take_along_axis(S['c_geo'], o, 1)
    return out


def tail_thr(score, false_mask, rows, N, p_query=1e-3, q_u=0.99):
    v = np.concatenate([score[q, :N][np.isfinite(score[q, :N]) & false_mask[q, :N]] for q in rows])
    u = float(np.quantile(v, q_u))
    beta = float((v[v > u] - u).mean())
    return u + beta * math.log(N * (1 - q_u) / p_query)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--keep', type=int, default=16)
    ap.add_argument('--N', type=int, default=300, help='hypotheses kept and tested per query')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--halves', action='store_true')
    a = ap.parse_args()
    nim = a.list.replace('-ordnfa', '-nim-ordnfa') if a.list.endswith('-ordnfa') else a.list + '-nim'
    Ld = reorder(a.list, f'ds-rs-{a.list}-k{a.keep}', a.N)
    Lc = reorder(nim, f'ds-rs-{nim}-k{a.keep}', a.N)
    # calibration (truth: the in-map false hypotheses)
    _, tt, _ = D.truth(Ld['frame'])
    rdist = np.hypot(*(Ld['t'][..., :2] - tt[:, None]).transpose(2, 0, 1))
    rows = np.arange(len(Ld['frame']))
    t_in = tail_thr(Ld['score'], rdist > 50.0, rows, a.N)
    t_c = tail_thr(Lc['score'], np.ones_like(Lc['score'], bool), rows, a.N)
    thr = max(t_in, t_c)
    info = dict(list=a.list, keep=a.keep, N=a.N, thr_in_map=t_in, thr_control=t_c, thr=thr)
    if a.halves:
        h = {}
        for name, rr in (('even', rows[0::2]), ('odd', rows[1::2])):
            h[name] = max(tail_thr(Ld['score'], rdist > 50.0, rr, a.N), tail_thr(Lc['score'], np.ones_like(
                Lc['score'], bool), rr, a.N))
        info['halves'] = h
    out_d = f'{D.RES}/ds-hyp1000-{a.tag}-rts.npz'
    out_c = f'{D.RES}/ds-hyp1000-{a.tag}-nim-rts.npz'
    np.savez(out_d, **Ld)
    np.savez(out_c, **Lc)
    src_d = f'{D.RES}/ds-src-{a.tag}.npz'
    src_c = f'{D.RES}/ds-src-{a.tag}-nim.npz'
    np.savez(src_d, **Ld)
    np.savez(src_c, **Lc)
    json.dump(info, open(f'{D.RES}/ds-decide-{a.tag}.json', 'w'), indent=1)
    print(json.dumps(info), flush=True)
    py = sys.executable
    for kind, th in (('all', thr),) + ((('even-thr', info['halves']['odd']), ('odd-thr', info['halves']['even']))
                                       if a.halves else ()):
        subprocess.run([py, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ni_decide.py'), 'decide',
                        '--list', out_d, '--nim', out_c, '--source', src_d, '--thr', str(th),
                        '--tag', f'{a.tag}-{kind}'], check=True)
    if a.halves:                                       # each query with the threshold of the other half
        import pandas as pd
        res = {}
        for direction in ('past', 'both'):
            parts = {}
            for ctl in ('', '-nim'):
                e = pd.read_csv(f'{D.RES}/ni-{a.tag}-even-thr-{direction}{ctl}.csv')
                o = pd.read_csv(f'{D.RES}/ni-{a.tag}-odd-thr-{direction}{ctl}.csv')
                x = e.where(e.half == 'even', o)
                x.to_csv(f'{D.RES}/ni-{a.tag}-halves-{direction}{ctl}.csv', index=False)
                parts[ctl] = x
            df, cf = parts[''], parts['-nim']
            for rule in ('one_view', 'two_views', 'accepted'):
                acc = df[rule].astype(bool)
                tf = df.true_first.astype(bool)
                res[f'{direction}/{rule}'] = dict(found=int((acc & tf).sum()),
                                                  near=int((acc & ~tf & (df.te <= 50.0)).sum()),
                                                  wrong=int((acc & (df.te > 50.0)).sum()),
                                                  control=int(cf[rule].astype(bool).sum()))
        info['halves_counts'] = res
        json.dump(info, open(f'{D.RES}/ds-decide-{a.tag}.json', 'w'), indent=1)
        print('halves (found / near / wrong / control):', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
