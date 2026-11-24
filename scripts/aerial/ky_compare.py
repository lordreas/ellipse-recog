"""Sameness of two piece runs (agent "key"): every per-query array of every piece and strip mode, except the timing and
the number of enumerated candidates; and the cost numbers side by side.

    env -u PYTHONPATH uv run python scripts/aerial/ky_compare.py --ref h5000_single_dircd12k_h25_b512 \
        --tag ky_h5000_single_dircd12k_h25_kb_b512 [--json out.json]

Per array: the number of queries (of all pieces) whose values differ. "Voting candidates" = candidates_dir (the
candidates after the direction test, which are fitted and vote); "enumerated" = candidates (the pairs the lookup
returns: all pairs within the radius without the key, the pairs that also pass the key with it).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

OUT = os.path.join(os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work'), 'demos/aerial/pieces_runs')
SKIP = {'ms', 'ms_vote', 'ms_choose', 'ms_verify', 'gpu_peak', 'candidates', 'info'}


def load(tag, st):
    fs = sorted(glob.glob(f'{OUT}/{tag}/s{st}/[0-9][0-9][0-9][0-9].npz'))
    return {os.path.basename(f): dict(np.load(f)) for f in fs}


def same(a, b):
    if a.shape != b.shape:
        return np.zeros(len(a), bool)
    if a.dtype.kind == 'f':
        eq = (a == b) | (np.isnan(a) & np.isnan(b))
    else:
        eq = a == b
    return eq.reshape(len(a), -1).all(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default=None, help='reference tag (none: the costs of --tag only)')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--strips', type=int, nargs='+', default=None)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    strips = a.strips or sorted(int(d[1:]) for d in os.listdir(f'{OUT}/{a.tag}') if d.startswith('s'))
    res = {}
    for st in strips:
        T = load(a.tag, st)
        R = load(a.ref, st) if a.ref else T
        common = sorted(set(R) & set(T))
        diff, nq = {}, 0
        cost = {k: [[], []] for k in ('candidates', 'candidates_dir', 'fits', 'ms', 'ms_vote', 'ms_choose', 'ms_verify', 'gpu_peak')}
        loads = [[], []]
        anyd = None
        for f in common:
            r, t = R[f], T[f]
            assert np.array_equal(r['frame'], t['frame'])
            nq = len(r['frame'])
            d_any = np.zeros(nq, bool)
            for k in r:
                if k in SKIP or k not in t:
                    continue
                d = ~same(np.asarray(r[k]), np.asarray(t[k]))
                if d.any():
                    diff[k] = diff.get(k, 0) + int(d.sum())
                d_any |= d
            anyd = d_any if anyd is None else anyd | d_any
            for k in cost:
                cost[k][0].append(np.asarray(r[k], np.float64))
                cost[k][1].append(np.asarray(t[k], np.float64))
            for j, z in enumerate((r, t)):
                info = json.loads(str(z['info'])) if 'info' in z else {}
                loads[j].append(float(info.get('load_s', np.nan)))
        # per query: sum over pieces (candidates, ms), max (gpu peak)
        c = {}
        for k, (x, y) in cost.items():
            x, y = np.stack(x), np.stack(y)
            agg = (lambda z: z.max(0)) if k == 'gpu_peak' else (lambda z: z.sum(0))
            c[k] = dict(ref=float(np.median(agg(x))), tag=float(np.median(agg(y))))
        c['piece_load_s_sum'] = dict(ref=float(np.nansum(loads[0])), tag=float(np.nansum(loads[1])))
        res[st] = dict(pieces=len(common), queries=nq, differ=diff, queries_any=int(anyd.sum()) if anyd is not None else 0,
                       cost_median=c)
        print(f'strip {st}: {len(common)} pieces, {nq} queries; queries with any difference {res[st]["queries_any"]}; '
              f'per array {diff if diff else "none"}')
        for k, v in c.items():
            print(f'   {k:16s} median per query (loads: sum over pieces): ref {v["ref"]:.4g}  tag {v["tag"]:.4g}')
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
