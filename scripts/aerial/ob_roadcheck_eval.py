"""Night 2026-11-24 (agent "objects"): does the road-mask score (ob_roadcheck.py) separate the true hypothesis from
the wrong ones, and where the gradient score (docs/sat_imgcheck.md, frozen ``mean_z``) does not? Tune lists only.

Labels (evaluation only, as ic_eval.py): true = within 10 m and 5 deg of the truth, wrong = beyond 50 m. Per query
with a true hypothesis among the first N: the best score of a true hypothesis against the best score of a wrong one.
Groups: images with at most --few buildings (Microsoft footprints, buildings_per_frame.csv) and the others; drone
images with a road share below --road-min (the network sees almost no road) and the others.

Decision (look only, tune): the rule of the frozen image check with the road score: among the first N, the best
score; accepted if above the tail threshold of the wrong scores (p = 1e-3 per query; ic_eval.tail_threshold) fitted
on the other half of the queries (even / odd index). Also the two scores together: the hypothesis with the best
gradient score is accepted if it passes the gradient threshold, or (``or`` rule) if the best road hypothesis passes
the road threshold.

    env -u PYTHONPATH uv run python scripts/aerial/ob_roadcheck_eval.py \
        --road ob-roadcheck-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa-n100.npz \
        --grad ic-scores-h1000-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa-gpu05.npz
Output: data/work/demos/aerial/results/ob-roadcheck-<run>-eval.csv (one row per query) and a table on stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ic_eval import FOUND_DEG, FOUND_M, RES, WRONG_M, ang_diff_deg, tail_threshold, truth_of  # noqa: E402

OUT = os.path.dirname(RES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--road', required=True)
    ap.add_argument('--grad', required=True)
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--few', type=int, default=6)
    ap.add_argument('--road-min', type=float, default=0.02)
    ap.add_argument('--p', type=float, default=1e-3)
    ap.add_argument('--grad-frozen', type=float, default=5.057)
    ap.add_argument('--or-field', default='road_iou_z')
    ap.add_argument('--thr-from', default='', help='use the thresholds of this in-map evaluation (control lists)')
    a = ap.parse_args()
    rz = np.load(f'{RES}/{a.road}')
    meta = json.loads(str(rz['meta']))
    hz = np.load(meta['hyp'])
    gz = np.load(f'{RES}/{a.grad}')
    N = min(a.N, rz['z'].shape[1])
    fr, R, t, _, in_map = truth_of(meta['hyp'])
    Qn = len(rz['frame'])
    assert np.array_equal(fr[:Qn], rz['frame']) and np.array_equal(gz['frame'][:Qn], rz['frame'])
    h_true = np.arctan2(R[:Qn, 1, 0], R[:Qn, 0, 0])
    T = hz['t'][:Qn, :N, :2]
    dist = np.hypot(*(T - t[:Qn, None, :2]).transpose(2, 0, 1))
    ang = ang_diff_deg(hz['head'][:Qn, :N], h_true[:, None])
    valid = hz['count'][:Qn, :N] >= 0
    is_true = valid & (dist <= FOUND_M) & (ang <= FOUND_DEG)
    is_wrong = valid & (dist > WRONG_M)
    if not in_map:                                    # control list: the place is not in the map, every one is wrong
        is_true, is_wrong = np.zeros_like(valid), valid.copy()
    fields = meta.get('fields', ['zncc', 'iou'])
    scores = {}
    for i_, f in enumerate(fields):
        for st in ('peak', 'z'):
            v = rz[st][:, :N, i_]
            scores[f'road_{f}_{st}'] = np.where(np.isfinite(v), v, -np.inf)
    scores['grad'] = np.where(valid, gz['z'][:Qn, :N].astype(float).mean(2), -np.inf)
    bpf = pd.read_csv(f'{OUT}/buildings_per_frame.csv', index_col=0)['buildings']
    rows = []
    for k in range(Qn):
        r = dict(frame=int(rz['frame'][k]), buildings=int(bpf.get(int(rz['frame'][k]), 0)),
                 road_share=float(rz['road_share'][k]), has_true=bool(is_true[k].any()))
        for s, v in scores.items():
            r[f'{s}_true'] = float(v[k][is_true[k]].max()) if is_true[k].any() else np.nan
            r[f'{s}_wrong'] = float(v[k][is_wrong[k]].max()) if is_wrong[k].any() else np.nan
            r[f'{s}_sep'] = bool(r['has_true'] and r[f'{s}_true'] > r[f'{s}_wrong'])
        rows.append(r)
    df = pd.DataFrame(rows)
    df['few'] = df.buildings <= a.few
    df['roadless'] = df.road_share < a.road_min
    # decisions with a tail threshold from the other half (even / odd query index)
    idx = np.arange(Qn)
    halves = [idx[idx % 2 == 0], idx[idx % 2 == 1]]
    dd = {'valid': valid, 'is_wrong': is_wrong}
    thr = {}
    rid = a.road[:-4]
    if a.thr_from:                                    # thresholds of the in-map list (control lists)
        tj = json.load(open(f'{RES}/{a.thr_from}-thr.json'))
        for s in scores:
            thr[s] = np.where(idx % 2 == 0, tj[s][0], tj[s][1])
    else:
        for s, v in scores.items():
            thr[s] = np.zeros(Qn)
            for h in (0, 1):
                th, _ = tail_threshold(v, dd, halves[h], N, a.p)
                thr[s][halves[1 - h]] = th
        json.dump({s: [float(thr[s][0]), float(thr[s][1])] for s in scores}, open(f'{RES}/{rid}-thr.json', 'w'),
                  indent=1)
    for s, v in scores.items():
        j = np.argmax(v, 1)
        acc = v[idx, j] > thr[s]
        df[f'{s}_dec'] = np.where(~acc, 'refused', np.where(is_true[idx, j], 'found',
                                                            np.where(dist[idx, j] > WRONG_M, 'wrong_place', 'near')))
    jg, jr = np.argmax(scores['grad'], 1), np.argmax(scores[a.or_field], 1)
    af = scores['grad'][idx, jg] > a.grad_frozen          # the frozen single-image threshold of docs/sat_imgcheck.md
    df['grad_frozen_dec'] = np.where(~af, 'refused', np.where(is_true[idx, jg], 'found',
                                                              np.where(dist[idx, jg] > WRONG_M, 'wrong_place', 'near')))
    ag = scores['grad'][idx, jg] > thr['grad']
    ar = scores[a.or_field][idx, jr] > thr[a.or_field]
    jo = np.where(ag, jg, jr)
    ao = ag | ar
    df['or_dec'] = np.where(~ao, 'refused', np.where(is_true[idx, jo], 'found',
                                                     np.where(dist[idx, jo] > WRONG_M, 'wrong_place', 'near')))
    df.to_csv(f'{RES}/{rid}-eval.csv', index=False)
    print(f'{rid}: {Qn} queries, true hypothesis among the first {N}: {int(df.has_true.sum())}')
    for name, sel in (('all', np.ones(Qn, bool)), (f'buildings <= {a.few}', df.few.values),
                      (f'buildings > {a.few}', ~df.few.values), (f'road share < {a.road_min}', df.roadless.values),
                      (f'road share >= {a.road_min}', ~df.roadless.values)):
        s = df[sel]
        ht = s.has_true
        line = f'  {name}: {len(s)} queries, {int(ht.sum())} with a true hypothesis; true > best wrong: ' + ', '.join(
            f'{k} {int(s[f"{k}_sep"].sum())}' for k in scores)
        both = s[ht]
        rs = both[f'{a.or_field}_sep']
        line += (f'; {a.or_field} separates where the gradient does not: {int((rs & ~both.grad_sep).sum())}, '
                 f'gradient where it does not: {int((both.grad_sep & ~rs).sum())}')
        print(line)
    for s in list(scores) + ['grad_frozen', 'or']:
        c = df[f'{s}_dec'].value_counts()
        print(f'  decision {s}: found {int(c.get("found", 0))}, near {int(c.get("near", 0))}, wrong place '
              f'{int(c.get("wrong_place", 0))}, refused {int(c.get("refused", 0))}' +
              (f' (thresholds {thr[s][0]:.3f} / {thr[s][1]:.3f})' if s in thr else ''))
    print('  medians over queries with a true hypothesis (true / best wrong): ' + ', '.join(
        f'{k} {df.loc[df.has_true, k + "_true"].median():.2f} / {df.loc[df.has_true, k + "_wrong"].median():.2f}'
        for k in scores))


if __name__ == '__main__':
    main()
