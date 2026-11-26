"""Learned-retrieval baseline, B6: the summary tables of docs/sat_baseline_lr.md from the per-query files (recount).

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/lr_table.py --tag full

Reads results/lr-recall-<tag>.csv, results/lr-<tag>-<var>-{out,lg}.csv, results/lr-timing-*.json and the build
records db/<p>.npz; writes results/lr-summary-<tag>.csv and prints Markdown tables.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402

KS = (1, 5, 20, 100, 300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='full')
    ap.add_argument('--var', default='megaloc_black_r24')
    ap.add_argument('--rule', default='tail')
    a = ap.parse_args()
    rc = pd.read_csv(f'{L.RES}/lr-recall-{a.tag}.csv')
    print('## Recall@K (tile centre within 50 m of the true nadir point; ORACLE)\n')
    print('| Descriptor | km2 | ' + ' | '.join(f'R@{k}' for k in KS) + ' |')
    print('|---|---|' + '---|' * len(KS))
    for (v, km2), x in rc.groupby(['variant', 'km2']):
        print(f'| {v} | {km2:,} | ' + ' | '.join(str(int(x[f"r@{k}"].sum())) for k in KS) + ' |')
    ours = pd.read_csv(f'{L.RES}/sc-s3-lists.csv')                  # our method, agent "scaling" (ORACLE ranks)
    print('\n## Our method: true hypothesis (10 m, 5 deg) in the best K of the merged list (sc-s3-lists.csv)\n')
    print('| km2 | ' + ' | '.join(f'in best {k}' for k in KS) + ' |')
    print('|---|' + '---|' * len(KS))
    for P, x in ours.groupby('P'):
        r = x.rank_ref
        print(f'| {L.KM2[int(P)]:,} | ' + ' | '.join(str(int(((r >= 0) & (r < k)).sum())) for k in KS) + ' |')
    summ = []
    for matcher in ('out', 'lg'):
        f = f'{L.RES}/lr-{a.tag}-{a.var}-{matcher}.csv'
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        name = 'RoMa v2' if matcher == 'out' else 'SuperPoint+LightGlue'
        print(f'\n## {name}: answer = the tile with the most inliers among the best K; decision rule {a.rule}\n')
        print('| km2 | K | True in K (pose) | Best of K found | Found | Near | Wrong place | No answer | '
              'Control answers | Threshold (even / odd half) |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for (km2, K), x in df[(df.rule == a.rule) & (df.score == 'inl')].groupby(['km2', 'K']):
            thr = f"{x[x.half == 'odd'].thr.iloc[0]:.0f} / {x[x.half == 'even'].thr.iloc[0]:.0f}"
            row = dict(matcher=name, km2=km2, K=K, true_in_K=int(x.true_in_K.sum()), best_found=int(x.best_found.sum()),
                       found=int(x.found.sum()), near=int(x.near.sum()), wrong=int(x.wrong_place.sum()),
                       no_answer=int((~x.accepted).sum()), control=int(x.ctrl_accepted.sum()), thr=thr)
            summ.append(row)
            print(f"| {km2:,} | {K} | {row['true_in_K']} | {row['best_found']} | {row['found']} | {row['near']} | "
                  f"{row['wrong']} | {row['no_answer']} | {row['control']} | {thr} |")
    pd.DataFrame(summ).to_csv(f'{L.RES}/lr-summary-{a.tag}.csv', index=False)
    # per query at 2,460 km2: the baseline against our decisions (tune, half-split thresholds)
    ni = pd.read_csv(f'{L.RES}/ni-tune-s0-past.csv').set_index('frame')
    nb = pd.read_csv(f'{L.RES}/ni-tune-s0-both.csv').set_index('frame')
    ic = pd.read_csv(f'{L.RES}/ic-h1000-tk2460-t12-g512-s0-ordnfa-gpu05-mean_z-thrall100-n300.csv').set_index('frame')
    ours = {'ours one view': ni.one_view & ni.found, 'ours causal (union, earlier views)': ni.found,
            'ours union, later view allowed': nb.found, 'ours image check': ic.found}
    print('\n## Per query at 2,460 km2: found by both / baseline only / ours only / neither\n')
    for matcher in ('out', 'lg'):
        f = f'{L.RES}/lr-{a.tag}-{a.var}-{matcher}.csv'
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        for K in sorted(df.K.unique()):
            x = df[(df.km2 == 2460) & (df.K == K) & (df.rule == a.rule) & (df.score == 'inl')].set_index('frame')
            if K < 20 or not len(x):
                continue
            for name, o in ours.items():
                o = o.reindex(x.index).fillna(False).astype(bool)
                b = x.found.astype(bool)
                print(f'{matcher} K {K} vs {name}: {int((b & o).sum())} / {int((b & ~o).sum())} / '
                      f'{int((~b & o).sum())} / {int((~b & ~o).sum())}; union {int((b | o).sum())}')
    for f in sorted(glob.glob(f'{L.RES}/lr-timing-*.json')):
        t = json.load(open(f))
        print(f"\ntiming {t['model']}: {json.dumps(t['ms_median'])}; DB on GPU {t['db_gpu_mb']:.0f} MB, model "
              f"{t['model_gpu_mb']:.0f} MB, peak {t['peak_gpu_mb']:.0f} MB, load {t['load_s']:.0f} s")
    rec = [np.load(f) for f in sorted(glob.glob(f'{L.LR}/db/[0-9][0-9][0-9].npz'))]
    if rec:
        n = sum(len(r['centres']) for r in rec)
        wall = sum(float(r['t_wall']) for r in rec)
        gpu = sum(float(r['t_gpu']) for r in rec)
        ras = sum(float(r['t_raster_cpu']) for r in rec)
        print(f'\nbuild: {len(rec)} pieces, {n:,} tiles, wall {wall / 3600:.2f} h, GPU {gpu / 3600:.2f} h, raster CPU '
              f'{ras / 3600:.2f} h (sum over workers); valid share < 0.99 in '
              f'{sum(int((r["valid"] < 0.99).sum()) for r in rec)} tiles')
        sz = {m: sum(os.path.getsize(f) for f in glob.glob(f'{L.LR}/db/{m}/*.npy')) for m in
              ('megaloc', 'dino_gem', 'dino_mean')}
        print('storage: ' + ', '.join(f'{m} {v / 1e9:.2f} GB ({v / 1e6 / 2460:.2f} MB per km2)' for m, v in sz.items()))


if __name__ == '__main__':
    main()
