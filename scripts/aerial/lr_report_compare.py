"""Learned-retrieval baseline, held-out run: the baseline against our stored held-out decisions (no re-run of ours).

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/lr_report_compare.py

Reads results/lr-report-megaloc_black_r24-lg.csv (frozen rule), results/lr-recall-report.csv and our stored per-query
files of the report part: ni-report-s0-past.csv (causal), ni-report-s0-both.csv (a later view allowed),
the image check ic-h1000-r3-report-B24.8km-P5o200-t12-s0-g512-s0-ordnfa-gpu05-mean_z-thrall100-n300.csv.
Prints the counts per K, the per-query overlap at K = 100 and the found queries per flight block (runs of consecutive
processed frames; position and height above ground of the block from the truth and the rangefinder, evaluation
only). Writes results/lr-report-blocks.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402

IC = 'ic-h1000-r3-report-B24.8km-P5o200-t12-s0-g512-s0-ordnfa-gpu05-mean_z-thrall100-n300.csv'


def main():
    from ellipse_recog.aerial import queries as Q
    from ellipse_recog.aerial.data import Frames
    from sq_motion import blocks_of
    df = pd.read_csv(f'{L.RES}/lr-report-megaloc_black_r24-lg.csv')
    rc = pd.read_csv(f'{L.RES}/lr-recall-report.csv')
    past = pd.read_csv(f'{L.RES}/ni-report-s0-past.csv').set_index('frame')
    both = pd.read_csv(f'{L.RES}/ni-report-s0-both.csv').set_index('frame')
    ic = pd.read_csv(f'{L.RES}/{IC}').set_index('frame')
    n = len(rc)
    print(f'{n} queries; recall@1/5/20/100/300: ' + ' / '.join(str(int(rc[f"r@{k}"].sum())) for k in (1, 5, 20, 100, 300)))
    print(f'ours (stored): causal {int(past.found.sum())}, later view {int(both.found.sum())}, image check '
          f'{int(ic.found.sum())}, true in our best 300 {int(past.true_in_300.sum())}; wrong '
          f'{int(past.wrong_place.sum())} / {int(both.wrong_place.sum())} / {int(ic.wrong_place.sum())}')
    print('\n| K | threshold | true tile in K | true in K (pose) | pose found without the decision | found | near | wrong | '
          'no answer | control answers | matching time per query, median / 90th pct (s, run under load) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for K, x in df.groupby('K'):
        rt = int(((x.first_true_tile >= 0) & (x.first_true_tile < K)).sum())
        print(f'| {K} | {x.thr.iloc[0]:.2f} | {rt} | {int(x.true_in_K.sum())} | {int(x.best_found.sum())} | '
              f'{int(x.found.sum())} | {int(x.near.sum())} | {int(x.wrong_place.sum())} | {int((~x.accepted).sum())} | '
              f'{int(x.ctrl_accepted.sum())} | {x.ms_matching.median() / 1e3:.2f} / {x.ms_matching.quantile(0.9) / 1e3:.2f} |')
    b = df[df.K == 100].set_index('frame').found.astype(bool)
    print('\nper query at K = 100: both / baseline only / ours only / neither; union')
    for name, o in (('causal', past.found), ('later view allowed', both.found), ('image check', ic.found)):
        o = o.reindex(b.index).astype(bool)
        print(f'  {name}: {int((b & o).sum())} / {int((b & ~o).sum())} / {int((~b & o).sum())} / '
              f'{int((~b & ~o).sum())}; union {int((b | o).sum())}')
    F = Frames()
    frames = np.sort(b.index.to_numpy())
    rows = []
    for k, blk in enumerate(blocks_of(frames, Q.cached_frames())):
        e = F.enu[blk, :2]
        rows.append(dict(block=k, frames=len(blk), first=int(blk[0]), last=int(blk[-1]), east=e[:, 0].mean(),
                         north=e[:, 1].mean(), agl=float(np.nanmean(F.agl[blk])),
                         baseline_k100=int(b.reindex(blk).sum()), baseline_k300=int(
                             df[df.K == 300].set_index('frame').found.reindex(blk).sum()),
                         ours_causal=int(past.found.reindex(blk).sum()), ours_later=int(both.found.reindex(blk).sum()),
                         ours_image_check=int(ic.found.reindex(blk).sum()),
                         true_tile_in_100=int(rc.set_index('frame')['r@100'].reindex(blk).sum())))
    bl = pd.DataFrame(rows)
    bl.to_csv(f'{L.RES}/lr-report-blocks.csv', index=False)
    print('\nflight blocks (runs of consecutive processed frames):')
    print(bl.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
