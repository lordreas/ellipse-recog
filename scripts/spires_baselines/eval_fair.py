"""Round 3 tables (docs/spires_baselines.md section 3.9): the spread of the frozen KISS-Matcher C++ row and the fair
test on Bodleian Library 02, with the thresholds frozen in round 1 / 2 (runs/thresholds.json)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common as C
import evaluate as E

ROWS = ('sc', 'bevplace', 'bevplace_ft', 'egonn', 'egonn_ft', 'std@s3', 'btc@g03', 'kiss_cpp')
DEV = ('christ-church', 'keble-college', 'observatory-quarter')


def rows(path):
    return pd.DataFrame([json.loads(x) for x in path.read_text().splitlines() if x.strip()])


def main():
    thr = json.loads(E.THR.read_text())
    out = ['## KISS-Matcher C++, validation, 1 s submaps, threshold 43 (found / near / wrong; control answers)', '',
           '| run | own (928) | control (928) |', '|---|---|---|']
    t = thr['kiss_cpp_sub']['threshold']
    for r in ('', '_r1', '_r2', '_r3'):
        own = E.score_rows(rows(C.RUNS / 'val' / f'kiss_cpp_sub_own{r}.jsonl'))
        ctl = E.score_rows(rows(C.RUNS / 'val' / f'kiss_cpp_sub_control{r}.jsonl'))
        out.append(f"| {'round 2' if not r else r[1:]} | {E.fnw(E.classes(own, t))} | "
                   f"{int((E.classes(ctl, t) == 'wrong').sum())} |")
    out += ['', '## Fair test, Bodleian Library 02 (333 queries; frozen thresholds)', '',
            '| row | cloud | found / near / wrong | indoor / outdoor found | control: Bodleian queries on the 3 '
            'development maps (999) | control: tuning queries on the Bodleian map (1,294) | maximum F1 | recall at 100% '
            'precision | found: median error (m, deg) | ms per query |', '|---|---|---|---|---|---|---|---|---|---|']
    for m in ROWS:
        for c in ('sub', 'scan'):
            key = f'{m}_{c}'
            if key not in thr:
                continue
            t = thr[key]['threshold']
            own = E.score_rows(rows(C.RUNS / 'fair' / f'{m}_{c}_own_vs_{C.FAIR_SITE}.jsonl'))
            cl = E.classes(own, t)
            ctl = [E.score_rows(rows(C.RUNS / 'fair' / f'{m}_{c}_own_vs_{s}.jsonl')) for s in DEV]
            n_ctl = sum(int((E.classes(d, t) == 'wrong').sum()) for d in ctl)
            rev = E.score_rows(rows(C.RUNS / 'tune' / f'{m}_{c}_own_vs_{C.FAIR_SITE}.jsonl'))
            n_rev = int((E.classes(rev, t) == 'wrong').sum())
            s = np.r_[np.where(own['has'], own['score'], np.nan),
                      *[np.where(d['has'], d['score'], np.nan) for d in ctl]].astype(float)
            ok = np.r_[(own['te'] <= E.PLACE_M).to_numpy(), np.zeros(sum(len(d) for d in ctl), bool)]
            k = E.pr_metrics(*E.pr_curve(s, ok, len(own))[1:])
            f = own[cl == 'found']
            err = f"{f['te'].median():.2f}, {f['re'].median():.2f}" if len(f) else '-'
            ind = own['env'] == 'indoor'
            out.append(f"| {E.name(m)} | {c} | {E.fnw(cl)} | {(cl[ind] == 'found').sum()} / {(cl[~ind] == 'found').sum()} "
                       f"| {n_ctl} | {n_rev} | {k['f1']:.3f} | {100 * k['r100']:.1f}% | {err} | "
                       f"{1e3 * own['wall_s'].median():.1f} |")
    txt = '\n'.join(out) + '\n'
    (C.RUNS / 'round3.md').write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
