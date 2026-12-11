"""Tables and precision-recall figures of the LaMAria loop-closure study (from the per-query files only).

  report.py tables --ours ours_<variant> [--split dev|report]      markdown tables to stdout and eval/tables_<split>.json
  report.py figures --ours ours_<variant> [--split dev|report]     figures under data/work/demos/lamaria/figs/

Rows: every unit (within, across, control), then pooled rows: all within units (the headline: false answers over all
queries of all runs), the within units with positives, the across units (curves and analysis), the controls.
Columns as evaluate.summary (strict false = near + wrong; wrong = at a wrong place).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402

METHODS = {'okvis': 'OKVIS2-X loop closure (native gates and drift budget)', 'okvis_native': 'OKVIS2-X, native gates only'}


def frames(method: str, split: str) -> dict[str, pd.DataFrame]:
    out = {}
    for p in sorted(C.UNITS.glob('*.json')):
        info = json.loads(p.read_text())
        f = E.EVAL / method / f'{p.stem}.jsonl'
        if info['split'] != split or not f.exists():
            continue
        out[p.stem] = E.load(method, p.stem).assign(unit=p.stem, kind=info['kind'])
    return out


def pooled(fr: dict[str, pd.DataFrame], kind: str, only_pos: bool = False) -> pd.DataFrame | None:
    ds = [d for d in fr.values() if d['kind'].iloc[0] == kind and (not only_pos or d['positive'].any())]
    return pd.concat(ds, ignore_index=True) if ds else None


COLS = ('queries', 'positives', 'answers_fixed', 'found', 'near', 'wrong', 'wrong_place_err_over_2m',
        'found_outside_positive_radius', 'recall_fixed', 'precision_fixed_strict', 'recall_at_100p_strict',
        'recall_at_100p_near_neither')


def table(methods: list[str], split: str) -> list[dict]:
    rows = []
    for m in methods:
        fr = frames(m, split)
        for name, d in fr.items():
            rows.append(dict(method=m, unit=name, kind=d['kind'].iloc[0], **E.summary(d)))
        for kind, only in (('within', False), ('within', True), ('across', False), ('control', False)):
            d = pooled(fr, kind, only)
            if d is not None:
                rows.append(dict(method=m, unit=f'POOLED {kind}' + (' (units with positives)' if only else ''), kind=kind,
                                 **E.summary(d)))
    return rows


def md(rows: list[dict]) -> str:
    head = '| Method | Unit | ' + ' | '.join(COLS) + ' |'
    lines = [head, '|' + '---|' * (len(COLS) + 2)]
    for r in rows:
        lines.append(f"| {METHODS.get(r['method'], r['method'])} | {r['unit']} | " +
                     ' | '.join('-' if r.get(c) is None else str(r.get(c)) for c in COLS) + ' |')
    return '\n'.join(lines)


def figures(methods: list[str], split: str) -> None:
    """One figure per kind (inside a run, across runs): OKVIS2-X (RANSAC inliers; DBoW score dotted), ours with the
    sequence rule (number of agreeing earlier answers), ours with rule A (min(S, G)); a dot at each fixed setting."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir = C.LAM / 'figs'
    figdir.mkdir(parents=True, exist_ok=True)
    style = {'okvis': ('tab:blue', 1.6), 'okvis_native': ('tab:cyan', 1.2)}
    greys = ['black', 'tab:gray', 'tab:green', 'tab:orange']
    k = 0
    for m in methods:
        if m not in style:
            style[m] = (greys[k % len(greys)], 2.4 if k == 0 else 1.6)
            k += 1
    for kind in ('within', 'across'):
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for m in methods:
            d = pooled(frames(m, split), kind)
            if d is None or not d['positive'].any():
                continue
            c, lw = style[m]
            curves = [('score', '-', '')] + ([('score2', ':', ', DBoW score')] if m == 'okvis' else [])
            for score, ls, lab in curves:
                rec, prec, _ = E.pr_curve(d, score)
                if len(rec):
                    ax.plot(np.r_[0, rec], np.r_[prec[0], prec], color=c, ls=ls, lw=lw, label=METHODS.get(m, m) + lab)
            s = E.summary(d)
            if s['answers_fixed'] and s['precision_fixed_strict'] is not None:
                ax.plot([s['recall_fixed']], [s['precision_fixed_strict']], marker='o', ms=7, color=c, ls='none')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel('recall')
        ax.set_ylabel('precision')
        ax.set_title(f'LaMAria, {"inside a run" if kind == "within" else "across runs"} ({split})')
        ax.legend(loc='lower right', fontsize=8)
        for ext in ('png', 'pdf'):
            fig.savefig(figdir / f'pr_{kind}_{split}.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print('wrote', figdir / f'pr_{kind}_{split}.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tables', 'figures'])
    ap.add_argument('--ours', required=True, nargs='+', help='eval folders of ours, e.g. ours_v1 ours_v1_seq2')
    ap.add_argument('--split', default='dev')
    a = ap.parse_args()
    methods = ['okvis', 'okvis_native'] + list(a.ours)
    for m in a.ours:
        METHODS[m] = ('ours, sequence rule m = ' + m.split('_seq')[1]) if '_seq' in m else 'ours, single query (rule A)'
    if a.cmd == 'tables':
        rows = table(methods, a.split)
        (E.EVAL / f'tables_{a.split}.json').write_text(json.dumps(rows, indent=1))
        print(md(rows))
    else:
        figures(methods, a.split)


if __name__ == '__main__':
    main()
