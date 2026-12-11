"""Compact markdown tables of docs/lamaria_loop_closure.md section 7, from eval/tables_<split>.json (report.py tables).

  doc_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402

NAMES = {'okvis': 'OKVIS2-X (native gates + drift budget)', 'okvis_native': 'OKVIS2-X, native gates only'}


def name(m: str) -> str:
    if m in NAMES:
        return NAMES[m]
    return ('ours, sequence rule m = ' + m.split('_seq')[1]) if '_seq' in m else 'ours, single query (rule A)'


def f(v, pct=False):
    if v is None:
        return '-'
    return f'{100 * v:.1f}%' if pct else str(v)


def main():
    for split in ('dev', 'report'):
        rows = json.loads((E.EVAL / f'tables_{split}.json').read_text())
        print(f'\n#### Inside a run, pooled ({split})\n')
        print('| Method | Queries | Positives | Answers | Found | Near | Wrong (place error > 2 m) | Right loop outside 2 m | '
              'Recall | Precision (strict) | Recall at 100% precision (strict / near on neither side) | Pose error of found: m, deg (median / 90%) |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            if r['unit'] != 'POOLED within':
                continue
            pe = (f"{r['found_te_m_median_p90'][0]} / {r['found_te_m_median_p90'][1]}, "
                  f"{r['found_re_deg_median_p90'][0]} / {r['found_re_deg_median_p90'][1]}") if 'found_te_m_median_p90' in r else '-'
            print(f"| {name(r['method'])} | {r['queries']} | {r['positives']} | {r['answers_fixed']} | {r['found']} | {r['near']} | "
                  f"{r['wrong']} ({r['wrong_place_err_over_2m']}) | {r['found_outside_positive_radius']} | {f(r['recall_fixed'], 1)} | "
                  f"{f(r['precision_fixed_strict'], 1)} | {f(r['recall_at_100p_strict'], 1)} / {f(r['recall_at_100p_near_neither'], 1)} | {pe} |")
        print(f'\n#### Per run, inside a run ({split}): found / near / wrong at the fixed setting\n')
        units = sorted({r['unit'] for r in rows if r['kind'] == 'within' and not r['unit'].startswith('POOLED')})
        ms = [m for m in dict.fromkeys(r['method'] for r in rows)]
        print('| Run | Positives | ' + ' | '.join(name(m) for m in ms) + ' |')
        print('|---|---|' + '---|' * len(ms))
        for u in units:
            cells, pos = [], None
            for m in ms:
                x = next((r for r in rows if r['method'] == m and r['unit'] == u), None)
                if x is None:
                    cells.append('not run')
                    continue
                pos = x['positives']
                cells.append(f"{x['found']} / {x['near']} / {x['wrong']}" + (f" (+{x['found_outside_positive_radius']} outside)"
                                                                            if x['found_outside_positive_radius'] else ''))
            print(f'| {u} | {pos} | ' + ' | '.join(cells) + ' |')
        print(f'\n#### Controls and across runs, pooled ({split}; ours only)\n')
        print('| Method | Controls: queries, answers | Across: positives, found / near / wrong | Across: recall at 100% precision (strict) | Across: same direction found / positives | other direction |')
        print('|---|---|---|---|---|---|')
        for m in ms:
            c = next((r for r in rows if r['method'] == m and r['unit'] == 'POOLED control'), None)
            a = next((r for r in rows if r['method'] == m and r['unit'] == 'POOLED across'), None)
            if c is None and a is None:
                continue
            ctl = f"{c['queries']}, {c['answers_fixed']}" if c else '-'
            acr = f"{a['positives']}, {a['found']} / {a['near']} / {a['wrong']}" if a else '-'
            r1 = f(a['recall_at_100p_strict'], 1) if a else '-'
            sd = f"{a.get('found_same', '-')} / {a.get('positives_same', '-')}" if a else '-'
            od = f"{a.get('found_other', '-')} / {a.get('positives_other', '-')}" if a else '-'
            print(f'| {name(m)} | {ctl} | {acr} | {r1} | {sd} | {od} |')


if __name__ == '__main__':
    main()
