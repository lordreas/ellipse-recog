"""Development comparison of variants of ours under the decisions (rule A, sequence rule, union); writes the labelled
per-query files (evaluate.py label) and prints one compact row per variant, decision and unit.

  devtable.py --variants d3 d5 --decisions A seq2 seq3 'A|seq2' [--units ...] [--seqrule]

--seqrule first adds the fields of the sequence rule to the stored runs (ours.py seqrule).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402

KEYS = ('queries', 'positives', 'answers_fixed', 'found', 'near', 'wrong', 'wrong_place_err_over_2m',
        'found_outside_positive_radius', 'recall_at_100p_strict', 'recall_at_100p_near_neither',
        'negatives_with_answer', 'negatives_agree_ge1', 'negatives_agree_ge2', 'negatives_agree_ge3')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--decisions', nargs='+', default=['A', 'seq2', 'seq3', 'A|seq2'])
    ap.add_argument('--units', nargs='*', default=None)
    ap.add_argument('--seqrule', action='store_true')
    a = ap.parse_args()
    for v in a.variants:
        d = C.LAM / 'ours' / v
        units = a.units or [p.name[:-6] for p in sorted(d.glob('*.jsonl'))]
        units = [u for u in units if (d / f'{u}.jsonl').exists()]
        if a.seqrule:
            subprocess.run([sys.executable, str(HERE / 'ours.py'), 'seqrule', '--variant', v, *units], check=True,
                           stdout=subprocess.DEVNULL)
        for dec in a.decisions:
            for u in units:
                rows = E.label_ours(v, u, dec)
                E.write(E.method_name(v, dec), u, rows)
                s = E.summary(pd.DataFrame(rows).assign(fixed_label=lambda x: x['label'],
                                                        fixed_place_err_m=lambda x: x.get('place_err_m')))
                print(json.dumps(dict(variant=v, decision=dec, unit=u, **{k: s.get(k) for k in KEYS})))


if __name__ == '__main__':
    main()
