"""Offline: the network score with a cost term, score = logit - beta * log(1 + map entries read) (option
query_select cost=beta; docs/selector.md). beta is chosen on the held-out training queries only; the validation rows
are printed for the record."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seldata as SD  # noqa: E402
import train as TR  # noqa: E402

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def main():
    tsets = {s: TR.load(s) for s in SD.TRAIN}
    _, ho = TR.split_queries(tsets)
    groups = [('held-out training queries', tsets, ho)]
    for v in SD.VAL:
        d = TR.load(v)
        groups.append((v, {v: d}, [(v, q) for q in range(len(d['off']) - 1)]))
    print('| queries | budget | model | beta | found-again triples | map entries read (M) | candidates (M) |')
    print('|' + '---|' * 7)
    for name in ('mlp_g', 'mlp_gr'):
        m = TR.load_npz_model(TR.MODELS / f'{name}.npz')
        for gname, sets, ql in groups:
            for B in (1024, 512):
                span = TR.topk_metric(sets, ql, lambda s, a, b: None, B)
                print(f"| {gname} | {B} | span | - | {span['found']:,} | {span['reads'] / 1e6:.1f} | {span['ncand'] / 1e6:.2f} |")
                for beta in BETAS:
                    fn = (lambda bb: (lambda s, a, b: TR.np_score(m, sets[s]['F'][a:b]) -
                                      bb * np.log1p(sets[s]['reads'][a:b].astype(np.float64))))(beta)
                    r = TR.topk_metric(sets, ql, fn, B)
                    print(f"| {gname} | {B} | {name} | {beta} | {r['found']:,} | {r['reads'] / 1e6:.1f} | "
                          f"{r['ncand'] / 1e6:.2f} |", flush=True)


if __name__ == '__main__':
    main()
