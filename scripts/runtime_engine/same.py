"""Answers of two runs of engine_prof.py on the same queries: every stored value (pose, score, counts, test-2 scores,
pick, lead, top group) must be equal; prints the number of queries and of differences.

  same.py A.jsonl B.jsonl
"""
import json
import sys

import numpy as np


def main():
    A = [json.loads(x) for x in open(sys.argv[1])]
    B = [json.loads(x) for x in open(sys.argv[2])]
    assert [a['frame'] for a in A] == [b['frame'] for b in B], 'other queries'
    nd, keys = 0, set()
    for a, b in zip(A, B):
        for k in sorted(set(a) | set(b)):
            if k in ('wall_s', 'stages'):
                continue
            va, vb = a.get(k), b.get(k)
            if k in ('log10_nfa', 'count_far') and (va is None) != (vb is None):
                continue                         # debug values (written only when the vote decision runs)
            if isinstance(va, (list, float, int)) and not isinstance(va, bool) and va is not None and vb is not None:
                xa, xb = np.asarray(va, float), np.asarray(vb, float)
                if xa.shape != xb.shape or not np.array_equal(xa, xb, equal_nan=True):
                    nd += 1
                    keys.add(k)
            elif va != vb:
                nd += 1
                keys.add(k)
    print(f'{sys.argv[1]} vs {sys.argv[2]}: {len(A)} queries, {nd} differences {sorted(keys)}')


if __name__ == '__main__':
    main()
